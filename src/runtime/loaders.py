from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from src.common.preprocessing import (
    build_feature_dataframe,
    build_feature_matrix,
    map_prediction_output,
)

logger = logging.getLogger(__name__)


class ModelAdapter(Protocol):
    """Uniform inference interface implemented by every Golden Runtime backend."""

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_columns: Sequence[str],
        class_labels: Mapping[int, str],
    ) -> list[dict[str, Any]]: ...


class _SklearnLikeAdapter:
    """Adapter for scikit-learn and XGBoost estimators loaded from local L2 disk."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_columns: Sequence[str],
        class_labels: Mapping[int, str],
    ) -> list[dict[str, Any]]:
        frame = build_feature_dataframe(records, feature_columns=feature_columns)
        raw_preds = self._model.predict(frame)
        raw_probs: Any = None
        if hasattr(self._model, "predict_proba"):
            try:
                raw_probs = self._model.predict_proba(frame)
            except Exception as exc:  # pragma: no cover - defensive fallback
                logger.warning("predict_proba failed; falling back to class-only output: %s", exc)
                raw_probs = None

        outputs: list[dict[str, Any]] = []
        for idx, pred_val in enumerate(raw_preds):
            probs_row = raw_probs[idx] if raw_probs is not None else None
            outputs.append(
                map_prediction_output(
                    int(pred_val),
                    [float(p) for p in probs_row] if probs_row is not None else None,
                    class_labels=class_labels,
                )
            )
        return outputs


class _XgboostNativeAdapter:
    """Native XGBoost Booster adapter (loads model.xgb directly without requiring scikit-learn)."""

    def __init__(self, model_dir: Path) -> None:
        import xgboost as xgb

        self._xgb = xgb
        candidates = [
            model_dir / "model.xgb",
            model_dir / "model.ubj",
            model_dir / "model.json",
        ]
        model_file = next((p for p in candidates if p.is_file()), None)
        if model_file is None:
            globbed = sorted(
                list(model_dir.rglob("*.xgb"))
                + list(model_dir.rglob("*.ubj"))
                + list(model_dir.rglob("*.json"))
            )
            if not globbed:
                raise FileNotFoundError(f"No XGBoost model artifact found inside {model_dir}.")
            model_file = globbed[0]

        booster = xgb.Booster()
        booster.load_model(str(model_file))
        self._booster = booster

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_columns: Sequence[str],
        class_labels: Mapping[int, str],
    ) -> list[dict[str, Any]]:
        import numpy as np

        frame = build_feature_dataframe(records, feature_columns=feature_columns)
        dmatrix = self._xgb.DMatrix(frame)
        raw = np.asarray(self._booster.predict(dmatrix), dtype=np.float64)

        outputs: list[dict[str, Any]] = []
        if raw.ndim == 2 and raw.shape[1] == len(class_labels):
            for row in raw:
                probs = [float(np.clip(val, 0.0, 1.0)) for val in row]
                pred_cls = int(np.argmax(row))
                outputs.append(
                    map_prediction_output(pred_cls, probs, class_labels=class_labels)
                )
        else:
            for val in raw.ravel():
                p1 = float(np.clip(val, 0.0, 1.0))
                probs = [1.0 - p1, p1]
                pred_cls = 1 if p1 >= 0.5 else 0
                outputs.append(
                    map_prediction_output(pred_cls, probs, class_labels=class_labels)
                )
        return outputs


class _OnnxRuntimeAdapter:
    """Pure onnxruntime adapter (zero dependency on `onnx`, `pandas`, or `sklearn`)."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort

        onnx_path = model_dir / "model.onnx"
        if not onnx_path.is_file():
            candidates = sorted(model_dir.rglob("*.onnx"))
            if not candidates:
                raise FileNotFoundError(f"No .onnx model file found inside {model_dir}.")
            onnx_path = candidates[0]

        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(str(onnx_path), providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_columns: Sequence[str],
        class_labels: Mapping[int, str],
    ) -> list[dict[str, Any]]:
        import numpy as np

        matrix = np.asarray(
            build_feature_matrix(records, feature_columns=feature_columns),
            dtype=np.float32,
        )
        raw_outputs = self._session.run(None, {self._input_name: matrix})
        if not raw_outputs:
            raise RuntimeError("ONNX model returned no outputs.")

        first = np.asarray(raw_outputs[0])
        outputs: list[dict[str, Any]] = []

        if first.ndim == 2 and first.shape[1] == len(class_labels):
            for row in first:
                probs = [float(np.clip(val, 0.0, 1.0)) for val in row]
                pred_cls = int(np.argmax(row))
                outputs.append(
                    map_prediction_output(pred_cls, probs, class_labels=class_labels)
                )
        elif len(raw_outputs) >= 2:
            # Handle traditional sklearn-onnx dual output: (labels, probabilities)
            labels = raw_outputs[0]
            probs_out = raw_outputs[1]
            for idx, pred_val in enumerate(labels):
                prob_item = probs_out[idx]
                if isinstance(prob_item, Mapping):
                    sorted_keys = sorted(class_labels)
                    probs = [float(prob_item[k]) for k in sorted_keys]
                else:
                    probs = [float(p) for p in prob_item]
                outputs.append(
                    map_prediction_output(int(pred_val), probs, class_labels=class_labels)
                )
        else:
            for pred_val in first.ravel():
                outputs.append(
                    map_prediction_output(int(pred_val), None, class_labels=class_labels)
                )
        return outputs


class _PyTorchAdapter:
    """Lazy PyTorch adapter supporting CUDA VRAM when available."""

    def __init__(self, model_dir: Path) -> None:
        import mlflow.pytorch
        import torch

        self._torch = torch
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = mlflow.pytorch.load_model(str(model_dir), map_location=self._device)
        self._model.eval()

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_columns: Sequence[str],
        class_labels: Mapping[int, str],
    ) -> list[dict[str, Any]]:
        torch = self._torch
        matrix = build_feature_matrix(records, feature_columns=feature_columns)
        tensor = torch.tensor(matrix, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            logits = self._model(tensor)
            probs_tensor = torch.softmax(logits, dim=-1).cpu().numpy()

        outputs: list[dict[str, Any]] = []
        for row in probs_tensor:
            probs = [float(val) for val in row]
            pred_cls = int(max(range(len(probs)), key=lambda i: probs[i]))
            outputs.append(
                map_prediction_output(pred_cls, probs, class_labels=class_labels)
            )
        return outputs


def load_native_adapter(loader_type: str, model_dir: Path) -> ModelAdapter:
    """Load a model natively from a local L2 disk directory using lazy backend imports."""
    if loader_type == "sklearn":
        import mlflow.sklearn

        return _SklearnLikeAdapter(mlflow.sklearn.load_model(str(model_dir)))

    if loader_type == "xgboost":
        return _XgboostNativeAdapter(model_dir)

    if loader_type == "onnxruntime":
        return _OnnxRuntimeAdapter(model_dir)

    if loader_type == "pytorch":
        return _PyTorchAdapter(model_dir)

    raise ValueError(f"Unsupported loader_type: {loader_type!r}.")


def resolve_mlflow_alias_version(
    tracking_uri: str,
    model_name: str,
    model_alias: str,
) -> tuple[str, str]:
    """Resolve (model_version, run_id) from MLflow Model Registry via HTTP."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias(model_name, model_alias)
    return str(mv.version), str(getattr(mv, "run_id", "unknown") or "unknown")


def download_mlflow_model_artifacts(
    tracking_uri: str,
    model_name: str,
    model_version: str,
    dst_dir: Path,
) -> Path:
    """Download model artifacts into dst_dir via MLflow --serve-artifacts HTTP proxy."""
    import mlflow
    from mlflow.artifacts import download_artifacts

    mlflow.set_tracking_uri(tracking_uri)
    dst_dir.mkdir(parents=True, exist_ok=True)
    downloaded = download_artifacts(
        artifact_uri=f"models:/{model_name}/{model_version}",
        dst_path=str(dst_dir),
    )
    return Path(downloaded)
