from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from src.api.config import ServingSettings
from src.api.preprocessing import build_feature_dataframe, map_prediction_output

logger = logging.getLogger(__name__)

MAX_BACKOFF_SECONDS = 30.0


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested while no model is loaded in memory."""


@dataclass(frozen=True)
class LoadedModel:
    """Immutable snapshot of a loaded model and its MLflow Registry provenance."""

    model: Any
    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    model_uri: str
    data_dvc_md5: str | None
    loaded_at: datetime


def load_model_from_mlflow(settings: ServingSettings) -> LoadedModel:
    """Resolve the model alias in MLflow Model Registry and load the artifact via proxy."""
    # Bound MLflow's internal urllib3 retries/timeout so ModelManager controls backoff cleanly.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    model_version_info = client.get_model_version_by_alias(
        settings.model_name,
        settings.model_alias,
    )
    model_version = str(model_version_info.version)
    run_id = str(getattr(model_version_info, "run_id", "") or "")

    data_dvc_md5: str | None = None
    if run_id:
        try:
            run = client.get_run(run_id)
            tags = getattr(run.data, "tags", None) or {}
            params = getattr(run.data, "params", None) or {}
            raw_dvc_md5 = tags.get("data_dvc_md5") or params.get("data_dvc_md5")
            if raw_dvc_md5 is not None:
                data_dvc_md5 = str(raw_dvc_md5)
        except Exception as exc:
            logger.warning(
                "Could not read run metadata for model=%s@%s version=%s run_id=%s: %s",
                settings.model_name,
                settings.model_alias,
                model_version,
                run_id,
                exc,
            )

    model_uri = f"models:/{settings.model_name}@{settings.model_alias}"
    model = mlflow.sklearn.load_model(model_uri)

    return LoadedModel(
        model=model,
        model_name=settings.model_name,
        model_alias=settings.model_alias,
        model_version=model_version,
        run_id=run_id,
        model_uri=model_uri,
        data_dvc_md5=data_dvc_md5,
        loaded_at=datetime.now(UTC),
    )


class ModelManager:
    """Thread-safe lifecycle manager for loading, reloading, and serving a model."""

    def __init__(
        self,
        settings: ServingSettings,
        loader_fn: Callable[[ServingSettings], LoadedModel] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._loader_fn = loader_fn or load_model_from_mlflow
        self._sleep_fn = sleep_fn
        self._state_lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._loaded_model: LoadedModel | None = None
        self._last_error: str | None = None

    @property
    def settings(self) -> ServingSettings:
        return self._settings

    @property
    def loaded_model(self) -> LoadedModel | None:
        with self._state_lock:
            return self._loaded_model

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._loaded_model is not None

    @property
    def last_error(self) -> str | None:
        with self._state_lock:
            return self._last_error

    def load(self) -> LoadedModel:
        """Load the configured model once, preserving any existing model on failure."""
        with self._load_lock:
            try:
                loaded = self._loader_fn(self._settings)
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                with self._state_lock:
                    self._last_error = error_msg
                    has_existing = self._loaded_model is not None
                logger.error(
                    "Failed to load model %s@%s from %s (keeping_previous_model=%s): %s",
                    self._settings.model_name,
                    self._settings.model_alias,
                    self._settings.mlflow_tracking_uri,
                    has_existing,
                    error_msg,
                    exc_info=True,
                )
                raise

            with self._state_lock:
                self._loaded_model = loaded
                self._last_error = None

            logger.info(
                "Loaded model %s@%s (version=%s, run_id=%s, data_dvc_md5=%s)",
                loaded.model_name,
                loaded.model_alias,
                loaded.model_version,
                loaded.run_id,
                loaded.data_dvc_md5,
            )
            return loaded

    def load_with_retries(self) -> LoadedModel | None:
        """Attempt to load the model with exponential backoff; return None on exhaustion."""
        max_attempts = max(1, self._settings.model_load_max_retries)
        base_delay = max(0.0, self._settings.model_load_retry_delay_seconds)

        for attempt in range(max_attempts):
            try:
                return self.load()
            except Exception as exc:
                attempt_num = attempt + 1
                if attempt_num >= max_attempts:
                    logger.error(
                        "Exhausted all %d attempt(s) loading model %s@%s from %s; "
                        "service will run in degraded mode (HTTP 503). Last error: %s",
                        max_attempts,
                        self._settings.model_name,
                        self._settings.model_alias,
                        self._settings.mlflow_tracking_uri,
                        exc,
                    )
                    return None

                delay = min(MAX_BACKOFF_SECONDS, base_delay * (2**attempt))
                logger.warning(
                    "Attempt %d/%d failed loading model %s@%s; retrying in %.2fs.",
                    attempt_num,
                    max_attempts,
                    self._settings.model_name,
                    self._settings.model_alias,
                    delay,
                )
                if delay > 0:
                    self._sleep_fn(delay)

        return None

    def predict_records(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], LoadedModel]:
        """Validate feature records, execute inference, and return mapped outputs."""
        loaded = self.loaded_model
        if loaded is None:
            raise ModelNotLoadedError(
                f"Model '{self._settings.model_name}@{self._settings.model_alias}' "
                "is not loaded; service is currently in degraded mode."
            )

        feature_df = build_feature_dataframe(records)
        raw_predictions = loaded.model.predict(feature_df)

        if len(raw_predictions) != len(records):
            raise RuntimeError(
                f"Model returned {len(raw_predictions)} predictions for "
                f"{len(records)} input record(s)."
            )

        raw_probabilities: Any = None
        predict_proba = getattr(loaded.model, "predict_proba", None)
        if callable(predict_proba):
            try:
                raw_probabilities = predict_proba(feature_df)
            except (AttributeError, NotImplementedError) as exc:
                logger.warning(
                    "Model %s@%s (version=%s) does not support predict_proba: %s",
                    loaded.model_name,
                    loaded.model_alias,
                    loaded.model_version,
                    exc,
                )
                raw_probabilities = None

        outputs: list[dict[str, Any]] = []
        for idx, raw_pred in enumerate(raw_predictions):
            pred_value = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
            probs_seq: list[float] | None = None
            if raw_probabilities is not None:
                probs_row = raw_probabilities[idx]
                probs_seq = [
                    float(p.item() if hasattr(p, "item") else p) for p in probs_row
                ]
            outputs.append(map_prediction_output(pred_value, probs_seq))

        return outputs, loaded
