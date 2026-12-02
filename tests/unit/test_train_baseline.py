from __future__ import annotations

import importlib
import os
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = REPO_ROOT / "src" / "models" / "train_baseline.py"


@contextmanager
def _load_train_baseline_module():
    """Import src.models.train_baseline, temporarily stubbing third-party ML libs if absent."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    stubbed: dict[str, types.ModuleType] = {}

    if "mlflow" not in sys.modules:
        mlflow_mod = types.ModuleType("mlflow")
        mlflow_sklearn_mod = types.ModuleType("mlflow.sklearn")
        mlflow_models_mod = types.ModuleType("mlflow.models")
        mlflow_models_mod.infer_signature = MagicMock(return_value="mock-signature")
        mlflow_mod.sklearn = mlflow_sklearn_mod
        mlflow_mod.models = mlflow_models_mod
        mlflow_mod.set_tracking_uri = MagicMock()
        mlflow_mod.set_experiment = MagicMock()
        mlflow_mod.start_run = MagicMock()
        mlflow_mod.log_params = MagicMock()
        mlflow_mod.log_metrics = MagicMock()
        mlflow_sklearn_mod.log_model = MagicMock()

        stubbed.update(
            {
                "mlflow": mlflow_mod,
                "mlflow.sklearn": mlflow_sklearn_mod,
                "mlflow.models": mlflow_models_mod,
            }
        )

    if "sklearn" not in sys.modules:
        sklearn_mod = types.ModuleType("sklearn")
        datasets_mod = types.ModuleType("sklearn.datasets")
        ensemble_mod = types.ModuleType("sklearn.ensemble")
        metrics_mod = types.ModuleType("sklearn.metrics")
        model_selection_mod = types.ModuleType("sklearn.model_selection")

        datasets_mod.load_breast_cancer = MagicMock()
        ensemble_mod.RandomForestClassifier = MagicMock()
        metrics_mod.accuracy_score = MagicMock(return_value=0.95)
        metrics_mod.f1_score = MagicMock(return_value=0.94)
        metrics_mod.roc_auc_score = MagicMock(return_value=0.98)
        model_selection_mod.train_test_split = MagicMock()

        stubbed.update(
            {
                "sklearn": sklearn_mod,
                "sklearn.datasets": datasets_mod,
                "sklearn.ensemble": ensemble_mod,
                "sklearn.metrics": metrics_mod,
                "sklearn.model_selection": model_selection_mod,
            }
        )

    saved_module = sys.modules.get("src.models.train_baseline")
    for name, mod in stubbed.items():
        sys.modules[name] = mod

    try:
        if "src.models.train_baseline" in sys.modules:
            yield importlib.reload(sys.modules["src.models.train_baseline"])
        else:
            yield importlib.import_module("src.models.train_baseline")
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
        if saved_module is None:
            sys.modules.pop("src.models.train_baseline", None)
        else:
            sys.modules["src.models.train_baseline"] = saved_module


class _FakeFrame:
    def __init__(self, rows: int = 10) -> None:
        self._rows = rows
        self.iloc = self

    def __getitem__(self, key):
        return _FakeFrame(5)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeFrame) and self._rows == other._rows


class TestTrainBaseline(unittest.TestCase):
    def test_no_boto3_or_aws_credentials_in_source(self) -> None:
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        for forbidden in ("boto3", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "MINIO_"):
            self.assertNotIn(forbidden, source)

    def test_parse_args_defaults(self) -> None:
        with _load_train_baseline_module() as mod:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                args = mod.parse_args([])
                self.assertEqual(args.experiment_name, "phase1-baseline-classification")
                self.assertEqual(args.tracking_uri, "http://mlflow:5000")
                self.assertEqual(args.n_estimators, 100)
                self.assertEqual(args.max_depth, 5)
                self.assertEqual(args.random_state, 42)

            with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "http://custom:5000"}):
                args = mod.parse_args([])
                self.assertEqual(args.tracking_uri, "http://custom:5000")

    def test_run_training_logs_to_mlflow(self) -> None:
        with _load_train_baseline_module() as mod:
            fake_X = _FakeFrame()
            fake_y = [0, 1] * 5
            fake_dataset = types.SimpleNamespace(data=fake_X, target=fake_y)

            fake_model = MagicMock()
            fake_model.predict.return_value = [0, 1]
            fake_model.predict_proba.return_value = MagicMock(
                __getitem__=lambda self, idx: [0.1, 0.9]
            )

            fake_run = MagicMock()
            fake_run.info.run_id = "test-run-123"
            fake_run.info.experiment_id = "1"
            fake_run.info.artifact_uri = "mlflow-artifacts:/1/test-run-123/artifacts"

            fake_cm = MagicMock()
            fake_cm.__enter__.return_value = fake_run
            fake_cm.__exit__.return_value = False

            with (
                patch.object(mod, "load_breast_cancer", return_value=fake_dataset),
                patch.object(
                    mod,
                    "train_test_split",
                    return_value=(fake_X, fake_X, [0, 1], [0, 1]),
                ),
                patch.object(mod, "RandomForestClassifier", return_value=fake_model),
                patch.object(mod, "accuracy_score", return_value=0.96),
                patch.object(mod, "f1_score", return_value=0.95),
                patch.object(mod, "roc_auc_score", return_value=0.99),
                patch.object(mod, "infer_signature", return_value="sig"),
                patch.object(mod.mlflow, "set_tracking_uri") as mock_set_uri,
                patch.object(mod.mlflow, "set_experiment") as mock_set_exp,
                patch.object(mod.mlflow, "start_run", return_value=fake_cm),
                patch.object(mod.mlflow, "log_params") as mock_log_params,
                patch.object(mod.mlflow, "log_metrics") as mock_log_metrics,
                patch.object(mod.mlflow.sklearn, "log_model") as mock_log_model,
            ):
                result = mod.run_training(tracking_uri="http://mlflow:5000")

            mock_set_uri.assert_called_once_with("http://mlflow:5000")
            mock_set_exp.assert_called_once_with("phase1-baseline-classification")
            mock_log_params.assert_called_once()
            mock_log_metrics.assert_called_once_with(
                {"accuracy": 0.96, "f1_macro": 0.95, "roc_auc": 0.99}
            )
            mock_log_model.assert_called_once_with(
                sk_model=fake_model,
                artifact_path="model",
                signature="sig",
                input_example=fake_X.iloc[:5],
                registered_model_name="baseline-breast-cancer-rf",
            )
            self.assertEqual(result["run_id"], "test-run-123")
            self.assertEqual(
                result["artifact_uri"], "mlflow-artifacts:/1/test-run-123/artifacts"
            )


if __name__ == "__main__":
    unittest.main()
