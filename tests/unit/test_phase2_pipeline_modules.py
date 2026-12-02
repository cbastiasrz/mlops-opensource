from __future__ import annotations

import csv
import importlib
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prepare import (  # noqa: E402
    DataValidationError,
    clean_and_split_dataset,
    compute_file_sha256,
    extract_dataset_traceability,
    parse_dvc_md5,
    validate_dataset_rows,
)


@contextmanager
def _load_module_with_stubs(module_name: str):
    stubbed: dict[str, types.ModuleType] = {}

    if "mlflow" not in sys.modules:
        mlflow_mod = types.ModuleType("mlflow")
        mlflow_sklearn_mod = types.ModuleType("mlflow.sklearn")
        mlflow_models_mod = types.ModuleType("mlflow.models")
        mlflow_tracking_mod = types.ModuleType("mlflow.tracking")

        mlflow_models_mod.infer_signature = MagicMock(return_value="mock-sig")
        mlflow_tracking_mod.MlflowClient = MagicMock()
        mlflow_sklearn_mod.log_model = MagicMock()

        mlflow_mod.sklearn = mlflow_sklearn_mod
        mlflow_mod.models = mlflow_models_mod
        mlflow_mod.tracking = mlflow_tracking_mod
        mlflow_mod.set_tracking_uri = MagicMock()
        mlflow_mod.set_experiment = MagicMock()
        mlflow_mod.start_run = MagicMock()
        mlflow_mod.log_params = MagicMock()
        mlflow_mod.set_tags = MagicMock()
        mlflow_mod.log_metrics = MagicMock()

        stubbed.update(
            {
                "mlflow": mlflow_mod,
                "mlflow.sklearn": mlflow_sklearn_mod,
                "mlflow.models": mlflow_models_mod,
                "mlflow.tracking": mlflow_tracking_mod,
            }
        )

    if "pandas" not in sys.modules:
        pandas_mod = types.ModuleType("pandas")
        pandas_mod.read_csv = MagicMock()
        stubbed["pandas"] = pandas_mod

    if "sklearn" not in sys.modules:
        sklearn_mod = types.ModuleType("sklearn")
        ensemble_mod = types.ModuleType("sklearn.ensemble")
        metrics_mod = types.ModuleType("sklearn.metrics")
        ensemble_mod.RandomForestClassifier = MagicMock()
        metrics_mod.accuracy_score = MagicMock(return_value=0.95)
        metrics_mod.f1_score = MagicMock(return_value=0.94)
        metrics_mod.roc_auc_score = MagicMock(return_value=0.98)
        stubbed.update(
            {
                "sklearn": sklearn_mod,
                "sklearn.ensemble": ensemble_mod,
                "sklearn.metrics": metrics_mod,
            }
        )

    saved_module = sys.modules.get(module_name)
    for name, mod in stubbed.items():
        sys.modules[name] = mod

    try:
        if module_name in sys.modules:
            yield importlib.reload(sys.modules[module_name])
        else:
            yield importlib.import_module(module_name)
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
        if saved_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = saved_module


def _write_sample_csv(
    path: Path,
    *,
    num_rows: int = 120,
    include_duplicate: bool = False,
) -> None:
    headers = ["mean_radius", "mean_texture", "target"]
    rows: list[list[str]] = []
    for idx in range(num_rows):
        target = "0" if idx % 2 == 0 else "1"
        rows.append([f"{10.0 + idx * 0.1:.3f}", f"{15.0 + idx * 0.05:.3f}", target])
    if include_duplicate and rows:
        rows.append(list(rows[0]))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


class TestDataPrepare(unittest.TestCase):
    def test_validate_rejects_missing_target_column(self) -> None:
        with self.assertRaises(DataValidationError):
            validate_dataset_rows(
                ["f1", "f2"],
                [{"f1": "1.0", "f2": "2.0"}] * 100,
                min_rows=10,
            )

    def test_validate_rejects_missing_values(self) -> None:
        rows = [{"f1": "1.0", "target": str(i % 2)} for i in range(20)]
        rows[5]["f1"] = "NaN"
        with self.assertRaises(DataValidationError):
            validate_dataset_rows(["f1", "target"], rows, min_rows=10)

    def test_validate_rejects_non_numeric_feature(self) -> None:
        rows = [{"f1": "1.0", "target": str(i % 2)} for i in range(20)]
        rows[2]["f1"] = "bad-value"
        with self.assertRaises(DataValidationError):
            validate_dataset_rows(["f1", "target"], rows, min_rows=10)

    def test_validate_rejects_insufficient_rows(self) -> None:
        rows = [{"f1": "1.0", "target": str(i % 2)} for i in range(10)]
        with self.assertRaises(DataValidationError):
            validate_dataset_rows(["f1", "target"], rows, min_rows=50)

    def test_validate_rejects_class_imbalance(self) -> None:
        rows = [{"f1": "1.0", "target": "1"} for _ in range(95)]
        rows.extend({"f1": "2.0", "target": "0"} for _ in range(5))
        with self.assertRaises(DataValidationError):
            validate_dataset_rows(
                ["f1", "target"], rows, min_rows=50, min_class_ratio=0.10
            )

    def test_validate_rejects_schema_mismatch(self) -> None:
        rows = [{"f1": "1.0", "target": str(i % 2)} for i in range(20)]
        with self.assertRaises(DataValidationError):
            validate_dataset_rows(
                ["f1", "target"],
                rows,
                min_rows=10,
                expected_columns=["f1", "f2", "target"],
            )

    def test_clean_and_split_dataset_and_dvc_traceability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_csv = tmp_path / "raw" / "breast_cancer.csv"
            processed_dir = tmp_path / "processed"
            _write_sample_csv(raw_csv, num_rows=120, include_duplicate=True)

            dvc_file = tmp_path / "raw" / "breast_cancer.csv.dvc"
            dvc_file.write_text(
                "outs:\n- md5: abcdef1234567890abcdef1234567890\n  path: breast_cancer.csv\n",
                encoding="utf-8",
            )

            summary = clean_and_split_dataset(
                raw_path=raw_csv,
                processed_dir=processed_dir,
                test_size=0.25,
                random_state=42,
                min_rows=100,
            )

            self.assertEqual(summary["duplicates_removed"], 1)
            self.assertEqual(summary["train_rows"], 90)
            self.assertEqual(summary["test_rows"], 30)
            self.assertTrue((processed_dir / "train.csv").is_file())
            self.assertTrue((processed_dir / "test.csv").is_file())
            self.assertEqual(
                summary["raw_traceability"]["data_dvc_md5"],
                "abcdef1234567890abcdef1234567890",
            )
            self.assertEqual(
                summary["raw_traceability"]["data_sha256"],
                compute_file_sha256(raw_csv),
            )

            self.assertIsNone(parse_dvc_md5(tmp_path / "missing.dvc"))
            trace = extract_dataset_traceability(processed_dir / "train.csv")
            self.assertEqual(trace["row_count"], 90)
            self.assertEqual(trace["column_count"], 3)
            self.assertIsNone(trace["data_dvc_md5"])


class _FakeDataFrame:
    def __init__(self, rows: int = 10) -> None:
        self._rows = rows
        self.iloc = self

    def __len__(self) -> int:
        return self._rows

    def drop(self, columns: list[str]) -> "_FakeDataFrame":
        return _FakeDataFrame(self._rows)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _FakeDataFrame(5)
        return [0, 1] * (self._rows // 2)


class TestTrainModule(unittest.TestCase):
    def test_no_boto3_or_aws_credentials_in_phase2_model_modules(self) -> None:
        for rel in ("src/models/train.py", "src/models/evaluate.py"):
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for forbidden in ("boto3", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "MINIO_"):
                self.assertNotIn(forbidden, source)

    def test_train_model_logs_dvc_traceability_and_registers_version(self) -> None:
        with _load_module_with_stubs("src.models.train") as mod:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                raw_csv = tmp_path / "breast_cancer.csv"
                train_csv = tmp_path / "train.csv"
                test_csv = tmp_path / "test.csv"
                _write_sample_csv(raw_csv, num_rows=20)
                _write_sample_csv(train_csv, num_rows=16)
                _write_sample_csv(test_csv, num_rows=4)
                (tmp_path / "breast_cancer.csv.dvc").write_text(
                    "outs:\n- md5: deadbeef12345678\n  path: breast_cancer.csv\n",
                    encoding="utf-8",
                )

                fake_model = MagicMock()
                fake_model.predict.return_value = [0, 1, 0, 1]
                fake_model.predict_proba.return_value = MagicMock(
                    __getitem__=lambda self, idx: [0.1, 0.9, 0.2, 0.8]
                )

                fake_run = MagicMock()
                fake_run.info.run_id = "run-phase2-001"
                fake_run.info.experiment_id = "2"
                fake_run.info.artifact_uri = "mlflow-artifacts:/2/run-phase2-001/artifacts"

                fake_cm = MagicMock()
                fake_cm.__enter__.return_value = fake_run
                fake_cm.__exit__.return_value = False

                fake_model_info = types.SimpleNamespace(registered_model_version=3)

                with (
                    patch.object(
                        mod.pd,
                        "read_csv",
                        side_effect=[_FakeDataFrame(16), _FakeDataFrame(4)],
                    ),
                    patch.object(mod, "RandomForestClassifier", return_value=fake_model),
                    patch.object(mod, "accuracy_score", return_value=0.95),
                    patch.object(mod, "f1_score", return_value=0.94),
                    patch.object(mod, "roc_auc_score", return_value=0.98),
                    patch.object(mod, "infer_signature", return_value="sig"),
                    patch.object(mod, "get_git_commit", return_value="abc1234"),
                    patch.object(mod.mlflow, "set_tracking_uri") as mock_uri,
                    patch.object(mod.mlflow, "set_experiment") as mock_exp,
                    patch.object(mod.mlflow, "start_run", return_value=fake_cm),
                    patch.object(mod.mlflow, "log_params") as mock_params,
                    patch.object(mod.mlflow, "set_tags") as mock_tags,
                    patch.object(mod.mlflow, "log_metrics") as mock_metrics,
                    patch.object(
                        mod.mlflow.sklearn, "log_model", return_value=fake_model_info
                    ) as mock_log_model,
                ):
                    result = mod.train_model(
                        train_path=train_csv,
                        test_path=test_csv,
                        raw_path=raw_csv,
                        tracking_uri="http://mlflow:5000",
                    )

                mock_uri.assert_called_once_with("http://mlflow:5000")
                mock_exp.assert_called_once_with("phase2-breast-cancer-pipeline")
                mock_params.assert_called_once()
                logged_tags = mock_tags.call_args[0][0]
                self.assertEqual(logged_tags["data_dvc_md5"], "deadbeef12345678")
                self.assertEqual(logged_tags["git_commit"], "abc1234")
                self.assertEqual(logged_tags["dataset_path"], str(raw_csv))
                self.assertEqual(
                    logged_tags["data_sha256"], compute_file_sha256(raw_csv)
                )
                mock_metrics.assert_called_once_with(
                    {"accuracy": 0.95, "f1_macro": 0.94, "roc_auc": 0.98}
                )
                mock_log_model.assert_called_once()
                self.assertEqual(result["model_version"], "3")
                self.assertEqual(result["run_id"], "run-phase2-001")


class TestEvaluateAndPromote(unittest.TestCase):
    def test_threshold_rejection_does_not_assign_aliases(self) -> None:
        with _load_module_with_stubs("src.models.evaluate") as mod:
            client = MagicMock()
            result = mod.evaluate_and_promote(
                model_name="breast-cancer-classifier",
                model_version="1",
                candidate_metrics={"accuracy": 0.70, "f1_macro": 0.68, "roc_auc": 0.75},
                client=client,
            )

            self.assertFalse(result["passed_thresholds"])
            self.assertFalse(result["promoted_to_staging"])
            self.assertFalse(result["promoted_to_champion"])
            self.assertEqual(result["promotion_decision"], "rejected_threshold")
            client.set_registered_model_alias.assert_not_called()
            client.set_model_version_tag.assert_any_call(
                "breast-cancer-classifier",
                "1",
                "promotion_decision",
                "rejected_threshold",
            )

    def test_initial_champion_promotion_assigns_staging_and_champion(self) -> None:
        with _load_module_with_stubs("src.models.evaluate") as mod:
            client = MagicMock()
            client.get_model_version_by_alias.side_effect = RuntimeError("No champion")

            result = mod.evaluate_and_promote(
                model_name="breast-cancer-classifier",
                model_version="1",
                candidate_metrics={"accuracy": 0.95, "f1_macro": 0.94, "roc_auc": 0.98},
                client=client,
            )

            self.assertTrue(result["passed_thresholds"])
            self.assertTrue(result["promoted_to_staging"])
            self.assertTrue(result["promoted_to_champion"])
            self.assertEqual(result["promotion_decision"], "promoted_initial_champion")
            client.set_registered_model_alias.assert_any_call(
                "breast-cancer-classifier", "staging", "1"
            )
            client.set_registered_model_alias.assert_any_call(
                "breast-cancer-classifier", "champion", "1"
            )

    def test_challenger_wins_when_strictly_better_than_incumbent(self) -> None:
        with _load_module_with_stubs("src.models.evaluate") as mod:
            client = MagicMock()
            client.get_model_version_by_alias.return_value = types.SimpleNamespace(
                version="1", run_id="incumbent-run-1"
            )
            client.get_run.return_value = types.SimpleNamespace(
                data=types.SimpleNamespace(metrics={"roc_auc": 0.96})
            )

            result = mod.evaluate_and_promote(
                model_name="breast-cancer-classifier",
                model_version="2",
                candidate_metrics={"accuracy": 0.96, "f1_macro": 0.95, "roc_auc": 0.99},
                client=client,
            )

            self.assertTrue(result["promoted_to_staging"])
            self.assertTrue(result["promoted_to_champion"])
            self.assertEqual(result["promotion_decision"], "promoted_challenger")
            self.assertEqual(result["incumbent_version"], "1")
            client.set_registered_model_alias.assert_any_call(
                "breast-cancer-classifier", "staging", "2"
            )
            client.set_registered_model_alias.assert_any_call(
                "breast-cancer-classifier", "champion", "2"
            )

    def test_challenger_loses_when_not_better_than_incumbent(self) -> None:
        with _load_module_with_stubs("src.models.evaluate") as mod:
            client = MagicMock()
            client.get_model_version_by_alias.return_value = types.SimpleNamespace(
                version="1", run_id="incumbent-run-1"
            )
            client.get_run.return_value = types.SimpleNamespace(
                data=types.SimpleNamespace(metrics={"roc_auc": 0.98})
            )

            result = mod.evaluate_and_promote(
                model_name="breast-cancer-classifier",
                model_version="2",
                candidate_metrics={"accuracy": 0.94, "f1_macro": 0.93, "roc_auc": 0.97},
                client=client,
            )

            self.assertTrue(result["promoted_to_staging"])
            self.assertFalse(result["promoted_to_champion"])
            self.assertEqual(
                result["promotion_decision"], "rejected_challenger_not_better"
            )
            client.set_registered_model_alias.assert_called_once_with(
                "breast-cancer-classifier", "staging", "2"
            )
            client.set_model_version_tag.assert_any_call(
                "breast-cancer-classifier",
                "2",
                "promotion_decision",
                "rejected_challenger_not_better",
            )


if __name__ == "__main__":
    unittest.main()
