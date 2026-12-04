from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.preprocessing import (  # noqa: E402
    CLASS_LABELS,
    FEATURE_COLUMNS,
    FeatureValidationError,
    build_feature_matrix,
    map_prediction_output,
    normalize_feature_mapping,
)

HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None
CATALOG_PATH = REPO_ROOT / "models" / "catalog.yaml"


class TestCommonPreprocessingGeneralized(unittest.TestCase):
    def test_custom_feature_columns_and_class_labels(self) -> None:
        custom_cols = ("feature a", "feature b", "feature_c")
        normalized = normalize_feature_mapping(
            {"feature_a": 1, "feature b": 2.5, "feature_c": 3},
            feature_columns=custom_cols,
        )
        self.assertEqual(list(normalized.keys()), list(custom_cols))
        self.assertEqual(normalized, {"feature a": 1.0, "feature b": 2.5, "feature_c": 3.0})

        matrix = build_feature_matrix(
            [{"feature_a": 1, "feature b": 2.5, "feature_c": 3}],
            feature_columns=custom_cols,
        )
        self.assertEqual(matrix, [[1.0, 2.5, 3.0]])

        custom_labels = {0: "low", 1: "medium", 2: "high"}
        mapped = map_prediction_output(
            2,
            [0.1, 0.2, 0.7],
            class_labels=custom_labels,
        )
        self.assertEqual(mapped["prediction"], 2)
        self.assertEqual(mapped["predicted_label"], "high")
        self.assertAlmostEqual(mapped["probability"], 0.7)
        self.assertEqual(
            mapped["probabilities"],
            {"low": 0.1, "medium": 0.2, "high": 0.7},
        )

    def test_build_feature_matrix_rejects_empty_or_invalid(self) -> None:
        with self.assertRaises(FeatureValidationError):
            build_feature_matrix([])
        with self.assertRaises(FeatureValidationError):
            build_feature_matrix([{"a": True}], feature_columns=("a",))


@unittest.skipUnless(HAS_PYDANTIC and HAS_YAML, "pydantic and PyYAML are required")
class TestPhase5CatalogAndContracts(unittest.TestCase):
    def test_load_repo_catalog_contains_four_pilot_models_across_three_runtimes(self) -> None:
        from src.common.catalog import load_catalog

        catalog = load_catalog(CATALOG_PATH)
        self.assertEqual(len(catalog.models), 4)

        names = [m.model_name for m in catalog.models]
        self.assertEqual(
            names,
            [
                "breast-cancer-classifier",
                "breast-cancer-logreg",
                "breast-cancer-xgb",
                "breast-cancer-mlp-onnx",
            ],
        )

        sklearn_models = catalog.list_models(runtime_group="runtime-ml-sklearn")
        self.assertEqual(
            [m.model_name for m in sklearn_models],
            ["breast-cancer-classifier", "breast-cancer-logreg"],
        )

        runtime_urls = catalog.runtime_urls()
        self.assertEqual(
            set(runtime_urls.keys()),
            {"runtime-ml-sklearn", "runtime-ml-gbdt", "runtime-dl-onnx"},
        )

        for entry in catalog.models:
            self.assertEqual(tuple(entry.feature_columns), FEATURE_COLUMNS)
            self.assertEqual(entry.class_labels, CLASS_LABELS)
            self.assertFalse(entry.train_image.endswith(":latest"))
            self.assertFalse(entry.serve_image.endswith(":latest"))
            self.assertLessEqual(entry.timeout_seconds, 30.0)
            self.assertEqual(entry.model_alias, "champion")

    def test_catalog_image_registry_and_tag_override(self) -> None:
        from src.common.catalog import load_catalog

        catalog = load_catalog(
            CATALOG_PATH,
            image_registry="ghcr.io/example-org",
            image_tag="sha-abc1234",
        )
        rf = catalog.get_model("breast-cancer-classifier")
        self.assertIsNotNone(rf)
        assert rf is not None
        self.assertEqual(
            rf.train_image,
            "ghcr.io/example-org/mlops-runtime-sklearn-trainer:sha-abc1234",
        )
        self.assertEqual(
            rf.serve_image,
            "ghcr.io/example-org/mlops-runtime-sklearn-worker:sha-abc1234",
        )

        with self.assertRaises(ValueError):
            load_catalog(CATALOG_PATH, image_tag="latest")

    def test_catalog_rejects_latest_image_unknown_drift_feature_and_bad_timeout(self) -> None:
        from pydantic import ValidationError

        from src.common.catalog import load_catalog

        base_yaml = CATALOG_PATH.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            bad_latest = Path(tmp) / "bad_latest.yaml"
            bad_latest.write_text(
                base_yaml.replace(":0.5.0", ":latest", 1),
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError):
                load_catalog(bad_latest)

            bad_drift = Path(tmp) / "bad_drift.yaml"
            bad_drift.write_text(
                base_yaml.replace(
                    "drift_features:\n      - mean radius",
                    "drift_features:\n      - nonexistent_drift_col",
                    1,
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError):
                load_catalog(bad_drift)

            bad_timeout = Path(tmp) / "bad_timeout.yaml"
            bad_timeout.write_text(
                base_yaml.replace("timeout_seconds: 15.0", "timeout_seconds: 120.0", 2),
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError):
                load_catalog(bad_timeout)

    def test_multi_predict_request_supports_shared_and_per_model_modes(self) -> None:
        from pydantic import ValidationError

        from src.common.contracts import AuditEvent, AuditEventBatch, MultiPredictRequest

        shared = MultiPredictRequest.model_validate(
            {
                "models": ["breast-cancer-classifier", "breast-cancer-xgb"],
                "features": {"mean radius": 14.0},
            }
        )
        self.assertEqual(
            shared.resolved_items(),
            [
                ("breast-cancer-classifier", {"mean radius": 14.0}),
                ("breast-cancer-xgb", {"mean radius": 14.0}),
            ],
        )

        explicit = MultiPredictRequest.model_validate(
            {
                "requests": [
                    {"model_name": "breast-cancer-classifier", "features": {"a": 1.0}},
                    {"model_name": "breast-cancer-mlp-onnx", "features": {"b": 2.0}},
                ],
                "timeout_seconds": 20.0,
            }
        )
        self.assertEqual(len(explicit.resolved_items()), 2)

        with self.assertRaises(ValidationError):
            MultiPredictRequest.model_validate({})

        with self.assertRaises(ValidationError):
            MultiPredictRequest.model_validate(
                {
                    "models": ["m1", "m1"],
                    "features": {"a": 1.0},
                }
            )

        with self.assertRaises(ValidationError):
            MultiPredictRequest.model_validate(
                {
                    "models": ["m1"],
                    "features": {"a": 1.0},
                    "timeout_seconds": 45.0,
                }
            )

        event = AuditEvent(
            model_name="breast-cancer-classifier",
            model_version="1",
            runtime_group="runtime-ml-sklearn",
            prediction=1,
            predicted_label="benign",
            probability=0.95,
            latency_ms=4.2,
            features_json='{"mean radius": 12.0}',
        )
        batch = AuditEventBatch(events=[event])
        self.assertEqual(len(batch.events), 1)

        for bad_model_name in ("../escape", "bad/slash", "UpperCase", "x", "space name"):
            with self.subTest(bad_model_name=bad_model_name):
                with self.assertRaises(ValidationError):
                    AuditEvent(
                        model_name=bad_model_name,
                        model_version="1",
                        runtime_group="runtime-ml-sklearn",
                        prediction=1,
                        predicted_label="benign",
                        probability=0.95,
                        latency_ms=4.2,
                        features_json='{"mean radius": 12.0}',
                    )

    def test_catalog_defaults_inheritance_and_nested_drift_thresholds_merge(self) -> None:
        from src.common.catalog import load_catalog

        yaml_text = """
version: "1"
defaults:
  model_alias: staging
  timeout_seconds: 22.5
  max_batch_size: 250
  owner: custom-team
  drift_thresholds:
    stattest_threshold: 0.01
    drift_share_threshold: 0.45
    key_feature_drift_count_threshold: 2
    min_current_rows: 50
models:
  - model_name: inherited-model
    runtime_group: runtime-ml-sklearn
    runtime_url: http://runtime-sklearn:8001
    loader_type: sklearn
    train_image: mlops-runtime-sklearn-trainer:0.5.0
    serve_image: mlops-runtime-sklearn-worker:0.5.0
    train_module: src.models.train
    class_labels:
      0: malignant
      1: benign
    feature_columns:
      - f1
      - f2
    drift_thresholds:
      min_current_rows: 10
"""
        with tempfile.TemporaryDirectory() as tmp:
            cat_file = Path(tmp) / "catalog.yaml"
            cat_file.write_text(yaml_text, encoding="utf-8")
            catalog = load_catalog(cat_file)
            entry = catalog.get_model("inherited-model")
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.model_alias, "staging")
            self.assertEqual(entry.timeout_seconds, 22.5)
            self.assertEqual(entry.max_batch_size, 250)
            self.assertEqual(entry.owner, "custom-team")
            self.assertEqual(entry.drift_thresholds.stattest_threshold, 0.01)
            self.assertEqual(entry.drift_thresholds.drift_share_threshold, 0.45)
            self.assertEqual(entry.drift_thresholds.key_feature_drift_count_threshold, 2)
            self.assertEqual(entry.drift_thresholds.min_current_rows, 10)

    def test_contracts_module_stays_decoupled_from_catalog_for_audit_collector(self) -> None:
        contracts_text = (REPO_ROOT / "src" / "common" / "contracts.py").read_text(encoding="utf-8")
        self.assertNotIn("src.common.catalog", contracts_text)
        self.assertNotIn("import yaml", contracts_text)


if __name__ == "__main__":
    unittest.main()
