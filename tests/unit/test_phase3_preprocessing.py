from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.preprocessing import (  # noqa: E402
    CLASS_LABELS,
    FEATURE_COLUMNS,
    FEATURE_SNAKE_TO_CANONICAL,
    FeatureValidationError,
    build_feature_dataframe,
    map_prediction_output,
    normalize_feature_mapping,
)
from src.gateway.config import (  # noqa: E402
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    DEFAULT_LOG_LEVEL,
    load_gateway_settings,
)
from src.runtime.config import (  # noqa: E402
    DEFAULT_ALIAS_REFRESH_TTL_SECONDS,
    DEFAULT_MLFLOW_TRACKING_URI,
    DEFAULT_RUNTIME_GROUP,
    DEFAULT_RUNTIME_PORT,
    DEFAULT_WORKER_MAX_DISK_MODELS,
    DEFAULT_WORKER_MAX_MODELS_IN_MEMORY,
    load_runtime_settings,
)

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None

EXPECTED_CANONICAL_FEATURES: tuple[str, ...] = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
)


def _sample_canonical_features(base: float = 1.0) -> dict[str, float]:
    return {
        col: round(base + idx * 0.25, 4)
        for idx, col in enumerate(FEATURE_COLUMNS)
    }


def _sample_snake_features(base: float = 1.0) -> dict[str, float]:
    return {
        col.replace(" ", "_"): round(base + idx * 0.25, 4)
        for idx, col in enumerate(FEATURE_COLUMNS)
    }


class TestPhase3Preprocessing(unittest.TestCase):
    def test_canonical_feature_columns_and_snake_mapping(self) -> None:
        self.assertEqual(len(FEATURE_COLUMNS), 30)
        self.assertEqual(FEATURE_COLUMNS, EXPECTED_CANONICAL_FEATURES)
        self.assertEqual(len(set(FEATURE_COLUMNS)), 30)

        self.assertEqual(len(FEATURE_SNAKE_TO_CANONICAL), 30)
        for col in FEATURE_COLUMNS:
            snake = col.replace(" ", "_")
            self.assertIn(snake, FEATURE_SNAKE_TO_CANONICAL)
            self.assertEqual(FEATURE_SNAKE_TO_CANONICAL[snake], col)

        self.assertEqual(CLASS_LABELS, {0: "malignant", 1: "benign"})

    def test_normalize_accepts_canonical_snake_and_mixed_keys_in_canonical_order(self) -> None:
        canonical_in = dict(reversed(list(_sample_canonical_features(2.0).items())))
        normalized_canonical = normalize_feature_mapping(canonical_in)
        self.assertEqual(list(normalized_canonical.keys()), list(FEATURE_COLUMNS))
        for col in FEATURE_COLUMNS:
            self.assertEqual(normalized_canonical[col], canonical_in[col])
            self.assertIs(type(normalized_canonical[col]), float)

        snake_in = dict(reversed(list(_sample_snake_features(2.0).items())))
        normalized_snake = normalize_feature_mapping(snake_in)
        self.assertEqual(normalized_snake, normalized_canonical)
        self.assertEqual(list(normalized_snake.keys()), list(FEATURE_COLUMNS))

        mixed_in: dict[str, Any] = {}
        for idx, col in enumerate(FEATURE_COLUMNS):
            key = col if idx % 2 == 0 else col.replace(" ", "_")
            mixed_in[key] = idx
        normalized_mixed = normalize_feature_mapping(mixed_in)
        self.assertEqual(list(normalized_mixed.keys()), list(FEATURE_COLUMNS))
        for idx, col in enumerate(FEATURE_COLUMNS):
            self.assertEqual(normalized_mixed[col], float(idx))
            self.assertIs(type(normalized_mixed[col]), float)

    def test_normalize_rejects_missing_extra_and_duplicate_keys(self) -> None:
        missing = _sample_canonical_features()
        missing.pop("mean radius")
        with self.assertRaisesRegex(FeatureValidationError, "Missing required feature"):
            normalize_feature_mapping(missing)

        with self.assertRaisesRegex(FeatureValidationError, "Missing required feature"):
            normalize_feature_mapping({})

        extra = _sample_canonical_features()
        extra["unexpected_feature"] = 42.0
        with self.assertRaisesRegex(FeatureValidationError, "Unknown feature"):
            normalize_feature_mapping(extra)

        duplicate = _sample_canonical_features()
        duplicate["mean_radius"] = 99.0
        with self.assertRaisesRegex(FeatureValidationError, "Duplicate feature"):
            normalize_feature_mapping(duplicate)

    def test_normalize_rejects_invalid_values_and_types(self) -> None:
        invalid_values: list[tuple[str, Any]] = [
            ("bool_true", True),
            ("bool_false", False),
            ("numeric_string", "17.99"),
            ("text_string", "abc"),
            ("none", None),
            ("nan", math.nan),
            ("pos_inf", math.inf),
            ("neg_inf", -math.inf),
        ]
        for label, bad_val in invalid_values:
            with self.subTest(case=label):
                payload: dict[str, Any] = _sample_canonical_features()
                payload["mean radius"] = bad_val
                with self.assertRaises(FeatureValidationError):
                    normalize_feature_mapping(payload)

        for non_mapping in ([1.0, 2.0], "not-a-mapping", 123, None):
            with self.subTest(non_mapping=type(non_mapping).__name__):
                with self.assertRaises(FeatureValidationError):
                    normalize_feature_mapping(non_mapping)  # type: ignore[arg-type]

        bad_key_payload: dict[Any, Any] = _sample_canonical_features()
        bad_key_payload[123] = 1.0
        with self.assertRaisesRegex(FeatureValidationError, "Feature key must be a string"):
            normalize_feature_mapping(bad_key_payload)

    def test_map_prediction_output_valid_and_invalid_cases(self) -> None:
        malignant = map_prediction_output(0, [0.85, 0.15])
        self.assertEqual(malignant["prediction"], 0)
        self.assertEqual(malignant["predicted_label"], "malignant")
        self.assertAlmostEqual(malignant["probability"], 0.85)
        self.assertEqual(malignant["probabilities"], {"malignant": 0.85, "benign": 0.15})

        benign = map_prediction_output(1, [0.12, 0.88])
        self.assertEqual(benign["prediction"], 1)
        self.assertEqual(benign["predicted_label"], "benign")
        self.assertAlmostEqual(benign["probability"], 0.88)
        self.assertEqual(benign["probabilities"], {"malignant": 0.12, "benign": 0.88})

        no_proba = map_prediction_output(1, None)
        self.assertEqual(no_proba["prediction"], 1)
        self.assertEqual(no_proba["predicted_label"], "benign")
        self.assertIsNone(no_proba["probability"])
        self.assertIsNone(no_proba["probabilities"])

        for bad_class in (2, -1, True, False, 1.0, "0"):
            with self.subTest(bad_class=bad_class):
                with self.assertRaises(FeatureValidationError):
                    map_prediction_output(bad_class)  # type: ignore[arg-type]

        for bad_probs in (
            [],
            [0.5],
            [0.2, 0.3, 0.5],
            [-0.01, 1.01],
            [0.5, 1.2],
            [math.nan, 0.5],
            [math.inf, 0.0],
            [True, 0.0],
            ["0.5", 0.5],
        ):
            with self.subTest(bad_probs=bad_probs):
                with self.assertRaises(FeatureValidationError):
                    map_prediction_output(1, bad_probs)  # type: ignore[arg-type]

    def test_build_feature_dataframe_rejects_empty_and_non_sequence_inputs(self) -> None:
        for invalid_records in (
            [],
            "mean radius",
            b"bytes",
            _sample_canonical_features(),
            None,
            42,
        ):
            with self.subTest(invalid_type=type(invalid_records).__name__):
                with self.assertRaises(FeatureValidationError):
                    build_feature_dataframe(invalid_records)  # type: ignore[arg-type]

        invalid_item = _sample_canonical_features()
        invalid_item["mean radius"] = "bad"  # type: ignore[assignment]
        with self.assertRaises(FeatureValidationError):
            build_feature_dataframe([invalid_item])

    @unittest.skipUnless(HAS_PANDAS, "pandas is not installed in this environment")
    def test_build_feature_dataframe_preserves_column_order_and_float64_dtype(self) -> None:
        df = build_feature_dataframe(
            [
                _sample_canonical_features(1.0),
                _sample_snake_features(5.0),
            ]
        )
        self.assertEqual(df.shape, (2, 30))
        self.assertEqual(list(df.columns), list(FEATURE_COLUMNS))
        for col in FEATURE_COLUMNS:
            self.assertEqual(str(df[col].dtype), "float64")
        self.assertAlmostEqual(float(df.iloc[0]["mean radius"]), 1.0)
        self.assertAlmostEqual(float(df.iloc[1]["mean radius"]), 5.0)


class TestGatewayAndRuntimeConfig(unittest.TestCase):
    def test_gateway_settings_defaults_and_overrides(self) -> None:
        defaults = load_gateway_settings({})
        self.assertEqual(defaults.host, DEFAULT_GATEWAY_HOST)
        self.assertEqual(defaults.port, DEFAULT_GATEWAY_PORT)
        self.assertEqual(defaults.log_level, DEFAULT_LOG_LEVEL)

        custom = load_gateway_settings(
            {
                "GATEWAY_HOST": "127.0.0.1",
                "GATEWAY_PORT": "9000",
                "GATEWAY_DEFAULT_TIMEOUT_SECONDS": "12.5",
                "GATEWAY_MAX_MULTI_TIMEOUT_SECONDS": "28.0",
                "GATEWAY_LOG_LEVEL": "debug",
            }
        )
        self.assertEqual(custom.host, "127.0.0.1")
        self.assertEqual(custom.port, 9000)
        self.assertEqual(custom.default_timeout_seconds, 12.5)
        self.assertEqual(custom.max_multi_timeout_seconds, 28.0)
        self.assertEqual(custom.log_level, "DEBUG")

        for bad_env in (
            {"GATEWAY_PORT": "0"},
            {"GATEWAY_PORT": "70000"},
            {"GATEWAY_MAX_MULTI_TIMEOUT_SECONDS": "45"},
        ):
            with self.subTest(bad_env=bad_env):
                with self.assertRaises(ValueError):
                    load_gateway_settings(bad_env)

    def test_runtime_settings_defaults_and_overrides(self) -> None:
        defaults = load_runtime_settings({})
        self.assertEqual(defaults.runtime_group, DEFAULT_RUNTIME_GROUP)
        self.assertEqual(defaults.mlflow_tracking_uri, DEFAULT_MLFLOW_TRACKING_URI)
        self.assertEqual(defaults.port, DEFAULT_RUNTIME_PORT)
        self.assertEqual(defaults.max_models_in_memory, DEFAULT_WORKER_MAX_MODELS_IN_MEMORY)
        self.assertEqual(defaults.max_disk_models, DEFAULT_WORKER_MAX_DISK_MODELS)
        self.assertEqual(defaults.alias_refresh_ttl_seconds, DEFAULT_ALIAS_REFRESH_TTL_SECONDS)

        custom = load_runtime_settings(
            {
                "RUNTIME_GROUP": "runtime-dl-onnx",
                "WORKER_MAX_MODELS_IN_MEMORY": "2",
                "WORKER_MAX_DISK_MODELS": "6",
                "ALIAS_REFRESH_TTL_SECONDS": "15",
                "AUDIT_ENABLED": "false",
            }
        )
        self.assertEqual(custom.runtime_group, "runtime-dl-onnx")
        self.assertEqual(custom.max_models_in_memory, 2)
        self.assertEqual(custom.max_disk_models, 6)
        self.assertEqual(custom.alias_refresh_ttl_seconds, 15.0)
        self.assertFalse(custom.audit_enabled)

        for bad_env in (
            {"WORKER_MAX_MODELS_IN_MEMORY": "0"},
            {"AUDIT_ENABLED": "maybe"},
            {"RUNTIME_PORT": "99999"},
        ):
            with self.subTest(bad_env=bad_env):
                with self.assertRaises(ValueError):
                    load_runtime_settings(bad_env)


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed in this environment")
class TestPhase3PydanticContracts(unittest.TestCase):
    def test_predict_and_batch_contracts(self) -> None:
        from pydantic import ValidationError

        from src.common.contracts import BatchPredictRequest, PredictRequest

        req = PredictRequest.model_validate({"features": _sample_snake_features()})
        self.assertEqual(len(req.features), 30)

        with self.assertRaises(ValidationError):
            PredictRequest.model_validate(
                {"features": _sample_canonical_features(), "unexpected": 1}
            )

        batch = BatchPredictRequest.model_validate(
            {"instances": [_sample_canonical_features(1.0), _sample_snake_features(2.0)]}
        )
        self.assertEqual(len(batch.instances), 2)

        with self.assertRaises(ValidationError):
            BatchPredictRequest.model_validate({"instances": []})


if __name__ == "__main__":
    unittest.main()
