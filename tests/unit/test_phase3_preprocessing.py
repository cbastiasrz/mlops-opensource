from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.config import (  # noqa: E402
    DEFAULT_LOG_LEVEL,
    DEFAULT_MLFLOW_TRACKING_URI,
    DEFAULT_MODEL_LOAD_MAX_RETRIES,
    DEFAULT_MODEL_LOAD_RETRY_DELAY_SECONDS,
    DEFAULT_MODEL_RELOAD_INTERVAL_SECONDS,
    DEFAULT_SERVING_HOST,
    DEFAULT_SERVING_MODEL_ALIAS,
    DEFAULT_SERVING_MODEL_NAME,
    DEFAULT_SERVING_PORT,
    ServingSettings,
    load_settings,
)
from src.api.model_loader import (  # noqa: E402
    MAX_BACKOFF_SECONDS,
    LoadedModel,
    ModelManager,
    ModelNotLoadedError,
)
from src.api.preprocessing import (  # noqa: E402
    CLASS_LABELS,
    FEATURE_COLUMNS,
    FEATURE_SNAKE_TO_CANONICAL,
    FeatureValidationError,
    build_feature_dataframe,
    map_prediction_output,
    normalize_feature_mapping,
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


def _make_loaded_model(version: str = "1", run_id: str = "run-001") -> LoadedModel:
    return LoadedModel(
        model=object(),
        model_name=DEFAULT_SERVING_MODEL_NAME,
        model_alias=DEFAULT_SERVING_MODEL_ALIAS,
        model_version=version,
        run_id=run_id,
        model_uri=f"models:/{DEFAULT_SERVING_MODEL_NAME}@{DEFAULT_SERVING_MODEL_ALIAS}",
        data_dvc_md5="5afc23b9622f8f9ffa60824f4e97d0d5",
        loaded_at=datetime.now(UTC),
    )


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


class TestPhase3Config(unittest.TestCase):
    def test_load_settings_defaults_and_model_uri(self) -> None:
        settings = load_settings({})
        self.assertEqual(settings.mlflow_tracking_uri, DEFAULT_MLFLOW_TRACKING_URI)
        self.assertEqual(settings.model_name, DEFAULT_SERVING_MODEL_NAME)
        self.assertEqual(settings.model_alias, DEFAULT_SERVING_MODEL_ALIAS)
        self.assertEqual(settings.host, DEFAULT_SERVING_HOST)
        self.assertEqual(settings.port, DEFAULT_SERVING_PORT)
        self.assertEqual(settings.model_load_max_retries, DEFAULT_MODEL_LOAD_MAX_RETRIES)
        self.assertEqual(
            settings.model_load_retry_delay_seconds,
            DEFAULT_MODEL_LOAD_RETRY_DELAY_SECONDS,
        )
        self.assertEqual(
            settings.model_reload_interval_seconds,
            DEFAULT_MODEL_RELOAD_INTERVAL_SECONDS,
        )
        self.assertEqual(settings.log_level, DEFAULT_LOG_LEVEL)
        self.assertEqual(
            settings.model_uri,
            f"models:/{DEFAULT_SERVING_MODEL_NAME}@{DEFAULT_SERVING_MODEL_ALIAS}",
        )

    def test_load_settings_custom_env_overrides(self) -> None:
        settings = load_settings(
            {
                "MLFLOW_TRACKING_URI": " http://mlflow-custom:5050 ",
                "SERVING_MODEL_NAME": "custom-model",
                "SERVING_MODEL_ALIAS": "staging",
                "SERVING_HOST": "127.0.0.1",
                "SERVING_PORT": "9090",
                "MODEL_LOAD_MAX_RETRIES": "3",
                "MODEL_LOAD_RETRY_DELAY_SECONDS": "0.5",
                "MODEL_RELOAD_INTERVAL_SECONDS": "0",
                "LOG_LEVEL": "debug",
            }
        )
        self.assertEqual(settings.mlflow_tracking_uri, "http://mlflow-custom:5050")
        self.assertEqual(settings.model_name, "custom-model")
        self.assertEqual(settings.model_alias, "staging")
        self.assertEqual(settings.host, "127.0.0.1")
        self.assertEqual(settings.port, 9090)
        self.assertEqual(settings.model_load_max_retries, 3)
        self.assertEqual(settings.model_load_retry_delay_seconds, 0.5)
        self.assertEqual(settings.model_reload_interval_seconds, 0.0)
        self.assertEqual(settings.log_level, "DEBUG")
        self.assertEqual(settings.model_uri, "models:/custom-model@staging")

    def test_load_settings_rejects_invalid_numeric_values(self) -> None:
        invalid_envs: list[dict[str, str]] = [
            {"SERVING_PORT": "0"},
            {"SERVING_PORT": "65536"},
            {"SERVING_PORT": "abc"},
            {"MODEL_LOAD_MAX_RETRIES": "0"},
            {"MODEL_LOAD_MAX_RETRIES": "-3"},
            {"MODEL_LOAD_MAX_RETRIES": "five"},
            {"MODEL_LOAD_RETRY_DELAY_SECONDS": "-1"},
            {"MODEL_LOAD_RETRY_DELAY_SECONDS": "bad"},
            {"MODEL_RELOAD_INTERVAL_SECONDS": "-0.1"},
            {"MODEL_RELOAD_INTERVAL_SECONDS": "bad"},
        ]
        for env_case in invalid_envs:
            with self.subTest(env=env_case):
                with self.assertRaises(ValueError):
                    load_settings(env_case)


class TestPhase3ModelLoader(unittest.TestCase):
    def test_load_with_retries_exponential_backoff_and_degraded_mode(self) -> None:
        settings = ServingSettings(
            model_load_max_retries=4,
            model_load_retry_delay_seconds=1.5,
        )
        sleeps: list[float] = []
        attempts = 0

        def always_fail(_cfg: ServingSettings) -> LoadedModel:
            nonlocal attempts
            attempts += 1
            raise ConnectionError(f"mlflow down attempt {attempts}")

        manager = ModelManager(settings, loader_fn=always_fail, sleep_fn=sleeps.append)
        with self.assertLogs("src.api.model_loader", level="ERROR"):
            result = manager.load_with_retries()

        self.assertIsNone(result)
        self.assertEqual(attempts, 4)
        self.assertEqual(sleeps, [1.5, 3.0, 6.0])
        self.assertFalse(manager.is_loaded)
        self.assertIsNone(manager.loaded_model)
        self.assertIsNotNone(manager.last_error)
        assert manager.last_error is not None
        self.assertIn("ConnectionError", manager.last_error)

    def test_load_with_retries_caps_backoff_and_succeeds_before_exhaustion(self) -> None:
        settings = ServingSettings(
            model_load_max_retries=4,
            model_load_retry_delay_seconds=20.0,
        )
        sleeps: list[float] = []
        attempts = 0
        expected_model = _make_loaded_model(version="2", run_id="run-002")

        def fail_twice_then_succeed(_cfg: ServingSettings) -> LoadedModel:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise TimeoutError("transient timeout")
            return expected_model

        manager = ModelManager(
            settings,
            loader_fn=fail_twice_then_succeed,
            sleep_fn=sleeps.append,
        )
        with self.assertLogs("src.api.model_loader", level="WARNING"):
            loaded = manager.load_with_retries()

        self.assertIs(loaded, expected_model)
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [20.0, MAX_BACKOFF_SECONDS])
        self.assertTrue(manager.is_loaded)
        self.assertIs(manager.loaded_model, expected_model)
        self.assertIsNone(manager.last_error)

    def test_load_preserves_existing_model_when_subsequent_reload_fails(self) -> None:
        settings = ServingSettings()
        incumbent = _make_loaded_model(version="1", run_id="run-001")
        challenger = _make_loaded_model(version="2", run_id="run-002")
        state = {"mode": "v1"}

        def loader(_cfg: ServingSettings) -> LoadedModel:
            if state["mode"] == "v1":
                return incumbent
            if state["mode"] == "fail":
                raise ConnectionError("registry temporarily unavailable")
            return challenger

        manager = ModelManager(settings, loader_fn=loader)
        first = manager.load()
        self.assertIs(first, incumbent)
        self.assertTrue(manager.is_loaded)
        self.assertIsNone(manager.last_error)

        state["mode"] = "fail"
        with (
            self.assertLogs("src.api.model_loader", level="ERROR"),
            self.assertRaises(ConnectionError),
        ):
            manager.load()

        self.assertTrue(manager.is_loaded)
        self.assertIs(manager.loaded_model, incumbent)
        self.assertIsNotNone(manager.last_error)
        assert manager.last_error is not None
        self.assertIn("registry temporarily unavailable", manager.last_error)

        state["mode"] = "v2"
        second = manager.load()
        self.assertIs(second, challenger)
        self.assertIs(manager.loaded_model, challenger)
        self.assertIsNone(manager.last_error)

    def test_predict_records_raises_when_model_unloaded(self) -> None:
        manager = ModelManager(ServingSettings())
        with self.assertRaises(ModelNotLoadedError):
            manager.predict_records([_sample_canonical_features()])

    def test_predict_records_maps_outputs_with_fake_model(self) -> None:
        class _FakeModel:
            def predict(self, records: Any) -> list[int]:
                return [0, 1]

            def predict_proba(self, records: Any) -> list[list[float]]:
                return [[0.8, 0.2], [0.1, 0.9]]

        loaded = LoadedModel(
            model=_FakeModel(),
            model_name=DEFAULT_SERVING_MODEL_NAME,
            model_alias=DEFAULT_SERVING_MODEL_ALIAS,
            model_version="3",
            run_id="run-003",
            model_uri=f"models:/{DEFAULT_SERVING_MODEL_NAME}@{DEFAULT_SERVING_MODEL_ALIAS}",
            data_dvc_md5="md5-fake",
            loaded_at=datetime.now(UTC),
        )
        manager = ModelManager(ServingSettings(), loader_fn=lambda _cfg: loaded)
        manager.load()

        sample_rows = [_sample_canonical_features(1.0), _sample_snake_features(2.0)]
        with patch("src.api.model_loader.build_feature_dataframe", return_value=sample_rows):
            outputs, returned_model = manager.predict_records(sample_rows)

        self.assertIs(returned_model, loaded)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0]["predicted_label"], "malignant")
        self.assertAlmostEqual(outputs[0]["probability"], 0.8)
        self.assertEqual(outputs[1]["predicted_label"], "benign")
        self.assertAlmostEqual(outputs[1]["probability"], 0.9)


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed in this environment")
class TestPhase3PydanticSchemas(unittest.TestCase):
    def test_breast_cancer_features_accepts_canonical_and_snake_case(self) -> None:
        from src.api.schemas import BreastCancerFeatures

        canonical_payload = _sample_canonical_features(3.0)
        from_canonical = BreastCancerFeatures.model_validate(canonical_payload)
        self.assertEqual(
            list(from_canonical.to_canonical_dict().keys()),
            list(FEATURE_COLUMNS),
        )
        self.assertEqual(from_canonical.to_canonical_dict(), canonical_payload)

        snake_payload = _sample_snake_features(3.0)
        from_snake = BreastCancerFeatures.model_validate(snake_payload)
        self.assertEqual(from_snake.to_canonical_dict(), canonical_payload)

    def test_breast_cancer_features_rejects_invalid_payloads(self) -> None:
        from pydantic import ValidationError

        from src.api.schemas import (
            BatchPredictRequest,
            BreastCancerFeatures,
            PredictRequest,
        )

        extra = _sample_canonical_features()
        extra["extra_col"] = 1.0
        with self.assertRaises(ValidationError):
            BreastCancerFeatures.model_validate(extra)

        missing = _sample_canonical_features()
        missing.pop("worst area")
        with self.assertRaises(ValidationError):
            BreastCancerFeatures.model_validate(missing)

        for bad_val in ("17.99", "abc", True, False, None, math.nan, math.inf, -math.inf):
            with self.subTest(bad_val=repr(bad_val)):
                bad_payload: dict[str, Any] = _sample_canonical_features()
                bad_payload["mean radius"] = bad_val
                with self.assertRaises(ValidationError):
                    BreastCancerFeatures.model_validate(bad_payload)

        duplicate = _sample_canonical_features()
        duplicate["mean_radius"] = 1.0
        with self.assertRaises(ValidationError):
            BreastCancerFeatures.model_validate(duplicate)

        valid_req = PredictRequest.model_validate({"features": _sample_snake_features()})
        self.assertEqual(len(valid_req.features.to_canonical_dict()), 30)

        with self.assertRaises(ValidationError):
            PredictRequest.model_validate(
                {"features": _sample_canonical_features(), "unexpected": 1}
            )

        valid_batch = BatchPredictRequest.model_validate(
            {
                "instances": [
                    _sample_canonical_features(1.0),
                    _sample_snake_features(2.0),
                ]
            }
        )
        self.assertEqual(len(valid_batch.instances), 2)

        with self.assertRaises(ValidationError):
            BatchPredictRequest.model_validate({"instances": []})


if __name__ == "__main__":
    unittest.main()
