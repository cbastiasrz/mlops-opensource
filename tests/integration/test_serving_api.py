from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from src.api.config import ServingSettings
from src.api.main import create_app
from src.api.metrics import ServingMetrics
from src.api.model_loader import LoadedModel, ModelManager

TEST_MODEL_NAME = "breast-cancer-classifier"
TEST_MODEL_ALIAS = "champion"
TEST_MODEL_VERSION = "1"
TEST_RUN_ID = "run-phase3-001"
TEST_DATA_DVC_MD5 = "5afc23b9622f8f9ffa60824f4e97d0d5"
TEST_TRACKING_URI = "http://mlflow:5000"


def _to_snake_case(features: dict[str, float]) -> dict[str, float]:
    return {key.replace(" ", "_"): value for key, value in features.items()}


def _make_settings() -> ServingSettings:
    return ServingSettings(
        mlflow_tracking_uri=TEST_TRACKING_URI,
        model_name=TEST_MODEL_NAME,
        model_alias=TEST_MODEL_ALIAS,
        model_load_max_retries=2,
        model_load_retry_delay_seconds=0.0,
        model_reload_interval_seconds=0.0,
        log_level="WARNING",
    )


def _make_loaded_model(
    model: RandomForestClassifier,
    *,
    version: str = TEST_MODEL_VERSION,
    run_id: str = TEST_RUN_ID,
) -> LoadedModel:
    return LoadedModel(
        model=model,
        model_name=TEST_MODEL_NAME,
        model_alias=TEST_MODEL_ALIAS,
        model_version=version,
        run_id=run_id,
        model_uri=f"models:/{TEST_MODEL_NAME}@{TEST_MODEL_ALIAS}",
        data_dvc_md5=TEST_DATA_DVC_MD5,
        loaded_at=datetime.now(UTC),
    )


@pytest.fixture(scope="module")
def trained_bundle() -> dict[str, Any]:
    dataset = load_breast_cancer(as_frame=True)
    features_df = dataset.data
    target = dataset.target

    classifier = RandomForestClassifier(n_estimators=10, random_state=42)
    classifier.fit(features_df, target)

    malignant_row = features_df.loc[target == 0].iloc[0]
    benign_row = features_df.loc[target == 1].iloc[0]

    return {
        "model": classifier,
        "malignant_sample": {str(col): float(val) for col, val in malignant_row.items()},
        "benign_sample": {str(col): float(val) for col, val in benign_row.items()},
    }


@pytest.fixture()
def loaded_client(trained_bundle: dict[str, Any]) -> Any:
    settings = _make_settings()
    loaded = _make_loaded_model(trained_bundle["model"])
    manager = ModelManager(settings, loader_fn=lambda _cfg: loaded)
    app = create_app(
        settings=settings,
        model_manager=manager,
        metrics=ServingMetrics(),
    )
    with TestClient(app) as client:
        yield client


def test_health_live_returns_200(loaded_client: TestClient) -> None:
    response = loaded_client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_health_when_model_loaded_returns_200_and_metadata(
    loaded_client: TestClient,
) -> None:
    response = loaded_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == TEST_MODEL_NAME
    assert body["model_alias"] == TEST_MODEL_ALIAS
    assert body["model_version"] == TEST_MODEL_VERSION
    assert body["run_id"] == TEST_RUN_ID
    assert body["data_dvc_md5"] == TEST_DATA_DVC_MD5
    assert body["mlflow_tracking_uri"] == TEST_TRACKING_URI
    assert body["error"] is None


def test_predict_accepts_canonical_and_snake_case_with_identical_output(
    loaded_client: TestClient,
    trained_bundle: dict[str, Any],
) -> None:
    canonical_sample = trained_bundle["malignant_sample"]
    snake_sample = _to_snake_case(canonical_sample)

    canonical_resp = loaded_client.post("/predict", json={"features": canonical_sample})
    assert canonical_resp.status_code == 200
    canonical_body = canonical_resp.json()

    assert canonical_body["prediction"] in (0, 1)
    expected_label = "malignant" if canonical_body["prediction"] == 0 else "benign"
    assert canonical_body["predicted_label"] == expected_label
    assert 0.0 <= canonical_body["probability"] <= 1.0
    assert set(canonical_body["probabilities"].keys()) == {"malignant", "benign"}
    assert sum(canonical_body["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert canonical_body["probabilities"][expected_label] == pytest.approx(
        canonical_body["probability"], abs=1e-6
    )
    assert canonical_body["model_name"] == TEST_MODEL_NAME
    assert canonical_body["model_alias"] == TEST_MODEL_ALIAS
    assert canonical_body["model_version"] == TEST_MODEL_VERSION
    assert canonical_body["run_id"] == TEST_RUN_ID
    assert canonical_body["latency_ms"] >= 0.0

    snake_resp = loaded_client.post("/predict", json={"features": snake_sample})
    assert snake_resp.status_code == 200
    snake_body = snake_resp.json()

    assert snake_body["prediction"] == canonical_body["prediction"]
    assert snake_body["predicted_label"] == canonical_body["predicted_label"]
    assert snake_body["probability"] == pytest.approx(canonical_body["probability"], abs=1e-9)
    assert snake_body["probabilities"] == canonical_body["probabilities"]


def test_predict_batch_with_malignant_and_benign_samples(
    loaded_client: TestClient,
    trained_bundle: dict[str, Any],
) -> None:
    payload = {
        "instances": [
            trained_bundle["malignant_sample"],
            _to_snake_case(trained_bundle["benign_sample"]),
        ]
    }
    response = loaded_client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["model_name"] == TEST_MODEL_NAME
    assert body["model_alias"] == TEST_MODEL_ALIAS
    assert body["model_version"] == TEST_MODEL_VERSION
    assert body["run_id"] == TEST_RUN_ID
    assert body["latency_ms"] >= 0.0

    for item in body["predictions"]:
        assert item["prediction"] in (0, 1)
        expected_label = "malignant" if item["prediction"] == 0 else "benign"
        assert item["predicted_label"] == expected_label
        assert 0.0 <= item["probability"] <= 1.0
        assert sum(item["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)


def test_predict_rejects_invalid_payloads_with_422(
    loaded_client: TestClient,
    trained_bundle: dict[str, Any],
) -> None:
    base = trained_bundle["benign_sample"]

    missing_feature = dict(base)
    missing_feature.pop("mean radius")

    extra_feature = dict(base)
    extra_feature["extra unknown feature"] = 1.23

    string_text = dict(base)
    string_text["mean radius"] = "not-a-number"

    string_numeric = dict(base)
    string_numeric["mean radius"] = "17.99"

    boolean_val = dict(base)
    boolean_val["mean radius"] = True

    null_val = dict(base)
    null_val["mean radius"] = None

    duplicate_alias = dict(base)
    duplicate_alias["mean_radius"] = base["mean radius"]

    invalid_json_payloads: list[dict[str, Any]] = [
        {"features": missing_feature},
        {"features": extra_feature},
        {"features": string_text},
        {"features": string_numeric},
        {"features": boolean_val},
        {"features": null_val},
        {"features": duplicate_alias},
        {},
    ]

    for payload in invalid_json_payloads:
        resp = loaded_client.post("/predict", json=payload)
        assert resp.status_code == 422

    malformed_resp = loaded_client.post(
        "/predict",
        content="{malformed-json",
        headers={"Content-Type": "application/json"},
    )
    assert malformed_resp.status_code == 422

    raw_nan = json.dumps({"features": {**base, "mean radius": "__NAN__"}}).replace(
        '"__NAN__"', "NaN"
    )
    nan_resp = loaded_client.post(
        "/predict",
        content=raw_nan,
        headers={"Content-Type": "application/json"},
    )
    assert nan_resp.status_code == 422

    raw_inf = json.dumps({"features": {**base, "mean radius": "__INF__"}}).replace(
        '"__INF__"', "Infinity"
    )
    inf_resp = loaded_client.post(
        "/predict",
        content=raw_inf,
        headers={"Content-Type": "application/json"},
    )
    assert inf_resp.status_code == 422


def test_predict_batch_rejects_empty_instances_with_422(
    loaded_client: TestClient,
) -> None:
    response = loaded_client.post("/predict/batch", json={"instances": []})
    assert response.status_code == 422


def test_metrics_endpoint_exposes_expected_prometheus_series(
    loaded_client: TestClient,
    trained_bundle: dict[str, Any],
) -> None:
    pred_resp = loaded_client.post(
        "/predict",
        json={"features": trained_bundle["benign_sample"]},
    )
    assert pred_resp.status_code == 200

    bad_resp = loaded_client.post("/predict", json={})
    assert bad_resp.status_code == 422

    metrics_resp = loaded_client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]

    body = metrics_resp.text
    for expected_metric in (
        "http_requests_total",
        "http_request_duration_seconds",
        "inference_predictions_total",
        "inference_prediction_duration_seconds",
        "inference_errors_total",
        "model_loaded 1.0",
        "model_info",
    ):
        assert expected_metric in body

    assert 'error_type="validation_error"' in body
    assert f'model_name="{TEST_MODEL_NAME}"' in body
    assert f'model_alias="{TEST_MODEL_ALIAS}"' in body
    assert f'model_version="{TEST_MODEL_VERSION}"' in body
    assert f'run_id="{TEST_RUN_ID}"' in body


def test_degraded_mode_on_unreachable_mlflow_and_recovery_via_reload(
    trained_bundle: dict[str, Any],
) -> None:
    settings = _make_settings()
    state = {"reachable": False}
    loaded_v1 = _make_loaded_model(trained_bundle["model"], version="1", run_id="run-rec-1")

    def flaky_loader(_cfg: ServingSettings) -> LoadedModel:
        if not state["reachable"]:
            raise ConnectionError("MLflow tracking server unreachable")
        return loaded_v1

    manager = ModelManager(settings, loader_fn=flaky_loader)
    app = create_app(
        settings=settings,
        model_manager=manager,
        metrics=ServingMetrics(),
    )

    with TestClient(app) as client:
        live_resp = client.get("/health/live")
        assert live_resp.status_code == 200
        assert live_resp.json() == {"status": "alive"}

        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        health_body = health_resp.json()
        assert health_body["status"] == "degraded"
        assert health_body["model_loaded"] is False
        assert health_body["error"]
        assert "ConnectionError" in health_body["error"]

        pred_resp = client.post(
            "/predict",
            json={"features": trained_bundle["malignant_sample"]},
        )
        assert pred_resp.status_code == 503

        metrics_before = client.get("/metrics")
        assert metrics_before.status_code == 200
        assert "model_loaded 0.0" in metrics_before.text
        assert 'inference_errors_total{error_type="model_not_loaded"} 1.0' in metrics_before.text

        state["reachable"] = True
        reload_resp = client.post("/model/reload")
        assert reload_resp.status_code == 200
        reload_body = reload_resp.json()
        assert reload_body["status"] == "ok"
        assert reload_body["model_loaded"] is True
        assert reload_body["model_version"] == "1"
        assert reload_body["run_id"] == "run-rec-1"
        assert reload_body["error"] is None

        recovered_pred = client.post(
            "/predict",
            json={"features": trained_bundle["malignant_sample"]},
        )
        assert recovered_pred.status_code == 200
        assert recovered_pred.json()["model_version"] == "1"

        metrics_after = client.get("/metrics")
        assert metrics_after.status_code == 200
        assert "model_loaded 1.0" in metrics_after.text


def test_failed_reload_returns_503_and_preserves_incumbent_model(
    trained_bundle: dict[str, Any],
) -> None:
    settings = _make_settings()
    state = {"fail_reload": False}
    incumbent = _make_loaded_model(trained_bundle["model"], version="1", run_id="run-inc-1")

    def toggle_loader(_cfg: ServingSettings) -> LoadedModel:
        if state["fail_reload"]:
            raise ConnectionError("MLflow registry unavailable during reload")
        return incumbent

    manager = ModelManager(settings, loader_fn=toggle_loader)
    app = create_app(
        settings=settings,
        model_manager=manager,
        metrics=ServingMetrics(),
    )

    with TestClient(app) as client:
        first_pred = client.post(
            "/predict",
            json={"features": trained_bundle["benign_sample"]},
        )
        assert first_pred.status_code == 200
        assert first_pred.json()["model_version"] == "1"

        state["fail_reload"] = True
        reload_resp = client.post("/model/reload")
        assert reload_resp.status_code == 503
        reload_body = reload_resp.json()
        assert reload_body["status"] == "degraded"
        assert reload_body["model_loaded"] is True
        assert reload_body["model_version"] == "1"
        assert reload_body["error"]
        assert "ConnectionError" in reload_body["error"]

        incumbent_pred = client.post(
            "/predict",
            json={"features": trained_bundle["benign_sample"]},
        )
        assert incumbent_pred.status_code == 200
        assert incumbent_pred.json()["model_version"] == "1"

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "model_loaded 1.0" in metrics_resp.text
        assert 'inference_errors_total{error_type="model_reload_error"} 1.0' in metrics_resp.text
