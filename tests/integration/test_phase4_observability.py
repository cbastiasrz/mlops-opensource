from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from src.api.config import ServingSettings
from src.api.inference_logger import AsyncInferenceLogger
from src.api.main import create_app
from src.api.metrics import ServingMetrics
from src.api.model_loader import LoadedModel, ModelManager
from src.api.preprocessing import FEATURE_COLUMNS

TEST_MODEL_NAME = "breast-cancer-classifier"
TEST_MODEL_ALIAS = "champion"
TEST_MODEL_VERSION = "4"
TEST_RUN_ID = "run-phase4-001"
TEST_DATA_DVC_MD5 = "5afc23b9622f8f9ffa60824f4e97d0d5"
TEST_TRACKING_URI = "http://mlflow:5000"


def _to_snake_case(features: dict[str, float]) -> dict[str, float]:
    return {key.replace(" ", "_"): value for key, value in features.items()}


def _parse_prometheus_metric(metrics_text: str, metric_name: str) -> float:
    pattern = re.compile(rf"^{re.escape(metric_name)}\s+([+-]?[0-9eE.+_-]+)$", re.MULTILINE)
    match = pattern.search(metrics_text)
    assert match is not None, f"Metric '{metric_name}' not found in /metrics output"
    return float(match.group(1))


def _make_settings(
    *,
    inference_log_enabled: bool = True,
    inference_log_path: Path | str,
    inference_log_queue_size: int = 2048,
    drift_status_path: Path | str,
) -> ServingSettings:
    return ServingSettings(
        mlflow_tracking_uri=TEST_TRACKING_URI,
        model_name=TEST_MODEL_NAME,
        model_alias=TEST_MODEL_ALIAS,
        model_load_max_retries=2,
        model_load_retry_delay_seconds=0.0,
        model_reload_interval_seconds=0.0,
        log_level="WARNING",
        inference_log_enabled=inference_log_enabled,
        inference_log_path=str(inference_log_path),
        inference_log_queue_size=inference_log_queue_size,
        drift_status_path=str(drift_status_path),
    )


def _make_loaded_model(model: RandomForestClassifier) -> LoadedModel:
    return LoadedModel(
        model=model,
        model_name=TEST_MODEL_NAME,
        model_alias=TEST_MODEL_ALIAS,
        model_version=TEST_MODEL_VERSION,
        run_id=TEST_RUN_ID,
        model_uri=f"models:/{TEST_MODEL_NAME}@{TEST_MODEL_ALIAS}",
        data_dvc_md5=TEST_DATA_DVC_MD5,
        loaded_at=datetime.now(UTC),
    )


class _SaturatedQueueInferenceLogger(AsyncInferenceLogger):
    """Logger whose bounded 1-slot queue is pre-filled without an active consumer."""

    async def start(self) -> None:
        self._queue = asyncio.Queue(maxsize=1)
        self._queue.put_nowait({"sentinel": True})
        self._stop_event = asyncio.Event()
        self._stopping = False
        self._task = asyncio.create_task(self._stop_event.wait(), name="saturated-idle")

    async def stop(self, timeout_seconds: float = 1.0) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None
        self._queue = None
        self._stop_event = None
        self._stopping = False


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


def test_predict_and_batch_log_jsonl_asynchronously_and_increment_audit_metric(
    trained_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "inference_logs" / "predictions.jsonl"
    drift_status_path = tmp_path / "monitoring" / "latest_drift_status.json"
    settings = _make_settings(
        inference_log_enabled=True,
        inference_log_path=log_path,
        drift_status_path=drift_status_path,
    )
    loaded = _make_loaded_model(trained_bundle["model"])
    manager = ModelManager(settings, loader_fn=lambda _cfg: loaded)
    serving_metrics = ServingMetrics()
    app = create_app(
        settings=settings,
        model_manager=manager,
        metrics=serving_metrics,
    )

    with TestClient(app) as client:
        single_resp = client.post(
            "/predict",
            json={"features": trained_bundle["malignant_sample"]},
        )
        assert single_resp.status_code == 200

        batch_resp = client.post(
            "/predict/batch",
            json={
                "instances": [
                    trained_bundle["malignant_sample"],
                    _to_snake_case(trained_bundle["benign_sample"]),
                ]
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 2

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        logged_total = _parse_prometheus_metric(
            metrics_resp.text,
            "inference_audit_logged_total",
        )
        deadline = time.monotonic() + 2.0
        while logged_total < 3.0 and time.monotonic() < deadline:
            time.sleep(0.02)
            metrics_resp = client.get("/metrics")
            assert metrics_resp.status_code == 200
            logged_total = _parse_prometheus_metric(
                metrics_resp.text,
                "inference_audit_logged_total",
            )

        assert logged_total >= 3.0
        dropped_total = _parse_prometheus_metric(
            metrics_resp.text,
            "inference_audit_dropped_total",
        )
        assert dropped_total == 0.0

    # After TestClient lifespan exits, AsyncInferenceLogger has drained all records to disk.
    assert log_path.is_file()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3

    records = [json.loads(line) for line in lines]
    assert [rec["endpoint"] for rec in records] == [
        "/predict",
        "/predict/batch",
        "/predict/batch",
    ]

    expected_feature_set = set(FEATURE_COLUMNS)
    for rec in records:
        assert set(rec["features"].keys()) == expected_feature_set
        assert rec["prediction"] in (0, 1)
        expected_label = "malignant" if rec["prediction"] == 0 else "benign"
        assert rec["predicted_label"] == expected_label
        assert 0.0 <= rec["probability"] <= 1.0
        assert set(rec["probabilities"].keys()) == {"malignant", "benign"}
        assert sum(rec["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
        assert rec["model_name"] == TEST_MODEL_NAME
        assert rec["model_alias"] == TEST_MODEL_ALIAS
        assert rec["model_version"] == TEST_MODEL_VERSION
        assert rec["run_id"] == TEST_RUN_ID
        assert rec["latency_ms"] >= 0.0
        assert datetime.fromisoformat(rec["timestamp"]).tzinfo == UTC


def test_metrics_reads_latest_drift_status_json_dynamically(
    trained_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "predictions.jsonl"
    drift_status_path = tmp_path / "latest_drift_status.json"
    settings = _make_settings(
        inference_log_enabled=True,
        inference_log_path=log_path,
        drift_status_path=drift_status_path,
    )
    loaded = _make_loaded_model(trained_bundle["model"])
    manager = ModelManager(settings, loader_fn=lambda _cfg: loaded)
    app = create_app(
        settings=settings,
        model_manager=manager,
        metrics=ServingMetrics(),
    )

    with TestClient(app) as client:
        before_resp = client.get("/metrics")
        assert before_resp.status_code == 200
        assert "mlops_data_drift_detected 0.0" in before_resp.text
        assert _parse_prometheus_metric(before_resp.text, "mlops_data_drift_share") == 0.0
        assert (
            _parse_prometheus_metric(before_resp.text, "mlops_drifted_features_count") == 0.0
        )
        assert (
            _parse_prometheus_metric(before_resp.text, "mlops_key_features_drifted_count")
            == 0.0
        )

        drift_timestamp_epoch = 1735689600
        drift_payload = {
            "timestamp": "2025-01-01T00:00:00+00:00",
            "timestamp_epoch": drift_timestamp_epoch,
            "status": "drift_detected",
            "dataset_drift_detected": True,
            "drifted_features_share": 0.6,
            "drifted_features_count": 18,
            "total_features_count": 30,
            "key_features_drifted_count": 7,
            "alert_triggered": True,
        }
        drift_status_path.write_text(json.dumps(drift_payload), encoding="utf-8")

        after_resp = client.get("/metrics")
        assert after_resp.status_code == 200
        assert "mlops_data_drift_detected 1.0" in after_resp.text
        assert _parse_prometheus_metric(
            after_resp.text, "mlops_data_drift_share"
        ) == pytest.approx(0.6)
        assert (
            _parse_prometheus_metric(after_resp.text, "mlops_drifted_features_count") == 18.0
        )
        assert (
            _parse_prometheus_metric(after_resp.text, "mlops_key_features_drifted_count")
            == 7.0
        )
        assert _parse_prometheus_metric(
            after_resp.text, "mlops_drift_last_run_timestamp_seconds"
        ) == pytest.approx(float(drift_timestamp_epoch))


def test_audit_logger_failure_resilience_saturated_queue_and_disabled(
    trained_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    # 1. Saturated queue (maxsize=1 without consumer draining) -> /predict still succeeds
    sat_log_path = tmp_path / "saturated.jsonl"
    drift_status_path = tmp_path / "drift.json"
    sat_settings = _make_settings(
        inference_log_enabled=True,
        inference_log_path=sat_log_path,
        inference_log_queue_size=1,
        drift_status_path=drift_status_path,
    )
    loaded = _make_loaded_model(trained_bundle["model"])
    sat_metrics = ServingMetrics()
    saturated_logger = _SaturatedQueueInferenceLogger(
        log_path=sat_log_path,
        enabled=True,
        max_queue_size=1,
        on_logged=sat_metrics.record_audit_logged,
        on_dropped=sat_metrics.record_audit_dropped,
    )
    sat_app = create_app(
        settings=sat_settings,
        model_manager=ModelManager(sat_settings, loader_fn=lambda _cfg: loaded),
        metrics=sat_metrics,
        inference_logger=saturated_logger,
    )

    with TestClient(sat_app) as client:
        for _ in range(2):
            resp = client.post(
                "/predict",
                json={"features": trained_bundle["benign_sample"]},
            )
            assert resp.status_code == 200
            assert resp.json()["prediction"] in (0, 1)

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert (
            _parse_prometheus_metric(metrics_resp.text, "inference_audit_dropped_total")
            >= 2.0
        )
        assert (
            _parse_prometheus_metric(metrics_resp.text, "inference_audit_logged_total") == 0.0
        )

    # 2. Disabled audit logger -> /predict still succeeds and increments dropped counter
    disabled_log_path = tmp_path / "disabled.jsonl"
    disabled_settings = _make_settings(
        inference_log_enabled=False,
        inference_log_path=disabled_log_path,
        drift_status_path=drift_status_path,
    )
    disabled_app = create_app(
        settings=disabled_settings,
        model_manager=ModelManager(disabled_settings, loader_fn=lambda _cfg: loaded),
        metrics=ServingMetrics(),
    )

    with TestClient(disabled_app) as client:
        resp = client.post(
            "/predict",
            json={"features": trained_bundle["malignant_sample"]},
        )
        assert resp.status_code == 200
        assert resp.json()["prediction"] in (0, 1)

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert (
            _parse_prometheus_metric(metrics_resp.text, "inference_audit_dropped_total") == 1.0
        )
        assert not disabled_log_path.exists()
