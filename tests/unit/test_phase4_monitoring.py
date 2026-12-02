from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monitoring.evidently.alerting import (  # noqa: E402
    build_drift_alert_payload,
    send_webhook_alert,
    write_alert_record,
)
from monitoring.evidently.drift import (  # noqa: E402
    KEY_DRIFT_FEATURES,
    _parse_evidently_report_dict,
    evaluate_drift_decision,
)
from src.api.config import load_settings  # noqa: E402
from src.api.inference_logger import (  # noqa: E402
    AsyncInferenceLogger,
    build_inference_log_record,
)
from src.api.preprocessing import FEATURE_COLUMNS  # noqa: E402


def _sample_features() -> dict[str, float]:
    return {col: float(idx + 1) * 0.5 for idx, col in enumerate(FEATURE_COLUMNS)}


@contextmanager
def _load_drift_flow_with_stubs():
    stubbed: dict[str, types.ModuleType] = {}

    if "prefect" not in sys.modules:
        prefect_mod = types.ModuleType("prefect")
        deployments_mod = types.ModuleType("prefect.deployments")

        def _identity_decorator(*args, **kwargs):
            def _wrap(fn):
                return fn

            return _wrap

        prefect_mod.flow = _identity_decorator
        prefect_mod.task = _identity_decorator
        deployments_mod.run_deployment = MagicMock()
        prefect_mod.deployments = deployments_mod
        stubbed["prefect"] = prefect_mod
        stubbed["prefect.deployments"] = deployments_mod

    if "mlflow" not in sys.modules:
        mlflow_mod = types.ModuleType("mlflow")
        mlflow_mod.set_tracking_uri = MagicMock()
        mlflow_mod.set_experiment = MagicMock()
        mlflow_mod.start_run = MagicMock()
        mlflow_mod.log_params = MagicMock()
        mlflow_mod.set_tags = MagicMock()
        mlflow_mod.log_metrics = MagicMock()
        mlflow_mod.log_artifact = MagicMock()
        stubbed["mlflow"] = mlflow_mod

    module_name = "pipelines.flows.drift_monitoring_flow"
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


class TestAsyncInferenceLogger(unittest.TestCase):
    def test_build_inference_log_record_schema_and_utc_timestamp(self) -> None:
        features = _sample_features()
        non_utc_ts = datetime(2026, 6, 15, 10, 30, 0, tzinfo=timezone(timedelta(hours=-4)))

        record = build_inference_log_record(
            endpoint="/predict",
            model_name="breast-cancer-classifier",
            model_alias="champion",
            model_version="3",
            run_id="run-abc-123",
            features=features,
            prediction=1,
            predicted_label="benign",
            probability=0.94,
            probabilities={"malignant": 0.06, "benign": 0.94},
            latency_ms=4.5678,
            timestamp=non_utc_ts,
        )

        expected_keys = {
            "timestamp",
            "endpoint",
            "model_name",
            "model_alias",
            "model_version",
            "run_id",
            "features",
            "prediction",
            "predicted_label",
            "probability",
            "probabilities",
            "latency_ms",
        }
        self.assertEqual(set(record.keys()), expected_keys)
        parsed_ts = datetime.fromisoformat(record["timestamp"])
        self.assertEqual(parsed_ts.tzinfo, UTC)
        self.assertEqual(parsed_ts, datetime(2026, 6, 15, 14, 30, 0, tzinfo=UTC))
        self.assertEqual(record["endpoint"], "/predict")
        self.assertEqual(record["model_name"], "breast-cancer-classifier")
        self.assertEqual(record["model_alias"], "champion")
        self.assertEqual(record["model_version"], "3")
        self.assertEqual(record["run_id"], "run-abc-123")
        self.assertEqual(len(record["features"]), len(FEATURE_COLUMNS))
        self.assertEqual(record["prediction"], 1)
        self.assertEqual(record["predicted_label"], "benign")
        self.assertAlmostEqual(record["probability"], 0.94)
        self.assertEqual(record["probabilities"], {"malignant": 0.06, "benign": 0.94})
        self.assertEqual(record["latency_ms"], 4.568)

        default_ts_record = build_inference_log_record(
            endpoint="/predict",
            model_name="m",
            model_alias="champion",
            model_version="1",
            run_id="r1",
            features={"mean radius": 12.0},
            prediction=0,
            predicted_label="malignant",
            probability=None,
            probabilities=None,
            latency_ms=-1.0,
        )
        parsed_default_ts = datetime.fromisoformat(default_ts_record["timestamp"])
        self.assertEqual(parsed_default_ts.tzinfo, UTC)
        self.assertEqual(default_ts_record["latency_ms"], 0.0)
        self.assertIsNone(default_ts_record["probability"])
        self.assertIsNone(default_ts_record["probabilities"])

    def test_async_logger_enqueues_drains_writes_jsonl_and_invokes_callback(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                log_file = Path(tmp_dir) / "nested" / "predictions.jsonl"
                logged_counts: list[int] = []
                dropped_counts: list[int] = []

                audit_logger = AsyncInferenceLogger(
                    log_file,
                    enabled=True,
                    max_queue_size=16,
                    batch_size=2,
                    on_logged=logged_counts.append,
                    on_dropped=dropped_counts.append,
                )
                await audit_logger.start()
                self.assertTrue(audit_logger.is_running)

                features = _sample_features()
                for idx in range(5):
                    rec = build_inference_log_record(
                        endpoint="/predict",
                        model_name="breast-cancer-classifier",
                        model_alias="champion",
                        model_version="2",
                        run_id=f"run-{idx}",
                        features=features,
                        prediction=idx % 2,
                        predicted_label="benign" if idx % 2 else "malignant",
                        probability=0.85,
                        probabilities={"malignant": 0.15, "benign": 0.85},
                        latency_ms=1.25,
                    )
                    self.assertTrue(audit_logger.enqueue(rec))

                await audit_logger.stop()
                self.assertFalse(audit_logger.is_running)
                self.assertEqual(audit_logger.logged_count, 5)
                self.assertEqual(audit_logger.dropped_count, 0)
                self.assertEqual(sum(logged_counts), 5)
                self.assertEqual(dropped_counts, [])

                lines = log_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 5)
                parsed = [json.loads(line) for line in lines]
                self.assertEqual([item["run_id"] for item in parsed], [f"run-{i}" for i in range(5)])
                self.assertEqual(len(parsed[0]["features"]), len(FEATURE_COLUMNS))

        asyncio.run(_run())

    def test_async_logger_drops_gracefully_when_disabled_not_started_or_queue_full(self) -> None:
        sample_record = build_inference_log_record(
            endpoint="/predict",
            model_name="breast-cancer-classifier",
            model_alias="champion",
            model_version="1",
            run_id="run-drop",
            features={"mean radius": 14.0},
            prediction=1,
            predicted_label="benign",
            probability=0.9,
            probabilities={"malignant": 0.1, "benign": 0.9},
            latency_ms=1.0,
        )

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                # 1. Disabled logger
                disabled_drops: list[int] = []
                disabled_logger = AsyncInferenceLogger(
                    Path(tmp_dir) / "disabled.jsonl",
                    enabled=False,
                    on_dropped=disabled_drops.append,
                )
                await disabled_logger.start()
                self.assertFalse(disabled_logger.is_running)
                self.assertFalse(disabled_logger.enqueue(sample_record))
                self.assertEqual(disabled_logger.dropped_count, 1)
                self.assertEqual(disabled_drops, [1])

                # 2. Not started logger
                unstarted_drops: list[int] = []
                unstarted_logger = AsyncInferenceLogger(
                    Path(tmp_dir) / "unstarted.jsonl",
                    enabled=True,
                    on_dropped=unstarted_drops.append,
                )
                self.assertFalse(unstarted_logger.enqueue(sample_record))
                self.assertEqual(unstarted_logger.dropped_count, 1)
                self.assertEqual(unstarted_drops, [1])

                # 3. Queue full (enqueue synchronously before consumer task gets a turn)
                full_drops: list[int] = []
                full_logged: list[int] = []
                bounded_path = Path(tmp_dir) / "bounded.jsonl"
                bounded_logger = AsyncInferenceLogger(
                    bounded_path,
                    enabled=True,
                    max_queue_size=1,
                    on_logged=full_logged.append,
                    on_dropped=full_drops.append,
                )
                await bounded_logger.start()
                self.assertTrue(bounded_logger.enqueue(sample_record))
                self.assertFalse(bounded_logger.enqueue(sample_record))
                self.assertEqual(bounded_logger.dropped_count, 1)
                self.assertEqual(full_drops, [1])

                await bounded_logger.stop()
                self.assertEqual(bounded_logger.logged_count, 1)
                self.assertEqual(sum(full_logged), 1)
                lines = bounded_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 1)

        asyncio.run(_run())


class TestPhase4ServingConfig(unittest.TestCase):
    def test_load_settings_phase4_env_overrides(self) -> None:
        settings = load_settings(
            {
                "INFERENCE_LOG_ENABLED": "false",
                "INFERENCE_LOG_PATH": "/tmp/custom/predictions.jsonl",
                "INFERENCE_LOG_QUEUE_SIZE": "512",
                "DRIFT_STATUS_PATH": "/tmp/custom/drift_status.json",
            }
        )
        self.assertFalse(settings.inference_log_enabled)
        self.assertEqual(settings.inference_log_path, "/tmp/custom/predictions.jsonl")
        self.assertEqual(settings.inference_log_queue_size, 512)
        self.assertEqual(settings.drift_status_path, "/tmp/custom/drift_status.json")

        enabled_yes = load_settings({"INFERENCE_LOG_ENABLED": "yes"})
        self.assertTrue(enabled_yes.inference_log_enabled)

    def test_load_settings_rejects_invalid_boolean_and_queue_size(self) -> None:
        with self.assertRaises(ValueError):
            load_settings({"INFERENCE_LOG_ENABLED": "maybe"})

        for bad_queue_size in ("0", "-10", "not-an-int"):
            with self.subTest(queue_size=bad_queue_size):
                with self.assertRaises(ValueError):
                    load_settings({"INFERENCE_LOG_QUEUE_SIZE": bad_queue_size})


class TestEvidentlyDriftLogic(unittest.TestCase):
    def test_key_drift_features_has_10_valid_clinical_features(self) -> None:
        self.assertEqual(len(KEY_DRIFT_FEATURES), 10)
        self.assertEqual(len(set(KEY_DRIFT_FEATURES)), 10)
        feature_set = set(FEATURE_COLUMNS)
        for feature in KEY_DRIFT_FEATURES:
            self.assertIn(
                feature,
                feature_set,
                f"Key drift feature '{feature}' is not in FEATURE_COLUMNS",
            )

    def test_evaluate_drift_decision_thresholds(self) -> None:
        # 1. Share >= threshold triggers dataset drift and alert
        drifted_many = list(FEATURE_COLUMNS[:10])
        decision_share = evaluate_drift_decision(
            drifted_many,
            total_columns=30,
            drift_share_threshold=0.30,
            key_feature_drift_count_threshold=3,
        )
        self.assertAlmostEqual(decision_share["drifted_features_share"], 10 / 30)
        self.assertTrue(decision_share["dataset_drift_detected"])
        self.assertTrue(decision_share["alert_triggered"])

        # 2. Key clinical features >= threshold triggers alert even when overall share < threshold
        key_only = list(KEY_DRIFT_FEATURES[:3])
        decision_key = evaluate_drift_decision(
            key_only,
            total_columns=30,
            drift_share_threshold=0.30,
            key_feature_drift_count_threshold=3,
        )
        self.assertAlmostEqual(decision_key["drifted_features_share"], 0.10)
        self.assertEqual(decision_key["key_features_drifted_count"], 3)
        self.assertFalse(decision_key["dataset_drift_detected"])
        self.assertTrue(decision_key["alert_triggered"])

        # 3. Below both thresholds -> no alert
        minor_drift = ["mean smoothness", "mean radius"]
        decision_ok = evaluate_drift_decision(
            minor_drift,
            total_columns=30,
            drift_share_threshold=0.30,
            key_feature_drift_count_threshold=3,
        )
        self.assertEqual(decision_ok["drifted_features_count"], 2)
        self.assertEqual(decision_ok["key_features_drifted_count"], 1)
        self.assertFalse(decision_ok["dataset_drift_detected"])
        self.assertFalse(decision_ok["alert_triggered"])

    def test_parse_evidently_report_dict_extracts_columns_and_missing_share(self) -> None:
        report_dict = {
            "metrics": [
                {
                    "metric": "DatasetDriftMetric",
                    "result": {
                        "dataset_drift": True,
                        "drift_share": 0.3,
                        "number_of_drifted_columns": 2,
                    },
                },
                {
                    "metric": "DataDriftTable",
                    "result": {
                        "drift_by_columns": {
                            "worst radius": {"drift_detected": True, "drift_score": 0.001},
                            "mean radius": {"drift_detected": True, "drift_score": 0.002},
                            "mean texture": {"drift_detected": False, "drift_score": 0.45},
                        }
                    },
                },
                {
                    "metric": "DatasetMissingValuesMetric",
                    "result": {
                        "current": {
                            "share_of_missing_values": 0.025,
                        }
                    },
                },
            ]
        }

        parsed = _parse_evidently_report_dict(report_dict, FEATURE_COLUMNS)
        self.assertEqual(parsed["drifted_columns"], ["mean radius", "worst radius"])
        self.assertTrue(parsed["evidently_dataset_drift"])
        self.assertAlmostEqual(parsed["missing_values_share"], 0.025)


class TestEvidentlyAlerting(unittest.TestCase):
    def test_build_drift_alert_payload_structure_and_slack_text(self) -> None:
        summary = {
            "drifted_features_count": 12,
            "total_features_count": 30,
            "drifted_features_share": 0.40,
            "key_features_drifted": ["mean radius", "worst area", "worst radius"],
            "key_features_drifted_count": 3,
            "current_rows": 120,
            "missing_values_share": 0.01,
        }
        payload = build_drift_alert_payload(summary, severity="critical")

        self.assertEqual(payload["event"], "model_data_drift_detected")
        self.assertEqual(payload["severity"], "critical")
        self.assertIn("timestamp", payload)
        parsed_ts = datetime.fromisoformat(payload["timestamp"])
        self.assertEqual(parsed_ts.tzinfo, UTC)
        self.assertIn("[CRITICAL]", payload["text"])
        self.assertIn("12/30", payload["text"])
        self.assertIn("40.0%", payload["text"])
        self.assertIn("mean radius", payload["text"])
        self.assertEqual(payload["drift_summary"]["current_rows"], 120)

        with self.assertRaises(ValueError):
            build_drift_alert_payload(summary, severity="urgent")

    def test_write_alert_record_appends_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            alerts_file = Path(tmp_dir) / "alerts" / "alerts.jsonl"
            p1 = build_drift_alert_payload({"drifted_features_count": 3}, severity="warning")
            p2 = build_drift_alert_payload({"drifted_features_count": 15}, severity="critical")

            write_alert_record(p1, alerts_file)
            write_alert_record(p2, alerts_file)

            lines = alerts_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            records = [json.loads(line) for line in lines]
            self.assertEqual(records[0]["severity"], "warning")
            self.assertEqual(records[1]["severity"], "critical")

    def test_send_webhook_alert_unconfigured_invalid_and_mocked_success(self) -> None:
        alert_payload = build_drift_alert_payload(
            {"drifted_features_count": 10, "total_features_count": 30},
            severity="warning",
        )

        # 1. Unconfigured
        with patch.dict(os.environ, {}, clear=True):
            res_unconfigured = send_webhook_alert(alert_payload)
        self.assertFalse(res_unconfigured["sent"])
        self.assertEqual(res_unconfigured["reason"], "webhook_not_configured")

        # 2. Non-http(s) URL rejected
        for bad_url in ("ftp://hooks.example.com/alert", "file:///etc/passwd", "not-a-url"):
            with self.subTest(bad_url=bad_url):
                res_invalid = send_webhook_alert(alert_payload, webhook_url=bad_url)
                self.assertFalse(res_invalid["sent"])
                self.assertEqual(res_invalid["reason"], "invalid_webhook_url")

        # 3. Valid HTTPS POST mocked with 200 response
        mock_response = MagicMock()
        mock_response.status = 200
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_response
        mock_cm.__exit__.return_value = False

        with patch(
            "monitoring.evidently.alerting.urllib_request.urlopen",
            return_value=mock_cm,
        ) as mock_urlopen:
            res_ok = send_webhook_alert(
                alert_payload,
                webhook_url="https://hooks.example.com/services/abc",
                timeout_seconds=5.0,
            )

        self.assertTrue(res_ok["sent"])
        self.assertEqual(res_ok["reason"], "delivered")
        self.assertEqual(res_ok["status_code"], 200)
        self.assertEqual(mock_urlopen.call_count, 1)

        sent_request = mock_urlopen.call_args.args[0]
        self.assertEqual(sent_request.get_method(), "POST")
        self.assertEqual(sent_request.full_url, "https://hooks.example.com/services/abc")
        self.assertEqual(sent_request.get_header("Content-type"), "application/json")
        decoded_body = json.loads(sent_request.data.decode("utf-8"))
        self.assertEqual(decoded_body["event"], "model_data_drift_detected")
        self.assertIn("text", decoded_body)


class TestDriftMonitoringFlowOrchestration(unittest.TestCase):
    def test_flow_orchestrates_four_tasks_and_respects_auto_retraining_flag(self) -> None:
        with _load_drift_flow_with_stubs() as mod:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                drift_summary_stub = {
                    "status": "drift_detected",
                    "dataset_drift_detected": True,
                    "drifted_features_share": 0.5,
                    "drifted_features_count": 15,
                    "total_features_count": 30,
                    "key_features_drifted_count": 5,
                    "key_features_drifted": list(KEY_DRIFT_FEATURES[:5]),
                    "reference_rows": 455,
                    "current_rows": 60,
                    "missing_values_share": 0.0,
                    "alert_triggered": True,
                    "mlflow_run_id": "mlflow-drift-run-1",
                }

                # Case A: auto_trigger_retraining=False -> logs alert, skips retraining
                call_order_a: list[str] = []

                def fake_ref(**kwargs):
                    call_order_a.append("load_reference")
                    return {"reference_path": str(tmp_path / "train.csv"), "row_count": 455}

                def fake_logs(**kwargs):
                    call_order_a.append("load_logs")
                    return {
                        "inference_log_path": str(tmp_path / "predictions.jsonl"),
                        "exists": True,
                        "row_count": 60,
                    }

                def fake_analysis(**kwargs):
                    call_order_a.append("run_analysis")
                    return dict(drift_summary_stub)

                alerts_path_a = tmp_path / "alerts_a.jsonl"
                with (
                    patch.object(mod, "load_reference_data_task", side_effect=fake_ref),
                    patch.object(mod, "load_production_logs_task", side_effect=fake_logs),
                    patch.object(mod, "run_evidently_analysis_task", side_effect=fake_analysis),
                    patch.object(
                        mod,
                        "send_webhook_alert",
                        return_value={"sent": False, "reason": "webhook_not_configured"},
                    ),
                    patch.object(mod, "_trigger_retraining_deployment") as mock_trigger_a,
                ):
                    result_a = mod.drift_monitoring_pipeline_flow(
                        reports_dir=str(tmp_path),
                        alerts_path=str(alerts_path_a),
                        auto_trigger_retraining=False,
                    )

                self.assertEqual(call_order_a, ["load_reference", "load_logs", "run_analysis"])
                self.assertTrue(result_a["alerting"]["alert_triggered"])
                self.assertTrue(result_a["alerting"]["alert_logged"])
                self.assertEqual(result_a["alerting"]["severity"], "critical")
                self.assertFalse(result_a["alerting"]["retraining_triggered"])
                mock_trigger_a.assert_not_called()
                self.assertTrue(alerts_path_a.is_file())
                self.assertEqual(len(alerts_path_a.read_text(encoding="utf-8").splitlines()), 1)

                # Case B: auto_trigger_retraining=True -> logs alert AND triggers retraining
                alerts_path_b = tmp_path / "alerts_b.jsonl"
                with (
                    patch.object(mod, "load_reference_data_task", side_effect=fake_ref),
                    patch.object(mod, "load_production_logs_task", side_effect=fake_logs),
                    patch.object(mod, "run_evidently_analysis_task", side_effect=fake_analysis),
                    patch.object(
                        mod,
                        "send_webhook_alert",
                        return_value={"sent": True, "reason": "delivered", "status_code": 200},
                    ),
                    patch.object(
                        mod,
                        "_trigger_retraining_deployment",
                        return_value={
                            "retraining_triggered": True,
                            "retraining_deployment": mod.DEFAULT_TRAINING_DEPLOYMENT_NAME,
                            "retraining_flow_run_id": "flow-run-999",
                        },
                    ) as mock_trigger_b,
                ):
                    result_b = mod.drift_monitoring_pipeline_flow(
                        reports_dir=str(tmp_path),
                        alerts_path=str(alerts_path_b),
                        auto_trigger_retraining=True,
                    )

                mock_trigger_b.assert_called_once_with(mod.DEFAULT_TRAINING_DEPLOYMENT_NAME)
                self.assertTrue(result_b["alerting"]["alert_triggered"])
                self.assertTrue(result_b["alerting"]["retraining_triggered"])
                self.assertEqual(result_b["alerting"]["retraining_flow_run_id"], "flow-run-999")
                self.assertTrue(alerts_path_b.is_file())

                # Case C: no drift alert -> no alert file written, no retraining triggered
                no_drift_summary = {
                    **drift_summary_stub,
                    "status": "ok",
                    "dataset_drift_detected": False,
                    "alert_triggered": False,
                }
                alerts_path_c = tmp_path / "alerts_c.jsonl"
                with (
                    patch.object(mod, "load_reference_data_task", side_effect=fake_ref),
                    patch.object(mod, "load_production_logs_task", side_effect=fake_logs),
                    patch.object(
                        mod, "run_evidently_analysis_task", return_value=no_drift_summary
                    ),
                    patch.object(mod, "_trigger_retraining_deployment") as mock_trigger_c,
                ):
                    result_c = mod.drift_monitoring_pipeline_flow(
                        reports_dir=str(tmp_path),
                        alerts_path=str(alerts_path_c),
                        auto_trigger_retraining=True,
                    )

                mock_trigger_c.assert_not_called()
                self.assertFalse(result_c["alerting"]["alert_triggered"])
                self.assertFalse(result_c["alerting"]["alert_logged"])
                self.assertFalse(result_c["alerting"]["retraining_triggered"])
                self.assertFalse(alerts_path_c.exists())


if __name__ == "__main__":
    unittest.main()
