from __future__ import annotations

import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

logger = logging.getLogger(__name__)


def _extract_finite_float(
    payload: dict[str, Any],
    key: str,
    *,
    default: float = 0.0,
) -> float:
    raw = payload.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"Field '{key}' must be numeric, got {type(raw).__name__}.")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Field '{key}' must be finite, got {raw!r}.")
    return value


class ServingMetrics:
    """Prometheus instrumentation for the FastAPI inference service."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()

        self.http_requests_total = Counter(
            "http_requests_total",
            "Total number of HTTP requests handled by the serving API.",
            ("method", "endpoint", "status_code"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency in seconds.",
            ("method", "endpoint"),
            registry=self.registry,
        )
        self.inference_predictions_total = Counter(
            "inference_predictions_total",
            "Total number of predictions produced by the loaded model.",
            ("model_name", "model_version", "predicted_class"),
            registry=self.registry,
        )
        self.inference_prediction_duration_seconds = Histogram(
            "inference_prediction_duration_seconds",
            "Model inference execution duration in seconds.",
            ("model_name", "model_version"),
            registry=self.registry,
        )
        self.inference_errors_total = Counter(
            "inference_errors_total",
            "Total number of inference and model serving errors.",
            ("error_type",),
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "model_loaded",
            "Indicator of whether the target model is loaded in memory (1=yes, 0=no).",
            registry=self.registry,
        )
        self.model_info = Gauge(
            "model_info",
            "Static metadata gauge for the currently loaded model version.",
            ("model_name", "model_alias", "model_version", "run_id"),
            registry=self.registry,
        )
        self.inference_audit_logged_total = Counter(
            "inference_audit_logged_total",
            "Total number of inference audit records successfully persisted.",
            registry=self.registry,
        )
        self.inference_audit_dropped_total = Counter(
            "inference_audit_dropped_total",
            "Total number of inference audit records dropped before or during persistence.",
            registry=self.registry,
        )
        self.mlops_data_drift_detected = Gauge(
            "mlops_data_drift_detected",
            "Indicator of whether dataset-level data drift was detected (1=yes, 0=no).",
            registry=self.registry,
        )
        self.mlops_data_drift_share = Gauge(
            "mlops_data_drift_share",
            "Share of monitored features exhibiting statistical drift.",
            registry=self.registry,
        )
        self.mlops_drifted_features_count = Gauge(
            "mlops_drifted_features_count",
            "Number of monitored features exhibiting statistical drift.",
            registry=self.registry,
        )
        self.mlops_key_features_drifted_count = Gauge(
            "mlops_key_features_drifted_count",
            "Number of key monitored features exhibiting statistical drift.",
            registry=self.registry,
        )
        self.mlops_drift_last_run_timestamp_seconds = Gauge(
            "mlops_drift_last_run_timestamp_seconds",
            "Unix timestamp (seconds) of the latest completed drift evaluation run.",
            registry=self.registry,
        )

        self.model_loaded.set(0.0)
        self.mlops_data_drift_detected.set(0.0)
        self.mlops_data_drift_share.set(0.0)
        self.mlops_drifted_features_count.set(0.0)
        self.mlops_key_features_drifted_count.set(0.0)
        self.mlops_drift_last_run_timestamp_seconds.set(0.0)

    def set_model_loaded(self, loaded_model: Any) -> None:
        """Mark the service as holding a loaded model and refresh model_info labels."""
        self.model_loaded.set(1.0)
        self.model_info.clear()
        self.model_info.labels(
            model_name=str(loaded_model.model_name),
            model_alias=str(loaded_model.model_alias),
            model_version=str(loaded_model.model_version),
            run_id=str(loaded_model.run_id),
        ).set(1.0)

    def set_model_unloaded(self) -> None:
        """Mark the service as running without a loaded model."""
        self.model_loaded.set(0.0)
        self.model_info.clear()

    def record_prediction(
        self,
        model_name: str,
        model_version: str,
        predicted_class: str,
        duration_seconds: float | None = None,
    ) -> None:
        """Record a single prediction outcome and optional inference latency."""
        self.inference_predictions_total.labels(
            model_name=model_name,
            model_version=model_version,
            predicted_class=predicted_class,
        ).inc()
        if duration_seconds is not None:
            self.observe_prediction_duration(
                model_name=model_name,
                model_version=model_version,
                duration_seconds=duration_seconds,
            )

    def observe_prediction_duration(
        self,
        model_name: str,
        model_version: str,
        duration_seconds: float,
    ) -> None:
        """Observe model inference execution duration in seconds."""
        self.inference_prediction_duration_seconds.labels(
            model_name=model_name,
            model_version=model_version,
        ).observe(max(0.0, float(duration_seconds)))

    def record_error(self, error_type: str) -> None:
        """Increment the inference error counter for the given error category."""
        self.inference_errors_total.labels(error_type=error_type).inc()

    def record_audit_logged(self, count: int = 1) -> None:
        """Increment the counter of persisted inference audit log records."""
        if count > 0:
            self.inference_audit_logged_total.inc(count)

    def record_audit_dropped(self, count: int = 1) -> None:
        """Increment the counter of dropped inference audit log records."""
        if count > 0:
            self.inference_audit_dropped_total.inc(count)

    def refresh_drift_metrics_from_file(self, path: Path | str) -> bool:
        """Load the latest drift status JSON file and update Prometheus drift gauges."""
        status_path = Path(path)
        if not status_path.is_file():
            return False

        try:
            raw_text = status_path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Expected JSON object in drift status file, got {type(payload).__name__}."
                )

            raw_detected = payload.get("dataset_drift_detected", False)
            if isinstance(raw_detected, bool):
                detected_val = 1.0 if raw_detected else 0.0
            elif isinstance(raw_detected, int | float) and math.isfinite(
                float(raw_detected)
            ):
                detected_val = 1.0 if float(raw_detected) != 0.0 else 0.0
            else:
                raise ValueError(
                    f"Field 'dataset_drift_detected' must be bool or finite number, got {raw_detected!r}."
                )

            drift_share = _extract_finite_float(
                payload, "drifted_features_share", default=0.0
            )
            drifted_count = _extract_finite_float(
                payload, "drifted_features_count", default=0.0
            )
            key_drifted_count = _extract_finite_float(
                payload, "key_features_drifted_count", default=0.0
            )

            if payload.get("timestamp_epoch") is not None:
                timestamp_epoch = _extract_finite_float(
                    payload, "timestamp_epoch", default=0.0
                )
            elif isinstance(payload.get("timestamp"), str):
                timestamp_epoch = datetime.fromisoformat(
                    payload["timestamp"]
                ).timestamp()
            else:
                timestamp_epoch = 0.0
        except FileNotFoundError:
            return False
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(
                "Failed to parse drift status file %s: %s",
                status_path,
                exc,
            )
            return False

        self.mlops_data_drift_detected.set(detected_val)
        self.mlops_data_drift_share.set(drift_share)
        self.mlops_drifted_features_count.set(drifted_count)
        self.mlops_key_features_drifted_count.set(key_drifted_count)
        self.mlops_drift_last_run_timestamp_seconds.set(timestamp_epoch)
        return True

    def observe_http_request(
        self,
        method: str,
        endpoint: str,
        status_code: int | str,
        duration_seconds: float,
    ) -> None:
        """Record HTTP request count and duration metrics."""
        self.http_requests_total.labels(
            method=method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()
        self.http_request_duration_seconds.labels(
            method=method,
            endpoint=endpoint,
        ).observe(max(0.0, float(duration_seconds)))

    def render(self) -> tuple[bytes, str]:
        """Serialize registered Prometheus metrics and return payload with content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
