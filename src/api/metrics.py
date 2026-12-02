from __future__ import annotations

from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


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

        self.model_loaded.set(0.0)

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
