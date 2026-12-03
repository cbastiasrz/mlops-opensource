from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class GatewayMetrics:
    """Prometheus metrics exposed by the FastAPI Multi-Model Gateway."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.http_requests_total = Counter(
            "http_requests_total",
            "Total HTTP requests handled by the Multi-Model Gateway.",
            ["method", "endpoint", "model_name", "status_code"],
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "Gateway HTTP request duration in seconds.",
            ["method", "endpoint", "model_name"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0),
            registry=self.registry,
        )
        self.multi_predict_duration_seconds = Histogram(
            "gateway_multi_predict_duration_seconds",
            "Total end-to-end duration of POST /v1/predict/multi fan-out calls.",
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0),
            registry=self.registry,
        )
        self.runtime_healthy = Gauge(
            "gateway_runtime_healthy",
            "Last observed health status of each downstream Golden Runtime (1=healthy, 0=unhealthy).",
            ["runtime_group"],
            registry=self.registry,
        )

    def render_latest(self) -> bytes:
        return generate_latest(self.registry)
