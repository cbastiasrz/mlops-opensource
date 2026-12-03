from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class RuntimeMetrics:
    """Prometheus metrics registry for a Golden Runtime worker."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.cache_hits_total = Counter(
            "mlops_worker_cache_hits_total",
            "Total L1 in-memory LRU cache hits for models.",
            ["runtime_group", "model_name"],
            registry=self.registry,
        )
        self.cache_misses_total = Counter(
            "mlops_worker_cache_misses_total",
            "Total L1 in-memory LRU cache misses requiring model load.",
            ["runtime_group", "model_name"],
            registry=self.registry,
        )
        self.cache_evictions_total = Counter(
            "mlops_worker_cache_evictions_total",
            "Total LRU evictions from L1 model cache.",
            ["runtime_group", "model_name"],
            registry=self.registry,
        )
        self.model_load_seconds = Histogram(
            "mlops_worker_model_load_seconds",
            "Model download and native load latency in seconds.",
            ["runtime_group", "model_name"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0),
            registry=self.registry,
        )
        self.models_loaded = Gauge(
            "mlops_worker_models_loaded",
            "Number of models currently resident in L1 memory.",
            ["runtime_group"],
            registry=self.registry,
        )
        self.predictions_total = Counter(
            "inference_predictions_total",
            "Total model predictions served by this runtime.",
            ["runtime_group", "model_name", "predicted_label"],
            registry=self.registry,
        )
        self.prediction_duration_seconds = Histogram(
            "inference_prediction_duration_seconds",
            "Model inference execution duration in seconds.",
            ["runtime_group", "model_name"],
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self.registry,
        )
        self.audit_dropped_total = Counter(
            "mlops_audit_dropped_total",
            "Total inference audit events dropped due to full queue or collector unavailability.",
            ["runtime_group", "reason"],
            registry=self.registry,
        )

    def render_latest(self) -> bytes:
        return generate_latest(self.registry)
