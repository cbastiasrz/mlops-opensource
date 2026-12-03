from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest


class AuditCollectorMetrics:
    """Prometheus metrics for the Parquet Audit Collector."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.records_written_total = Counter(
            "mlops_audit_records_written_total",
            "Total inference audit records persisted to partitioned Parquet.",
            ["model_name"],
            registry=self.registry,
        )
        self.batches_flushed_total = Counter(
            "mlops_audit_batches_flushed_total",
            "Total Parquet partition files flushed to object storage.",
            ["model_name"],
            registry=self.registry,
        )
        self.errors_total = Counter(
            "mlops_audit_errors_total",
            "Total errors encountered while writing or uploading Parquet audit files.",
            ["reason"],
            registry=self.registry,
        )
        self.buffer_size = Gauge(
            "mlops_audit_buffer_records",
            "Current number of buffered inference audit records pending flush.",
            registry=self.registry,
        )

    def render_latest(self) -> bytes:
        return generate_latest(self.registry)
