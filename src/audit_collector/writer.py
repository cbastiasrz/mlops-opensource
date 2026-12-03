from __future__ import annotations

import io
import logging
import threading
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from src.audit_collector.config import AuditCollectorSettings
from src.audit_collector.metrics import AuditCollectorMetrics
from src.common.contracts import AuditEvent

logger = logging.getLogger(__name__)

AUDIT_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("event_id", pa.string()),
        pa.field("timestamp", pa.string()),
        pa.field("model_name", pa.string()),
        pa.field("model_version", pa.string()),
        pa.field("runtime_group", pa.string()),
        pa.field("prediction", pa.int64()),
        pa.field("predicted_label", pa.string()),
        pa.field("probability", pa.float64()),
        pa.field("latency_ms", pa.float64()),
        pa.field("features_json", pa.string()),
    ]
)


def _extract_partition_date(timestamp_iso: str) -> str:
    try:
        parsed = datetime.fromisoformat(timestamp_iso.replace("Z", "+00:00"))
        return parsed.astimezone(UTC).strftime("%Y-%m-%d")
    except ValueError:
        return datetime.now(UTC).strftime("%Y-%m-%d")


def events_to_parquet_bytes(events: list[AuditEvent]) -> bytes:
    """Serialize AuditEvent list into compressed Parquet bytes with fixed multi-model schema."""
    columns: dict[str, list[Any]] = {
        "event_id": [],
        "timestamp": [],
        "model_name": [],
        "model_version": [],
        "runtime_group": [],
        "prediction": [],
        "predicted_label": [],
        "probability": [],
        "latency_ms": [],
        "features_json": [],
    }
    for ev in events:
        columns["event_id"].append(ev.event_id)
        columns["timestamp"].append(ev.timestamp)
        columns["model_name"].append(ev.model_name)
        columns["model_version"].append(ev.model_version)
        columns["runtime_group"].append(ev.runtime_group)
        columns["prediction"].append(int(ev.prediction))
        columns["predicted_label"].append(ev.predicted_label)
        columns["probability"].append(float(ev.probability) if ev.probability is not None else None)
        columns["latency_ms"].append(float(ev.latency_ms))
        columns["features_json"].append(ev.features_json)

    table = pa.Table.from_pydict(columns, schema=AUDIT_PARQUET_SCHEMA)
    sink = io.BytesIO()
    pq.write_table(table, sink, compression="snappy")
    return sink.getvalue()


class PartitionedParquetWriter:
    """Thread-safe bounded buffer that flushes partitioned Parquet files to S3 or local disk."""

    def __init__(
        self,
        settings: AuditCollectorSettings,
        *,
        metrics: AuditCollectorMetrics | None = None,
        s3_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics
        self._s3_client = s3_client
        self._lock = threading.Lock()
        self._buffer: list[AuditEvent] = []

    def _get_s3_client(self) -> Any:
        if self._s3_client is not None:
            return self._s3_client
        import boto3
        from botocore.config import Config

        self._s3_client = boto3.client(
            "s3",
            endpoint_url=self.settings.s3_endpoint_url,
            aws_access_key_id=self.settings.s3_access_key,
            aws_secret_access_key=self.settings.s3_secret_key,
            region_name=self.settings.s3_region,
            config=Config(s3={"addressing_style": "path"}),
        )
        return self._s3_client

    def add_events(self, events: list[AuditEvent]) -> dict[str, int]:
        accepted = 0
        dropped = 0
        with self._lock:
            remaining = max(0, self.settings.max_buffer_records - len(self._buffer))
            if remaining > 0:
                to_take = events[:remaining]
                self._buffer.extend(to_take)
                accepted = len(to_take)
            dropped = len(events) - accepted
            buf_len = len(self._buffer)

        if self.metrics is not None:
            self.metrics.buffer_size.set(buf_len)
            if dropped > 0:
                self.metrics.errors_total.labels(reason="buffer_overflow").inc(dropped)

        return {"accepted": accepted, "dropped": dropped, "buffered": buf_len}

    def buffered_count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def should_flush(self) -> bool:
        return self.buffered_count() >= self.settings.flush_batch_size

    def _write_partition(self, key: str, payload: bytes) -> str:
        if self.settings.local_output_dir is not None:
            out_path = self.settings.local_output_dir / key
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(".parquet.tmp")
            tmp_path.write_bytes(payload)
            tmp_path.replace(out_path)
            return str(out_path)

        client = self._get_s3_client()
        client.put_object(
            Bucket=self.settings.s3_bucket,
            Key=key,
            Body=payload,
            ContentType="application/octet-stream",
        )
        return f"s3://{self.settings.s3_bucket}/{key}"

    def flush(self) -> dict[str, Any]:
        with self._lock:
            if not self._buffer:
                return {"flushed_records": 0, "files_written": []}
            batch = self._buffer
            self._buffer = []
            if self.metrics is not None:
                self.metrics.buffer_size.set(0)

        grouped: dict[tuple[str, str], list[AuditEvent]] = defaultdict(list)
        for ev in batch:
            grouped[(ev.model_name, _extract_partition_date(ev.timestamp))].append(ev)

        ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        files_written: list[str] = []
        flushed_records = 0
        failed_events: list[AuditEvent] = []

        for (model_name, dt_str), part_events in grouped.items():
            key = f"model_name={model_name}/dt={dt_str}/part-{ts_slug}-{uuid4().hex[:8]}.parquet"
            try:
                parquet_bytes = events_to_parquet_bytes(part_events)
                location = self._write_partition(key, parquet_bytes)
                files_written.append(location)
                flushed_records += len(part_events)
                if self.metrics is not None:
                    self.metrics.records_written_total.labels(model_name=model_name).inc(
                        len(part_events)
                    )
                    self.metrics.batches_flushed_total.labels(model_name=model_name).inc()
            except Exception as exc:
                logger.exception("Failed to flush Parquet partition '%s': %s", key, exc)
                failed_events.extend(part_events)
                if self.metrics is not None:
                    self.metrics.errors_total.labels(reason="write_failed").inc()

        if failed_events:
            # Re-queue failed events up to max_buffer_records so transient outages do not lose data
            with self._lock:
                space = max(0, self.settings.max_buffer_records - len(self._buffer))
                if space > 0:
                    self._buffer = failed_events[:space] + self._buffer
                if self.metrics is not None:
                    self.metrics.buffer_size.set(len(self._buffer))

        return {
            "flushed_records": flushed_records,
            "failed_records": len(failed_events),
            "files_written": files_written,
        }
