from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager
from typing import Any

import anyio
from fastapi import FastAPI, Response, status
from prometheus_client import CONTENT_TYPE_LATEST

from src.audit_collector.config import AuditCollectorSettings, load_audit_collector_settings
from src.audit_collector.metrics import AuditCollectorMetrics
from src.audit_collector.writer import PartitionedParquetWriter
from src.common.contracts import AuditEventBatch

logger = logging.getLogger(__name__)


def create_audit_collector_app(
    *,
    settings: AuditCollectorSettings | None = None,
    writer: PartitionedParquetWriter | None = None,
    metrics: AuditCollectorMetrics | None = None,
    s3_client: Any | None = None,
) -> FastAPI:
    cfg = settings or load_audit_collector_settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    audit_metrics = metrics or AuditCollectorMetrics()
    parquet_writer = writer or PartitionedParquetWriter(
        cfg,
        metrics=audit_metrics,
        s3_client=s3_client,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()

        async def _periodic_flush() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        stop_event.wait(),
                        timeout=cfg.flush_interval_seconds,
                    )
                except TimeoutError:
                    if parquet_writer.buffered_count() > 0:
                        await anyio.to_thread.run_sync(parquet_writer.flush)

        task = asyncio.create_task(_periodic_flush(), name="audit-collector-flusher")
        try:
            yield
        finally:
            stop_event.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            # Final flush on SIGTERM / shutdown
            if parquet_writer.buffered_count() > 0:
                await anyio.to_thread.run_sync(parquet_writer.flush)

    app = FastAPI(
        title="MLOps Partitioned Parquet Audit Collector",
        version="0.5.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.writer = parquet_writer
    app.state.metrics = audit_metrics

    @app.get("/health/live")
    async def health_live() -> dict[str, Any]:
        return {"status": "alive"}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "bucket": cfg.s3_bucket,
            "buffered_records": parquet_writer.buffered_count(),
            "mode": "local" if cfg.local_output_dir is not None else "s3",
        }

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(
            content=audit_metrics.render_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/v1/events", status_code=status.HTTP_202_ACCEPTED)
    async def ingest_events(payload: AuditEventBatch) -> dict[str, Any]:
        result = parquet_writer.add_events(payload.events)
        if parquet_writer.should_flush():
            flush_info = await anyio.to_thread.run_sync(parquet_writer.flush)
            result["auto_flushed_records"] = flush_info["flushed_records"]
        return result

    @app.post("/v1/flush")
    async def flush_now() -> dict[str, Any]:
        return await anyio.to_thread.run_sync(parquet_writer.flush)

    return app


app = create_audit_collector_app()
