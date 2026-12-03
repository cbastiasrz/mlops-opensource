from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

import httpx

from src.common.contracts import AuditEvent, AuditEventBatch
from src.runtime.metrics import RuntimeMetrics

logger = logging.getLogger(__name__)


class AsyncAuditClient:
    """Strictly non-blocking async HTTP audit shipper with bounded in-memory queue."""

    def __init__(
        self,
        *,
        collector_url: str,
        runtime_group: str,
        enabled: bool = True,
        queue_size: int = 2048,
        batch_size: int = 50,
        flush_interval_seconds: float = 1.0,
        timeout_seconds: float = 2.0,
        metrics: RuntimeMetrics | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.collector_url = collector_url.rstrip("/")
        self.runtime_group = runtime_group
        self.enabled = enabled
        self.queue_size = queue_size
        self.batch_size = batch_size
        self.flush_interval_seconds = flush_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.metrics = metrics
        self._transport = transport

        self._queue: asyncio.Queue[AuditEvent] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._client: httpx.AsyncClient | None = None
        self._stop_event: asyncio.Event | None = None
        self.dropped_count = 0
        self.sent_count = 0

    def _record_drop(self, reason: str, count: int = 1) -> None:
        self.dropped_count += count
        if self.metrics is not None:
            self.metrics.audit_dropped_total.labels(
                runtime_group=self.runtime_group,
                reason=reason,
            ).inc(count)

    async def start(self) -> None:
        if not self.enabled or self._worker_task is not None:
            return
        self._queue = asyncio.Queue(maxsize=self.queue_size)
        self._stop_event = asyncio.Event()
        self._client = httpx.AsyncClient(
            base_url=self.collector_url,
            timeout=httpx.Timeout(self.timeout_seconds),
            transport=self._transport,
        )
        self._worker_task = asyncio.create_task(self._run_loop(), name="runtime-audit-shipper")

    def enqueue(self, event: AuditEvent) -> bool:
        """Non-blocking enqueue. Never awaits; drops safely if full or not started."""
        if not self.enabled or self._queue is None:
            return False
        try:
            self._queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            self._record_drop("queue_full", 1)
            return False

    async def _send_batch(self, events: list[AuditEvent]) -> None:
        if not events or self._client is None:
            return
        payload = AuditEventBatch(events=events).model_dump(mode="json")
        try:
            resp = await self._client.post("/v1/events", json=payload)
            if resp.status_code >= 400:
                logger.warning(
                    "Audit collector returned HTTP %d for %d events.",
                    resp.status_code,
                    len(events),
                )
                self._record_drop("http_error", len(events))
            else:
                self.sent_count += len(events)
        except Exception as exc:
            logger.warning("Failed to ship %d audit events: %s", len(events), exc)
            self._record_drop("http_error", len(events))

    async def _run_loop(self) -> None:
        assert self._queue is not None and self._stop_event is not None
        pending: list[AuditEvent] = []
        loop = asyncio.get_running_loop()
        last_flush = loop.time()

        while not self._stop_event.is_set() or not self._queue.empty():
            remaining = max(0.05, self.flush_interval_seconds - (loop.time() - last_flush))
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                pending.append(item)
                while len(pending) < self.batch_size:
                    try:
                        pending.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
            except TimeoutError:
                pass

            now = loop.time()
            should_flush = len(pending) >= self.batch_size or (
                pending and (now - last_flush) >= self.flush_interval_seconds
            )
            if should_flush:
                batch = pending
                pending = []
                await self._send_batch(batch)
                last_flush = loop.time()

        if pending:
            await self._send_batch(pending)

    async def flush_now(self) -> None:
        """Drain currently queued items and send immediately (useful in tests/shutdown)."""
        if self._queue is None:
            return
        drained: list[AuditEvent] = []
        while True:
            try:
                drained.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if drained:
            await self._send_batch(drained)

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=3.0)
            except TimeoutError:
                self._worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._worker_task
            self._worker_task = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._queue = None
        self._stop_event = None

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "queued": self._queue.qsize() if self._queue is not None else 0,
            "sent": self.sent_count,
            "dropped": self.dropped_count,
        }
