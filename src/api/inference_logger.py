from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 50
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0
DEFAULT_WARNING_INTERVAL_SECONDS = 30.0


def build_inference_log_record(
    endpoint: str,
    model_name: str,
    model_alias: str,
    model_version: str,
    run_id: str,
    features: Mapping[str, float],
    prediction: int,
    predicted_label: str,
    probability: float | None,
    probabilities: Mapping[str, float] | None,
    latency_ms: float,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Build a standardized JSON-serializable audit record for a prediction."""
    ts = timestamp if timestamp is not None else datetime.now(UTC)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    else:
        ts = ts.astimezone(UTC)

    return {
        "timestamp": ts.isoformat(),
        "endpoint": str(endpoint),
        "model_name": str(model_name),
        "model_alias": str(model_alias),
        "model_version": str(model_version),
        "run_id": str(run_id),
        "features": {str(key): float(val) for key, val in features.items()},
        "prediction": int(prediction),
        "predicted_label": str(predicted_label),
        "probability": float(probability) if probability is not None else None,
        "probabilities": (
            {str(key): float(val) for key, val in probabilities.items()}
            if probabilities is not None
            else None
        ),
        "latency_ms": round(max(0.0, float(latency_ms)), 3),
    }


class AsyncInferenceLogger:
    """Non-blocking background JSONL writer for inference audit logs."""

    def __init__(
        self,
        log_path: Path | str,
        *,
        enabled: bool = True,
        max_queue_size: int = 2048,
        batch_size: int = DEFAULT_BATCH_SIZE,
        warning_interval_seconds: float = DEFAULT_WARNING_INTERVAL_SECONDS,
        on_logged: Callable[[int], None] | None = None,
        on_dropped: Callable[[int], None] | None = None,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self._log_path = Path(log_path)
        self._enabled = bool(enabled)
        self._max_queue_size = int(max_queue_size)
        self._batch_size = int(batch_size)
        self._warning_interval_seconds = max(0.0, float(warning_interval_seconds))
        self._on_logged = on_logged
        self._on_dropped = on_dropped

        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._stopping = False

        self._logged_count = 0
        self._dropped_count = 0
        self._write_error_count = 0
        self._last_warning_by_reason: dict[str, float] = {}
        self._suppressed_warnings_by_reason: dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def max_queue_size(self) -> int:
        return self._max_queue_size

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def logged_count(self) -> int:
        return self._logged_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def write_error_count(self) -> int:
        return self._write_error_count

    def _ensure_parent_dir_sync(self) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_lines_sync(self, lines: list[str]) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write("".join(lines))

    def _log_rate_limited_warning(self, reason: str, message: str, *args: Any) -> None:
        now = time.monotonic()
        last_logged = self._last_warning_by_reason.get(reason)
        if last_logged is None or (now - last_logged) >= self._warning_interval_seconds:
            suppressed = self._suppressed_warnings_by_reason.pop(reason, 0)
            self._last_warning_by_reason[reason] = now
            if suppressed > 0:
                logger.warning(
                    f"{message} (suppressed %d similar warning(s))",
                    *args,
                    suppressed,
                )
            else:
                logger.warning(message, *args)
        else:
            self._suppressed_warnings_by_reason[reason] = (
                self._suppressed_warnings_by_reason.get(reason, 0) + 1
            )

    def _notify_logged(self, count: int) -> None:
        if count <= 0:
            return
        self._logged_count += count
        if self._on_logged is not None:
            try:
                self._on_logged(count)
            except Exception as exc:
                logger.warning("Inference audit on_logged callback failed: %s", exc)

    def _notify_dropped(
        self,
        count: int,
        *,
        reason: str,
        detail: str | None = None,
    ) -> None:
        if count <= 0:
            return
        self._dropped_count += count
        if self._on_dropped is not None:
            try:
                self._on_dropped(count)
            except Exception as exc:
                logger.warning("Inference audit on_dropped callback failed: %s", exc)

        if detail is not None:
            self._log_rate_limited_warning(
                reason,
                "Dropped %d inference audit record(s) (reason=%s, path=%s): %s",
                count,
                reason,
                self._log_path,
                detail,
            )
        else:
            self._log_rate_limited_warning(
                reason,
                "Dropped %d inference audit record(s) (reason=%s, path=%s)",
                count,
                reason,
                self._log_path,
            )

    async def start(self) -> None:
        """Start the background JSONL consumer task."""
        if not self._enabled:
            logger.info("Async inference audit logging is disabled.")
            return
        if self.is_running:
            return

        try:
            await asyncio.to_thread(self._ensure_parent_dir_sync)
        except OSError as exc:
            logger.warning(
                "Inference audit log directory %s is not writable at startup: %s",
                self._log_path.parent,
                exc,
            )

        self._queue = asyncio.Queue(maxsize=self._max_queue_size)
        self._stop_event = asyncio.Event()
        self._stopping = False
        self._task = asyncio.create_task(
            self._consumer_loop(),
            name="inference-audit-logger",
        )

    def enqueue(self, record: dict[str, Any]) -> bool:
        """Enqueue a prediction audit record without blocking the caller."""
        if not self._enabled:
            self._notify_dropped(1, reason="disabled")
            return False

        if (
            self._stopping
            or self._queue is None
            or self._task is None
            or self._task.done()
        ):
            self._notify_dropped(1, reason="not_started")
            return False

        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._notify_dropped(
                1,
                reason="queue_full",
                detail=f"queue capacity {self._max_queue_size} exhausted",
            )
            return False

        return True

    async def _flush_batch(self, batch: list[dict[str, Any]]) -> None:
        serialized_lines: list[str] = []
        for record in batch:
            try:
                serialized_lines.append(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            except (TypeError, ValueError) as exc:
                self._notify_dropped(1, reason="serialization_error", detail=str(exc))

        if not serialized_lines:
            return

        try:
            await asyncio.to_thread(self._write_lines_sync, serialized_lines)
        except OSError as exc:
            self._write_error_count += 1
            self._notify_dropped(
                len(serialized_lines),
                reason="write_error",
                detail=str(exc),
            )
            return

        self._notify_logged(len(serialized_lines))

    async def _consumer_loop(self) -> None:
        while True:
            queue = self._queue
            stop_event = self._stop_event
            if queue is None or stop_event is None:
                break

            batch: list[dict[str, Any]] = []
            try:
                batch.append(queue.get_nowait())
            except asyncio.QueueEmpty:
                if self._stopping:
                    break

                get_task = asyncio.create_task(queue.get())
                stop_task = asyncio.create_task(stop_event.wait())
                try:
                    done, pending = await asyncio.wait(
                        {get_task, stop_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    get_task.cancel()
                    stop_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.gather(
                            get_task, stop_task, return_exceptions=True
                        )
                    raise

                for pending_task in pending:
                    pending_task.cancel()
                if pending:
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.gather(*pending, return_exceptions=True)

                if get_task in done and not get_task.cancelled():
                    batch.append(get_task.result())
                elif self._stopping:
                    while len(batch) < self._batch_size:
                        try:
                            batch.append(queue.get_nowait())
                        except asyncio.QueueEmpty:
                            break
                    if not batch:
                        break

            while len(batch) < self._batch_size:
                try:
                    batch.append(queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            if batch:
                await self._flush_batch(batch)
                for _ in batch:
                    queue.task_done()

    async def stop(
        self,
        timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
    ) -> None:
        """Signal shutdown and drain remaining queued records before stopping."""
        task = self._task
        if task is None:
            self._stopping = False
            self._queue = None
            self._stop_event = None
            return

        self._stopping = True
        if self._stop_event is not None:
            self._stop_event.set()

        try:
            await asyncio.wait_for(task, timeout=max(0.0, float(timeout_seconds)))
        except TimeoutError:
            remaining = self._queue.qsize() if self._queue is not None else 0
            logger.warning(
                "Timed out waiting %.2fs for inference logger to drain %d record(s); cancelling task.",
                timeout_seconds,
                remaining,
            )
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        except asyncio.CancelledError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            raise
        finally:
            if self._queue is not None and not self._queue.empty():
                undrained = self._queue.qsize()
                self._notify_dropped(undrained, reason="shutdown_timeout")
            self._task = None
            self._queue = None
            self._stop_event = None
            self._stopping = False
