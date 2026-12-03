from __future__ import annotations

import gc
import logging
import shutil
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.runtime.loaders import (
    ModelAdapter,
    download_mlflow_model_artifacts,
    load_native_adapter,
    resolve_mlflow_alias_version,
)
from src.runtime.metrics import RuntimeMetrics

logger = logging.getLogger(__name__)

ResolveVersionFn = Callable[[str, str, str], tuple[str, str]]
DownloadArtifactFn = Callable[[str, str, str, Path], Path]
LoadAdapterFn = Callable[[str, Path], ModelAdapter]


@dataclass
class CachedModelEntry:
    """In-memory L1 cached model entry."""

    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    runtime_group: str
    loader_type: str
    adapter: ModelAdapter
    disk_path: Path
    loaded_at: datetime
    last_checked_monotonic: float


def _release_gpu_cache_if_loaded() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception as exc:  # pragma: no cover - defensive GPU cleanup
        logger.debug("Skipping GPU cache cleanup: %s", exc)


class TwoLevelLRUModelCache:
    """Thread-safe 2-level (L1 RAM/VRAM + L2 atomic disk) LRU model cache with singleflight."""

    def __init__(
        self,
        *,
        runtime_group: str,
        mlflow_tracking_uri: str,
        cache_dir: Path | str,
        max_models_in_memory: int = 5,
        max_disk_models: int = 10,
        alias_refresh_ttl_seconds: float = 30.0,
        metrics: RuntimeMetrics | None = None,
        resolve_version_fn: ResolveVersionFn = resolve_mlflow_alias_version,
        download_artifact_fn: DownloadArtifactFn = download_mlflow_model_artifacts,
        load_adapter_fn: LoadAdapterFn = load_native_adapter,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_models_in_memory < 1:
            raise ValueError("max_models_in_memory must be >= 1.")
        if max_disk_models < 1:
            raise ValueError("max_disk_models must be >= 1.")
        if alias_refresh_ttl_seconds < 0.0:
            raise ValueError("alias_refresh_ttl_seconds must be >= 0.")

        self.runtime_group = runtime_group
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.cache_dir = Path(cache_dir)
        self.max_models_in_memory = max_models_in_memory
        self.max_disk_models = max_disk_models
        self.alias_refresh_ttl_seconds = alias_refresh_ttl_seconds
        self.metrics = metrics
        self._resolve_version_fn = resolve_version_fn
        self._download_artifact_fn = download_artifact_fn
        self._load_adapter_fn = load_adapter_fn
        self._clock_fn = clock_fn

        self._meta_lock = threading.Lock()
        self._l1: OrderedDict[str, CachedModelEntry] = OrderedDict()
        self._model_locks: dict[str, threading.Lock] = {}

        self._update_loaded_gauge()

    def _get_model_lock(self, model_name: str) -> threading.Lock:
        with self._meta_lock:
            lock = self._model_locks.get(model_name)
            if lock is None:
                lock = threading.Lock()
                self._model_locks[model_name] = lock
            return lock

    def _update_loaded_gauge(self) -> None:
        if self.metrics is not None:
            self.metrics.models_loaded.labels(runtime_group=self.runtime_group).set(
                len(self._l1)
            )

    def loaded_models_snapshot(self) -> dict[str, str]:
        with self._meta_lock:
            return {name: entry.model_version for name, entry in self._l1.items()}

    def _l2_version_dir(self, model_name: str, model_version: str) -> Path:
        safe_version = str(model_version).replace("/", "_")
        return self.cache_dir / model_name / f"v{safe_version}"

    def _ensure_l2_artifact(self, model_name: str, model_version: str) -> Path:
        target_dir = self._l2_version_dir(model_name, model_version)
        ready_marker = target_dir / ".ready"
        if ready_marker.is_file():
            try:
                ready_marker.touch()
            except OSError:
                pass
            return target_dir

        model_parent = target_dir.parent
        model_parent.mkdir(parents=True, exist_ok=True)

        # Clean up any stale incomplete directory before atomic publish
        if target_dir.exists() and not ready_marker.is_file():
            shutil.rmtree(target_dir, ignore_errors=True)

        tmp_dir = model_parent / f".tmp-v{model_version}-{uuid4().hex}"
        try:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            self._download_artifact_fn(
                self.mlflow_tracking_uri,
                model_name,
                model_version,
                tmp_dir,
            )
            (tmp_dir / ".ready").write_text(f"{model_version}\n", encoding="utf-8")
            try:
                tmp_dir.rename(target_dir)
            except OSError:
                if ready_marker.is_file():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                else:
                    shutil.rmtree(target_dir, ignore_errors=True)
                    tmp_dir.rename(target_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        self._prune_l2_disk_cache()
        return target_dir

    def _prune_l2_disk_cache(self) -> None:
        with self._meta_lock:
            active_paths = {entry.disk_path.resolve() for entry in self._l1.values()}

        version_dirs: list[tuple[float, Path]] = []
        if not self.cache_dir.is_dir():
            return

        for model_dir in self.cache_dir.iterdir():
            if not model_dir.is_dir():
                continue
            for ver_dir in model_dir.iterdir():
                if not ver_dir.is_dir() or ver_dir.name.startswith(".tmp-"):
                    continue
                marker = ver_dir / ".ready"
                try:
                    mtime = marker.stat().st_mtime if marker.is_file() else ver_dir.stat().st_mtime
                except OSError:
                    mtime = 0.0
                version_dirs.append((mtime, ver_dir))

        if len(version_dirs) <= self.max_disk_models:
            return

        version_dirs.sort(key=lambda item: item[0])
        to_remove = len(version_dirs) - self.max_disk_models
        removed = 0
        for _, candidate in version_dirs:
            if removed >= to_remove:
                break
            if candidate.resolve() in active_paths:
                continue
            shutil.rmtree(candidate, ignore_errors=True)
            removed += 1

    def _store_in_l1(self, entry: CachedModelEntry) -> list[str]:
        evicted_names: list[str] = []
        evicted_entries: list[CachedModelEntry] = []

        with self._meta_lock:
            if entry.model_name in self._l1:
                self._l1[entry.model_name] = entry
                self._l1.move_to_end(entry.model_name)
            else:
                while len(self._l1) >= self.max_models_in_memory:
                    evicted_name, evicted_entry = self._l1.popitem(last=False)
                    evicted_names.append(evicted_name)
                    evicted_entries.append(evicted_entry)
                self._l1[entry.model_name] = entry
                self._l1.move_to_end(entry.model_name)

            self._update_loaded_gauge()

        if evicted_entries:
            for evicted_name in evicted_names:
                if self.metrics is not None:
                    self.metrics.cache_evictions_total.labels(
                        runtime_group=self.runtime_group,
                        model_name=evicted_name,
                    ).inc()
                logger.info(
                    "Evicted LRU model '%s' from L1 cache (limit=%d).",
                    evicted_name,
                    self.max_models_in_memory,
                )
            evicted_entries.clear()
            gc.collect()
            _release_gpu_cache_if_loaded()

        return evicted_names

    def _load_into_l1(
        self,
        *,
        model_name: str,
        model_alias: str,
        loader_type: str,
        expected_version: str | None = None,
        expected_run_id: str | None = None,
    ) -> CachedModelEntry:
        started = self._clock_fn()
        if expected_version is not None:
            model_version = expected_version
            run_id = expected_run_id or "unknown"
        else:
            model_version, run_id = self._resolve_version_fn(
                self.mlflow_tracking_uri,
                model_name,
                model_alias,
            )

        disk_path = self._ensure_l2_artifact(model_name, model_version)
        adapter = self._load_adapter_fn(loader_type, disk_path)
        elapsed = max(0.0, self._clock_fn() - started)

        if self.metrics is not None:
            self.metrics.model_load_seconds.labels(
                runtime_group=self.runtime_group,
                model_name=model_name,
            ).observe(elapsed)

        entry = CachedModelEntry(
            model_name=model_name,
            model_alias=model_alias,
            model_version=model_version,
            run_id=run_id,
            runtime_group=self.runtime_group,
            loader_type=loader_type,
            adapter=adapter,
            disk_path=disk_path,
            loaded_at=datetime.now(UTC),
            last_checked_monotonic=self._clock_fn(),
        )
        self._store_in_l1(entry)
        return entry

    def get_or_load(
        self,
        *,
        model_name: str,
        model_alias: str,
        loader_type: str,
    ) -> CachedModelEntry:
        """Fetch model from L1 LRU cache or load via per-model singleflight lock."""
        now = self._clock_fn()
        cached: CachedModelEntry | None = None
        needs_alias_check = False

        with self._meta_lock:
            existing = self._l1.get(model_name)
            if existing is not None and existing.model_alias == model_alias:
                self._l1.move_to_end(model_name)
                cached = existing
                if (
                    self.alias_refresh_ttl_seconds > 0.0
                    and (now - existing.last_checked_monotonic) >= self.alias_refresh_ttl_seconds
                ):
                    needs_alias_check = True

        if cached is not None:
            if not needs_alias_check:
                if self.metrics is not None:
                    self.metrics.cache_hits_total.labels(
                        runtime_group=self.runtime_group,
                        model_name=model_name,
                    ).inc()
                return cached

            # Check alias freshness outside global lock; keep serving warm model if MLflow fails
            try:
                latest_version, latest_run_id = self._resolve_version_fn(
                    self.mlflow_tracking_uri,
                    model_name,
                    model_alias,
                )
            except Exception as exc:
                logger.warning(
                    "Alias refresh check failed for '%s@%s'; continuing with cached v%s: %s",
                    model_name,
                    model_alias,
                    cached.model_version,
                    exc,
                )
                cached.last_checked_monotonic = self._clock_fn()
                if self.metrics is not None:
                    self.metrics.cache_hits_total.labels(
                        runtime_group=self.runtime_group,
                        model_name=model_name,
                    ).inc()
                return cached

            if latest_version == cached.model_version:
                cached.last_checked_monotonic = self._clock_fn()
                if self.metrics is not None:
                    self.metrics.cache_hits_total.labels(
                        runtime_group=self.runtime_group,
                        model_name=model_name,
                    ).inc()
                return cached

            # Alias moved to a new version -> singleflight reload for this model only
            model_lock = self._get_model_lock(model_name)
            with model_lock:
                with self._meta_lock:
                    current = self._l1.get(model_name)
                    if current is not None and current.model_version == latest_version:
                        self._l1.move_to_end(model_name)
                        if self.metrics is not None:
                            self.metrics.cache_hits_total.labels(
                                runtime_group=self.runtime_group,
                                model_name=model_name,
                            ).inc()
                        return current
                if self.metrics is not None:
                    self.metrics.cache_misses_total.labels(
                        runtime_group=self.runtime_group,
                        model_name=model_name,
                    ).inc()
                return self._load_into_l1(
                    model_name=model_name,
                    model_alias=model_alias,
                    loader_type=loader_type,
                    expected_version=latest_version,
                    expected_run_id=latest_run_id,
                )

        # Cold miss -> acquire ONLY this model's singleflight lock
        model_lock = self._get_model_lock(model_name)
        with model_lock:
            with self._meta_lock:
                rechecked = self._l1.get(model_name)
                if rechecked is not None and rechecked.model_alias == model_alias:
                    self._l1.move_to_end(model_name)
                    if self.metrics is not None:
                        self.metrics.cache_hits_total.labels(
                            runtime_group=self.runtime_group,
                            model_name=model_name,
                        ).inc()
                    return rechecked

            if self.metrics is not None:
                self.metrics.cache_misses_total.labels(
                    runtime_group=self.runtime_group,
                    model_name=model_name,
                ).inc()
            return self._load_into_l1(
                model_name=model_name,
                model_alias=model_alias,
                loader_type=loader_type,
            )

    def reload_model(
        self,
        *,
        model_name: str,
        model_alias: str,
        loader_type: str,
    ) -> dict[str, Any]:
        """Force alias resolution and reload into L1 (preserving old entry on failure)."""
        model_lock = self._get_model_lock(model_name)
        with model_lock:
            with self._meta_lock:
                previous = self._l1.get(model_name)
                previous_version = previous.model_version if previous is not None else None

            loaded = self._load_into_l1(
                model_name=model_name,
                model_alias=model_alias,
                loader_type=loader_type,
            )
            return {
                "status": "reloaded",
                "model_name": model_name,
                "runtime_group": self.runtime_group,
                "model_alias": model_alias,
                "model_version": loaded.model_version,
                "previous_version": previous_version,
                "evicted_from_memory": previous_version is not None and previous_version != loaded.model_version,
            }

    def evict_model(self, model_name: str) -> bool:
        """Explicitly remove a model from L1 memory."""
        with self._meta_lock:
            removed = self._l1.pop(model_name, None)
            self._update_loaded_gauge()
        if removed is not None:
            del removed
            gc.collect()
            _release_gpu_cache_if_loaded()
            return True
        return False
