from __future__ import annotations

import importlib.util
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_PROMETHEUS = importlib.util.find_spec("prometheus_client") is not None


class _FakeAdapter:
    def __init__(self, version: str) -> None:
        self.version = version

    def predict_batch(
        self,
        records: Any,
        *,
        feature_columns: Any,
        class_labels: Any,
    ) -> list[dict[str, Any]]:
        return [
            {
                "prediction": 1,
                "predicted_label": class_labels[1],
                "probability": 0.9,
                "probabilities": {class_labels[0]: 0.1, class_labels[1]: 0.9},
            }
            for _ in records
        ]


@unittest.skipUnless(HAS_PROMETHEUS, "prometheus_client is required")
class TestPhase5TwoLevelLRUCache(unittest.TestCase):
    def test_l1_hits_misses_lru_eviction_and_l2_disk_reuse(self) -> None:
        from src.runtime.lru_cache import TwoLevelLRUModelCache
        from src.runtime.metrics import RuntimeMetrics

        downloads: list[tuple[str, str]] = []
        loads: list[tuple[str, str]] = []

        def fake_resolve(_uri: str, model_name: str, _alias: str) -> tuple[str, str]:
            return ("1", f"run-{model_name}-v1")

        def fake_download(_uri: str, model_name: str, version: str, dst: Path) -> Path:
            downloads.append((model_name, version))
            (dst / "MLmodel").write_text(f"model: {model_name}\n", encoding="utf-8")
            return dst

        def fake_load(loader_type: str, disk_dir: Path) -> _FakeAdapter:
            loads.append((loader_type, disk_dir.name))
            return _FakeAdapter(version=disk_dir.name)

        metrics = RuntimeMetrics()
        with tempfile.TemporaryDirectory() as tmp:
            cache = TwoLevelLRUModelCache(
                runtime_group="runtime-ml-sklearn",
                mlflow_tracking_uri="http://mlflow:5000",
                cache_dir=tmp,
                max_models_in_memory=1,
                max_disk_models=4,
                alias_refresh_ttl_seconds=0.0,
                metrics=metrics,
                resolve_version_fn=fake_resolve,
                download_artifact_fn=fake_download,
                load_adapter_fn=fake_load,
            )

            # Cold miss for model A
            a1 = cache.get_or_load(
                model_name="breast-cancer-classifier",
                model_alias="champion",
                loader_type="sklearn",
            )
            self.assertEqual(a1.model_version, "1")
            self.assertEqual(len(downloads), 1)

            # Warm L1 hit for model A
            a2 = cache.get_or_load(
                model_name="breast-cancer-classifier",
                model_alias="champion",
                loader_type="sklearn",
            )
            self.assertIs(a1, a2)
            self.assertEqual(len(downloads), 1)

            # Cold miss for model B -> evicts A from L1 (max_models_in_memory=1)
            b1 = cache.get_or_load(
                model_name="breast-cancer-logreg",
                model_alias="champion",
                loader_type="sklearn",
            )
            self.assertEqual(b1.model_version, "1")
            self.assertEqual(cache.loaded_models_snapshot(), {"breast-cancer-logreg": "1"})

            evictions = metrics.cache_evictions_total.labels(
                runtime_group="runtime-ml-sklearn",
                model_name="breast-cancer-classifier",
            )._value.get()
            self.assertEqual(evictions, 1.0)

            # Reloading A should hit L2 disk cache (NO second download from MLflow!)
            cache.get_or_load(
                model_name="breast-cancer-classifier",
                model_alias="champion",
                loader_type="sklearn",
            )
            self.assertEqual(len(downloads), 2)
            self.assertEqual(len(loads), 3)
            self.assertEqual(cache.loaded_models_snapshot(), {"breast-cancer-classifier": "1"})

    def test_singleflight_deduplicates_same_model_and_does_not_block_other_models(self) -> None:
        from src.runtime.lru_cache import TwoLevelLRUModelCache

        download_counts: dict[str, int] = {"model-a": 0, "model-b": 0}
        count_lock = threading.Lock()
        model_a_started = threading.Event()
        release_model_a = threading.Event()

        def fake_resolve(_uri: str, model_name: str, _alias: str) -> tuple[str, str]:
            return ("1", f"run-{model_name}")

        def fake_download(_uri: str, model_name: str, version: str, dst: Path) -> Path:
            with count_lock:
                download_counts[model_name] = download_counts.get(model_name, 0) + 1
            if model_name == "model-a":
                model_a_started.set()
                release_model_a.wait(timeout=5.0)
            (dst / "MLmodel").write_text("ok\n", encoding="utf-8")
            return dst

        def fake_load(_loader_type: str, disk_dir: Path) -> _FakeAdapter:
            return _FakeAdapter(version=disk_dir.name)

        with tempfile.TemporaryDirectory() as tmp:
            cache = TwoLevelLRUModelCache(
                runtime_group="runtime-ml-sklearn",
                mlflow_tracking_uri="http://mlflow:5000",
                cache_dir=tmp,
                max_models_in_memory=5,
                alias_refresh_ttl_seconds=0.0,
                resolve_version_fn=fake_resolve,
                download_artifact_fn=fake_download,
                load_adapter_fn=fake_load,
            )

            results_a: list[str] = []
            threads_a: list[threading.Thread] = []

            def _worker_a() -> None:
                entry = cache.get_or_load(
                    model_name="model-a",
                    model_alias="champion",
                    loader_type="sklearn",
                )
                results_a.append(entry.model_version)

            for _ in range(4):
                t = threading.Thread(target=_worker_a)
                t.start()
                threads_a.append(t)

            self.assertTrue(model_a_started.wait(timeout=3.0))

            # While model-a is blocked downloading, model-b MUST finish immediately!
            t0 = time.perf_counter()
            entry_b = cache.get_or_load(
                model_name="model-b",
                model_alias="champion",
                loader_type="sklearn",
            )
            elapsed_b = time.perf_counter() - t0
            self.assertEqual(entry_b.model_name, "model-b")
            self.assertLess(elapsed_b, 1.0)

            release_model_a.set()
            for t in threads_a:
                t.join(timeout=5.0)

            self.assertEqual(len(results_a), 4)
            # Singleflight guarantee: 4 concurrent cold requests triggered ONLY 1 download
            self.assertEqual(download_counts["model-a"], 1)
            self.assertEqual(download_counts["model-b"], 1)

    def test_alias_ttl_refresh_reloads_on_new_version_and_degrades_gracefully(self) -> None:
        from src.runtime.lru_cache import TwoLevelLRUModelCache

        state: dict[str, Any] = {"version": "1", "fail": False, "now": 100.0}

        def fake_clock() -> float:
            return float(state["now"])

        def fake_resolve(_uri: str, model_name: str, _alias: str) -> tuple[str, str]:
            if state["fail"]:
                raise ConnectionError("MLflow temporarily unreachable")
            return (str(state["version"]), f"run-{model_name}-v{state['version']}")

        def fake_download(_uri: str, model_name: str, version: str, dst: Path) -> Path:
            (dst / "MLmodel").write_text(f"v={version}\n", encoding="utf-8")
            return dst

        def fake_load(_loader_type: str, disk_dir: Path) -> _FakeAdapter:
            return _FakeAdapter(version=disk_dir.name)

        with tempfile.TemporaryDirectory() as tmp:
            cache = TwoLevelLRUModelCache(
                runtime_group="runtime-ml-sklearn",
                mlflow_tracking_uri="http://mlflow:5000",
                cache_dir=tmp,
                max_models_in_memory=3,
                max_disk_models=2,
                alias_refresh_ttl_seconds=10.0,
                resolve_version_fn=fake_resolve,
                download_artifact_fn=fake_download,
                load_adapter_fn=fake_load,
                clock_fn=fake_clock,
            )

            v1 = cache.get_or_load(model_name="m1", model_alias="champion", loader_type="sklearn")
            self.assertEqual(v1.model_version, "1")

            # Advance past TTL while MLflow is down -> graceful fallback keeps serving v1
            state["now"] = 120.0
            state["fail"] = True
            v1_fallback = cache.get_or_load(
                model_name="m1",
                model_alias="champion",
                loader_type="sklearn",
            )
            self.assertEqual(v1_fallback.model_version, "1")

            # MLflow recovers with champion=v2 -> TTL triggers reload to v2
            state["now"] = 140.0
            state["fail"] = False
            state["version"] = "2"
            v2 = cache.get_or_load(model_name="m1", model_alias="champion", loader_type="sklearn")
            self.assertEqual(v2.model_version, "2")

            # Explicit reload to v3
            state["version"] = "3"
            reload_info = cache.reload_model(
                model_name="m1",
                model_alias="champion",
                loader_type="sklearn",
            )
            self.assertEqual(reload_info["previous_version"], "2")
            self.assertEqual(reload_info["model_version"], "3")
            self.assertTrue(reload_info["evicted_from_memory"])


if __name__ == "__main__":
    unittest.main()
