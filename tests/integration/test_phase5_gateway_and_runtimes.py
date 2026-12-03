from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx

from monitoring.evidently.drift import load_parquet_inference_logs_local
from src.audit_collector.config import AuditCollectorSettings
from src.audit_collector.main import create_audit_collector_app
from src.common.catalog import load_catalog
from src.common.preprocessing import FEATURE_COLUMNS
from src.gateway.config import GatewaySettings
from src.gateway.main import create_gateway_app
from src.runtime.app import create_runtime_app
from src.runtime.config import RuntimeSettings
from src.runtime.lru_cache import TwoLevelLRUModelCache
from src.runtime.metrics import RuntimeMetrics

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "models" / "catalog.yaml"


def _sample_features(offset: float = 1.0) -> dict[str, float]:
    return {col: round(offset + idx * 0.15, 4) for idx, col in enumerate(FEATURE_COLUMNS)}


def _sample_snake_features(offset: float = 1.0) -> dict[str, float]:
    return {col.replace(" ", "_"): val for col, val in _sample_features(offset).items()}


class _DeterministicAdapter:
    def __init__(self, label_idx: int = 1, prob_pos: float = 0.91) -> None:
        self._label_idx = label_idx
        self._prob_pos = prob_pos

    def predict_batch(
        self,
        records: Any,
        *,
        feature_columns: Any,
        class_labels: Any,
    ) -> list[dict[str, Any]]:
        probs = [round(1.0 - self._prob_pos, 4), round(self._prob_pos, 4)]
        return [
            {
                "prediction": self._label_idx,
                "predicted_label": class_labels[self._label_idx],
                "probability": probs[self._label_idx],
                "probabilities": {class_labels[0]: probs[0], class_labels[1]: probs[1]},
            }
            for _ in records
        ]


def _build_runtime(
    *,
    runtime_group: str,
    tmp_path: Path,
    audit_app: Any,
    max_models_in_memory: int = 5,
    version_map: dict[str, str] | None = None,
) -> Any:
    versions = version_map if version_map is not None else {}
    metrics = RuntimeMetrics()

    def resolve_fn(_uri: str, model_name: str, _alias: str) -> tuple[str, str]:
        ver = versions.get(model_name, "1")
        return (ver, f"run-{model_name}-v{ver}")

    def download_fn(_uri: str, model_name: str, version: str, dst: Path) -> Path:
        (dst / "MLmodel").write_text(f"model={model_name}\nversion={version}\n", encoding="utf-8")
        return dst

    def load_fn(_loader_type: str, _disk_dir: Path) -> _DeterministicAdapter:
        return _DeterministicAdapter(label_idx=1, prob_pos=0.92)

    cache = TwoLevelLRUModelCache(
        runtime_group=runtime_group,
        mlflow_tracking_uri="http://mlflow:5000",
        cache_dir=tmp_path / f"cache_{runtime_group}",
        max_models_in_memory=max_models_in_memory,
        alias_refresh_ttl_seconds=0.0,
        metrics=metrics,
        resolve_version_fn=resolve_fn,
        download_artifact_fn=download_fn,
        load_adapter_fn=load_fn,
    )
    settings = RuntimeSettings(
        runtime_group=runtime_group,
        catalog_path=CATALOG_PATH,
        audit_collector_url="http://audit-collector:8090",
        audit_enabled=True,
        audit_batch_size=2,
        audit_flush_interval_seconds=0.1,
        max_models_in_memory=max_models_in_memory,
        model_cache_dir=tmp_path / f"cache_{runtime_group}",
        log_level="WARNING",
    )
    return create_runtime_app(
        settings=settings,
        catalog=load_catalog(CATALOG_PATH),
        cache=cache,
        metrics=metrics,
        audit_transport=httpx.ASGITransport(app=audit_app),
    )


def test_multimodel_gateway_fanout_lru_eviction_and_parquet_audit(tmp_path: Path) -> None:
    async def _run() -> None:
        audit_dir = tmp_path / "parquet_audit"
        audit_app = create_audit_collector_app(
            settings=AuditCollectorSettings(
                local_output_dir=audit_dir,
                flush_batch_size=100,
                flush_interval_seconds=60.0,
                log_level="WARNING",
            )
        )
        version_map = {
            "breast-cancer-classifier": "1",
            "breast-cancer-logreg": "1",
            "breast-cancer-xgb": "2",
            "breast-cancer-mlp-onnx": "1",
        }
        # Set max_models_in_memory=1 on runtime-ml-sklearn to exercise live LRU eviction
        rt_sklearn = _build_runtime(
            runtime_group="runtime-ml-sklearn",
            tmp_path=tmp_path,
            audit_app=audit_app,
            max_models_in_memory=1,
            version_map=version_map,
        )
        rt_gbdt = _build_runtime(
            runtime_group="runtime-ml-gbdt",
            tmp_path=tmp_path,
            audit_app=audit_app,
            version_map=version_map,
        )
        rt_onnx = _build_runtime(
            runtime_group="runtime-dl-onnx",
            tmp_path=tmp_path,
            audit_app=audit_app,
            version_map=version_map,
        )

        gateway_app = create_gateway_app(
            settings=GatewaySettings(catalog_path=CATALOG_PATH, log_level="WARNING"),
            catalog=load_catalog(CATALOG_PATH),
            runtime_transports={
                "runtime-ml-sklearn": httpx.ASGITransport(app=rt_sklearn),
                "runtime-ml-gbdt": httpx.ASGITransport(app=rt_gbdt),
                "runtime-dl-onnx": httpx.ASGITransport(app=rt_onnx),
            },
        )

        await rt_sklearn.state.audit_client.start()
        await rt_gbdt.state.audit_client.start()
        await rt_onnx.state.audit_client.start()

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_app),
                base_url="http://gateway:8000",
            ) as client:
                # 1. Health & catalog listing
                live = await client.get("/health/live")
                assert live.status_code == 200

                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "healthy"

                models_resp = await client.get("/v1/models")
                assert models_resp.status_code == 200
                assert len(models_resp.json()) == 4

                # 2. Single predictions across all 4 pilot models (triggers LRU eviction on sklearn)
                for model_name in (
                    "breast-cancer-classifier",
                    "breast-cancer-logreg",
                    "breast-cancer-xgb",
                    "breast-cancer-mlp-onnx",
                ):
                    resp = await client.post(
                        f"/v1/models/{model_name}/predict",
                        json={"features": _sample_snake_features(2.0)},
                    )
                    assert resp.status_code == 200, f"Failed for {model_name}: {resp.text}"
                    body = resp.json()
                    assert body["model_name"] == model_name
                    assert body["predicted_label"] == "benign"

                # 3. Batch prediction
                batch_resp = await client.post(
                    "/v1/models/breast-cancer-xgb/predict/batch",
                    json={"instances": [_sample_features(1.0), _sample_snake_features(3.0)]},
                )
                assert batch_resp.status_code == 200
                assert batch_resp.json()["count"] == 2

                # 4. Parallel multi-model fan-out (all 4 models -> HTTP 200)
                multi_resp = await client.post(
                    "/v1/predict/multi",
                    json={
                        "models": [
                            "breast-cancer-classifier",
                            "breast-cancer-logreg",
                            "breast-cancer-xgb",
                            "breast-cancer-mlp-onnx",
                        ],
                        "features": _sample_features(4.0),
                    },
                )
                assert multi_resp.status_code == 200
                multi_body = multi_resp.json()
                assert multi_body["status"] == "ok"
                assert multi_body["succeeded"] == 4
                assert multi_body["failed"] == 0

                # 5. Partial failure in /v1/predict/multi (1 unknown model + 1 valid -> HTTP 207)
                partial_resp = await client.post(
                    "/v1/predict/multi",
                    json={
                        "requests": [
                            {"model_name": "breast-cancer-xgb", "features": _sample_features(1.5)},
                            {"model_name": "unknown-model", "features": _sample_features(1.5)},
                        ]
                    },
                )
                assert partial_resp.status_code == 207
                partial_body = partial_resp.json()
                assert partial_body["status"] == "partial"
                assert partial_body["succeeded"] == 1
                assert partial_body["failed"] == 1
                assert partial_body["results"]["unknown-model"]["status_code"] == 404

                # 6. Validation errors (422) and unknown model (404)
                bad_features = _sample_features()
                bad_features.pop("mean radius")
                r_422 = await client.post(
                    "/v1/models/breast-cancer-classifier/predict",
                    json={"features": bad_features},
                )
                assert r_422.status_code == 422

                r_404 = await client.post(
                    "/v1/models/does-not-exist/predict",
                    json={"features": _sample_features()},
                )
                assert r_404.status_code == 404

                # 7. Reload propagation
                version_map["breast-cancer-xgb"] = "3"
                reload_resp = await client.post("/v1/models/breast-cancer-xgb/reload")
                assert reload_resp.status_code == 200
                assert reload_resp.json()["model_version"] == "3"

                # 8. Check LRU eviction metric on runtime-sklearn
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=rt_sklearn),
                    base_url="http://runtime-sklearn:8001",
                ) as rt_client:
                    rt_metrics = (await rt_client.get("/metrics")).text
                    assert "mlops_worker_cache_evictions_total" in rt_metrics
                    assert (
                        rt_sklearn.state.metrics.cache_evictions_total.labels(
                            runtime_group="runtime-ml-sklearn",
                            model_name="breast-cancer-classifier",
                        )._value.get()
                        >= 1.0
                    )

            # 9. Flush async audit shippers and audit-collector -> verify Parquet files
            await rt_sklearn.state.audit_client.flush_now()
            await rt_gbdt.state.audit_client.flush_now()
            await rt_onnx.state.audit_client.flush_now()

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=audit_app),
                base_url="http://audit-collector:8090",
            ) as audit_http:
                flush_resp = await audit_http.post("/v1/flush")
                assert flush_resp.status_code == 200
                assert flush_resp.json()["flushed_records"] > 0

            parquet_files = sorted(audit_dir.rglob("*.parquet"))
            assert len(parquet_files) >= 4
            xgb_df = load_parquet_inference_logs_local(
                audit_dir,
                model_name="breast-cancer-xgb",
                feature_columns=FEATURE_COLUMNS,
            )
            assert len(xgb_df) >= 3
        finally:
            await rt_sklearn.state.audit_client.stop()
            await rt_gbdt.state.audit_client.stop()
            await rt_onnx.state.audit_client.stop()
            await gateway_app.state.router_client.close()

    asyncio.run(_run())


def test_gateway_handles_runtime_timeout_and_unavailable() -> None:
    async def _run() -> None:
        def _timeout_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated timeout")

        def _connect_error_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("simulated outage")

        gateway_app = create_gateway_app(
            settings=GatewaySettings(catalog_path=CATALOG_PATH, log_level="WARNING"),
            catalog=load_catalog(CATALOG_PATH),
            runtime_transports={
                "runtime-ml-sklearn": httpx.MockTransport(_timeout_handler),
                "runtime-ml-gbdt": httpx.MockTransport(_connect_error_handler),
                "runtime-dl-onnx": httpx.MockTransport(_connect_error_handler),
            },
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_app),
                base_url="http://gateway:8000",
            ) as client:
                r_timeout = await client.post(
                    "/v1/models/breast-cancer-classifier/predict",
                    json={"features": _sample_features()},
                )
                assert r_timeout.status_code == 504

                r_down = await client.post(
                    "/v1/models/breast-cancer-xgb/predict",
                    json={"features": _sample_features()},
                )
                assert r_down.status_code == 503

                r_health = await client.get("/health")
                assert r_health.status_code == 503
                assert r_health.json()["status"] == "degraded"
        finally:
            await gateway_app.state.router_client.close()

    asyncio.run(_run())
