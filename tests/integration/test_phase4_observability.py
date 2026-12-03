from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from monitoring.evidently.drift import (
    load_parquet_inference_logs_local,
    push_drift_metrics_to_pushgateway,
)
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
    return {col: round(offset + idx * 0.25, 4) for idx, col in enumerate(FEATURE_COLUMNS)}


class _StubAdapter:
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
                "probability": 0.93,
                "probabilities": {class_labels[0]: 0.07, class_labels[1]: 0.93},
            }
            for _ in records
        ]


def test_observability_pipeline_gateway_runtime_parquet_and_pushgateway(tmp_path: Path) -> None:
    async def _run() -> None:
        parquet_dir = tmp_path / "inference_logs"
        audit_app = create_audit_collector_app(
            settings=AuditCollectorSettings(
                local_output_dir=parquet_dir,
                flush_batch_size=100,
                flush_interval_seconds=60.0,
                log_level="WARNING",
            )
        )

        runtime_metrics = RuntimeMetrics()
        cache = TwoLevelLRUModelCache(
            runtime_group="runtime-ml-sklearn",
            mlflow_tracking_uri="http://mlflow:5000",
            cache_dir=tmp_path / "model_cache",
            max_models_in_memory=5,
            alias_refresh_ttl_seconds=0.0,
            metrics=runtime_metrics,
            resolve_version_fn=lambda _u, m, _a: ("4", f"run-{m}-v4"),
            download_artifact_fn=lambda _u, m, v, dst: (
                (dst / "MLmodel").write_text(f"{m}:{v}\n", encoding="utf-8") and dst
            )
            or dst,
            load_adapter_fn=lambda _t, _d: _StubAdapter(),
        )
        runtime_app = create_runtime_app(
            settings=RuntimeSettings(
                runtime_group="runtime-ml-sklearn",
                catalog_path=CATALOG_PATH,
                audit_collector_url="http://audit-collector:8090",
                audit_enabled=True,
                audit_batch_size=5,
                audit_flush_interval_seconds=0.1,
                model_cache_dir=tmp_path / "model_cache",
                log_level="WARNING",
            ),
            catalog=load_catalog(CATALOG_PATH),
            cache=cache,
            metrics=runtime_metrics,
            audit_transport=httpx.ASGITransport(app=audit_app),
        )
        gateway_app = create_gateway_app(
            settings=GatewaySettings(catalog_path=CATALOG_PATH, log_level="WARNING"),
            catalog=load_catalog(CATALOG_PATH),
            runtime_transports={
                "runtime-ml-sklearn": httpx.ASGITransport(app=runtime_app),
                "runtime-ml-gbdt": httpx.ASGITransport(app=runtime_app),
                "runtime-dl-onnx": httpx.ASGITransport(app=runtime_app),
            },
        )

        await runtime_app.state.audit_client.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_app),
                base_url="http://gateway:8000",
            ) as client:
                for idx in range(5):
                    resp = await client.post(
                        "/v1/models/breast-cancer-classifier/predict",
                        json={"features": _sample_features(10.0 + idx)},
                    )
                    assert resp.status_code == 200

                gw_metrics_text = (await client.get("/metrics")).text
                assert "http_requests_total" in gw_metrics_text
                assert 'model_name="breast-cancer-classifier"' in gw_metrics_text

            await runtime_app.state.audit_client.flush_now()

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=audit_app),
                base_url="http://audit-collector:8090",
            ) as audit_http:
                flush_res = await audit_http.post("/v1/flush")
                assert flush_res.status_code == 200
                assert flush_res.json()["flushed_records"] == 5

                audit_metrics = (await audit_http.get("/metrics")).text
                assert "mlops_audit_records_written_total" in audit_metrics

            loaded_df = load_parquet_inference_logs_local(
                parquet_dir,
                model_name="breast-cancer-classifier",
                feature_columns=FEATURE_COLUMNS,
            )
            assert len(loaded_df) == 5

            pushed: dict[str, Any] = {}

            def _fake_push(url: str, *, job: str, registry: Any, grouping_key: dict[str, str]) -> None:
                pushed["url"] = url
                pushed["job"] = job
                pushed["grouping_key"] = grouping_key

            push_drift_metrics_to_pushgateway(
                pushgateway_url="http://pushgateway:9091",
                model_name="breast-cancer-classifier",
                runtime_group="runtime-ml-sklearn",
                summary={
                    "dataset_drift_detected": True,
                    "alert_triggered": True,
                    "drifted_features_share": 0.5,
                    "drifted_features_count": 15,
                    "key_features_drifted_count": 6,
                    "timestamp_epoch": 1700000100,
                },
                push_fn=_fake_push,
            )
            assert pushed["grouping_key"] == {
                "model_name": "breast-cancer-classifier",
                "runtime_group": "runtime-ml-sklearn",
            }
        finally:
            await runtime_app.state.audit_client.stop()
            await gateway_app.state.router_client.close()

    asyncio.run(_run())


def test_audit_collector_unavailable_never_blocks_inference(tmp_path: Path) -> None:
    async def _run() -> None:
        def _down(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("audit collector down")

        runtime_metrics = RuntimeMetrics()
        cache = TwoLevelLRUModelCache(
            runtime_group="runtime-ml-sklearn",
            mlflow_tracking_uri="http://mlflow:5000",
            cache_dir=tmp_path / "model_cache",
            max_models_in_memory=5,
            alias_refresh_ttl_seconds=0.0,
            metrics=runtime_metrics,
            resolve_version_fn=lambda _u, m, _a: ("1", f"run-{m}-v1"),
            download_artifact_fn=lambda _u, m, v, dst: (
                (dst / "MLmodel").write_text(f"{m}:{v}\n", encoding="utf-8") and dst
            )
            or dst,
            load_adapter_fn=lambda _t, _d: _StubAdapter(),
        )
        runtime_app = create_runtime_app(
            settings=RuntimeSettings(
                runtime_group="runtime-ml-sklearn",
                catalog_path=CATALOG_PATH,
                audit_collector_url="http://audit-collector:8090",
                audit_enabled=True,
                audit_batch_size=1,
                audit_flush_interval_seconds=0.05,
                model_cache_dir=tmp_path / "model_cache",
                log_level="WARNING",
            ),
            catalog=load_catalog(CATALOG_PATH),
            cache=cache,
            metrics=runtime_metrics,
            audit_transport=httpx.MockTransport(_down),
        )

        await runtime_app.state.audit_client.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=runtime_app),
                base_url="http://runtime-sklearn:8001",
            ) as client:
                resp = await client.post(
                    "/internal/predict",
                    json={
                        "model_name": "breast-cancer-classifier",
                        "features": _sample_features(1.0),
                    },
                )
                assert resp.status_code == 200
            await runtime_app.state.audit_client.flush_now()
            assert runtime_app.state.audit_client.dropped_count >= 1
            assert json.loads(
                json.dumps(runtime_app.state.audit_client.stats())
            )["dropped"] >= 1
        finally:
            await runtime_app.state.audit_client.stop()

    asyncio.run(_run())
