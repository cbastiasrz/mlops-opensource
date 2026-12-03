from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST

from src.common.catalog import ModelCatalog, ModelCatalogEntry, load_catalog
from src.common.contracts import (
    AuditEvent,
    BatchPredictionItem,
    BatchPredictResponse,
    InternalBatchPredictRequest,
    InternalPredictRequest,
    PredictResponse,
    ReloadResponse,
)
from src.common.preprocessing import FeatureValidationError
from src.runtime.audit_client import AsyncAuditClient
from src.runtime.config import RuntimeSettings, load_runtime_settings
from src.runtime.lru_cache import TwoLevelLRUModelCache
from src.runtime.metrics import RuntimeMetrics

logger = logging.getLogger(__name__)


def create_runtime_app(
    *,
    settings: RuntimeSettings | None = None,
    catalog: ModelCatalog | None = None,
    cache: TwoLevelLRUModelCache | None = None,
    audit_client: AsyncAuditClient | None = None,
    metrics: RuntimeMetrics | None = None,
    audit_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = settings or load_runtime_settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    loaded_catalog = catalog or load_catalog(cfg.catalog_path)
    runtime_metrics = metrics or RuntimeMetrics()
    model_cache = cache or TwoLevelLRUModelCache(
        runtime_group=cfg.runtime_group,
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        cache_dir=cfg.model_cache_dir,
        max_models_in_memory=cfg.max_models_in_memory,
        max_disk_models=cfg.max_disk_models,
        alias_refresh_ttl_seconds=cfg.alias_refresh_ttl_seconds,
        metrics=runtime_metrics,
    )
    shipper = audit_client or AsyncAuditClient(
        collector_url=cfg.audit_collector_url,
        runtime_group=cfg.runtime_group,
        enabled=cfg.audit_enabled,
        queue_size=cfg.audit_queue_size,
        batch_size=cfg.audit_batch_size,
        flush_interval_seconds=cfg.audit_flush_interval_seconds,
        timeout_seconds=cfg.audit_timeout_seconds,
        metrics=runtime_metrics,
        transport=audit_transport,
    )

    owned_models: dict[str, ModelCatalogEntry] = {
        entry.model_name: entry
        for entry in loaded_catalog.list_models(
            runtime_group=cfg.runtime_group,
            enabled_only=True,
        )
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await shipper.start()
        try:
            yield
        finally:
            await shipper.stop()

    app = FastAPI(
        title=f"MLOps Golden Runtime ({cfg.runtime_group})",
        version="0.5.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.catalog = loaded_catalog
    app.state.owned_models = owned_models
    app.state.cache = model_cache
    app.state.audit_client = shipper
    app.state.metrics = runtime_metrics

    def _resolve_owned_model(model_name: str) -> ModelCatalogEntry:
        entry = owned_models.get(model_name)
        if entry is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Model '{model_name}' is not assigned to runtime_group "
                    f"'{cfg.runtime_group}'."
                ),
            )
        return entry

    def _run_inference_sync(
        entry: ModelCatalogEntry,
        records: list[dict[str, float]],
    ) -> tuple[list[dict[str, Any]], str, float]:
        cached = model_cache.get_or_load(
            model_name=entry.model_name,
            model_alias=entry.model_alias,
            loader_type=entry.loader_type,
        )
        t0 = time.perf_counter()
        outputs = cached.adapter.predict_batch(
            records,
            feature_columns=entry.feature_columns,
            class_labels=entry.class_labels,
        )
        infer_seconds = time.perf_counter() - t0
        runtime_metrics.prediction_duration_seconds.labels(
            runtime_group=cfg.runtime_group,
            model_name=entry.model_name,
        ).observe(infer_seconds)
        for item in outputs:
            runtime_metrics.predictions_total.labels(
                runtime_group=cfg.runtime_group,
                model_name=entry.model_name,
                predicted_label=str(item["predicted_label"]),
            ).inc()
        return outputs, cached.model_version, infer_seconds * 1000.0

    @app.get("/health/live")
    async def health_live() -> dict[str, Any]:
        return {
            "status": "alive",
            "runtime_group": cfg.runtime_group,
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "runtime_group": cfg.runtime_group,
            "configured_models": sorted(owned_models.keys()),
            "loaded_models": model_cache.loaded_models_snapshot(),
            "max_models_in_memory": cfg.max_models_in_memory,
            "audit": shipper.stats(),
        }

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(
            content=runtime_metrics.render_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/internal/predict", response_model=PredictResponse)
    async def internal_predict(payload: InternalPredictRequest) -> PredictResponse:
        entry = _resolve_owned_model(payload.model_name)
        req_start = time.perf_counter()
        try:
            outputs, model_version, _ = await anyio.to_thread.run_sync(
                _run_inference_sync,
                entry,
                [payload.features],
            )
        except FeatureValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Inference failed for model '%s'", entry.model_name)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model '{entry.model_name}' unavailable: {exc}",
            ) from exc

        total_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
        out = outputs[0]

        shipper.enqueue(
            AuditEvent(
                model_name=entry.model_name,
                model_version=model_version,
                runtime_group=cfg.runtime_group,
                prediction=int(out["prediction"]),
                predicted_label=str(out["predicted_label"]),
                probability=out["probability"],
                latency_ms=total_ms,
                features_json=json.dumps(payload.features, sort_keys=True),
            )
        )

        return PredictResponse(
            prediction=int(out["prediction"]),
            predicted_label=str(out["predicted_label"]),
            probability=out["probability"],
            probabilities=out["probabilities"],
            model_name=entry.model_name,
            model_version=model_version,
            model_alias=entry.model_alias,
            runtime_group=cfg.runtime_group,
            latency_ms=total_ms,
        )

    @app.post("/internal/predict/batch", response_model=BatchPredictResponse)
    async def internal_predict_batch(
        payload: InternalBatchPredictRequest,
    ) -> BatchPredictResponse:
        entry = _resolve_owned_model(payload.model_name)
        if len(payload.instances) > entry.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Batch size {len(payload.instances)} exceeds max_batch_size="
                    f"{entry.max_batch_size} for model '{entry.model_name}'."
                ),
            )

        req_start = time.perf_counter()
        try:
            outputs, model_version, _ = await anyio.to_thread.run_sync(
                _run_inference_sync,
                entry,
                payload.instances,
            )
        except FeatureValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Batch inference failed for model '%s'", entry.model_name)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model '{entry.model_name}' unavailable: {exc}",
            ) from exc

        total_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
        per_item_ms = round(total_ms / max(1, len(outputs)), 3)
        for features_row, out in zip(payload.instances, outputs, strict=True):
            shipper.enqueue(
                AuditEvent(
                    model_name=entry.model_name,
                    model_version=model_version,
                    runtime_group=cfg.runtime_group,
                    prediction=int(out["prediction"]),
                    predicted_label=str(out["predicted_label"]),
                    probability=out["probability"],
                    latency_ms=per_item_ms,
                    features_json=json.dumps(features_row, sort_keys=True),
                )
            )

        return BatchPredictResponse(
            predictions=[
                BatchPredictionItem(
                    prediction=int(item["prediction"]),
                    predicted_label=str(item["predicted_label"]),
                    probability=item["probability"],
                    probabilities=item["probabilities"],
                )
                for item in outputs
            ],
            count=len(outputs),
            model_name=entry.model_name,
            model_version=model_version,
            model_alias=entry.model_alias,
            runtime_group=cfg.runtime_group,
            latency_ms=total_ms,
        )

    @app.post("/internal/models/{model_name}/reload", response_model=ReloadResponse)
    async def internal_reload(model_name: str) -> ReloadResponse:
        entry = _resolve_owned_model(model_name)
        try:
            result = await anyio.to_thread.run_sync(
                lambda: model_cache.reload_model(
                    model_name=entry.model_name,
                    model_alias=entry.model_alias,
                    loader_type=entry.loader_type,
                )
            )
        except Exception as exc:
            logger.exception("Reload failed for model '%s'", entry.model_name)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to reload model '{entry.model_name}': {exc}",
            ) from exc
        return ReloadResponse.model_validate(result)

    return app


app = create_runtime_app()
