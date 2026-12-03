from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from src.common.catalog import ModelCatalog, ModelCatalogEntry, load_catalog
from src.common.contracts import (
    BatchPredictRequest,
    BatchPredictResponse,
    ModelCatalogSummary,
    MultiPredictModelOutcome,
    MultiPredictRequest,
    MultiPredictResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from src.common.preprocessing import FeatureValidationError, normalize_feature_mapping
from src.gateway.config import GatewaySettings, load_gateway_settings
from src.gateway.metrics import GatewayMetrics
from src.gateway.router_client import (
    RuntimeRouterClient,
    RuntimeTimeoutError,
    RuntimeUnavailableError,
)

logger = logging.getLogger(__name__)


def _route_template_and_model(request: Request) -> tuple[str, str]:
    route = request.scope.get("route")
    endpoint = getattr(route, "path", request.url.path)
    model_name = str(request.path_params.get("model_name", "none"))
    return endpoint, model_name


def create_gateway_app(
    *,
    settings: GatewaySettings | None = None,
    catalog: ModelCatalog | None = None,
    router_client: RuntimeRouterClient | None = None,
    metrics: GatewayMetrics | None = None,
    runtime_transports: Mapping[str, httpx.AsyncBaseTransport] | None = None,
) -> FastAPI:
    cfg = settings or load_gateway_settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    loaded_catalog = catalog or load_catalog(cfg.catalog_path)
    gw_metrics = metrics or GatewayMetrics()
    client = router_client or RuntimeRouterClient(runtime_transports=runtime_transports)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await client.close()

    app = FastAPI(
        title="MLOps Multi-Model HTTP Gateway",
        version="0.5.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.catalog = loaded_catalog
    app.state.router_client = client
    app.state.metrics = gw_metrics

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next: Any) -> Response:
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            elapsed = time.perf_counter() - start
            endpoint, model_name = _route_template_and_model(request)
            if endpoint != "/metrics":
                gw_metrics.http_requests_total.labels(
                    method=request.method,
                    endpoint=endpoint,
                    model_name=model_name,
                    status_code=str(status_code),
                ).inc()
                gw_metrics.http_request_duration_seconds.labels(
                    method=request.method,
                    endpoint=endpoint,
                    model_name=model_name,
                ).observe(elapsed)

    def _require_model(model_name: str) -> ModelCatalogEntry:
        entry = loaded_catalog.get_model(model_name, enabled_only=True)
        if entry is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{model_name}' not found in catalog.",
            )
        return entry

    def _validate_single_record(
        entry: ModelCatalogEntry,
        raw_features: Mapping[str, Any],
    ) -> dict[str, float]:
        try:
            return normalize_feature_mapping(
                raw_features,
                feature_columns=entry.feature_columns,
            )
        except FeatureValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Validation failed for model '{entry.model_name}': {exc}",
            ) from exc

    @app.get("/health/live")
    async def health_live() -> dict[str, Any]:
        return {
            "status": "alive",
            "models_configured": len(loaded_catalog.list_models(enabled_only=True)),
        }

    @app.get("/health")
    async def health() -> JSONResponse:
        runtimes = loaded_catalog.runtime_urls(enabled_only=True)
        checks = await asyncio.gather(
            *(
                client.check_runtime_health(
                    group,
                    url,
                    timeout_seconds=cfg.health_timeout_seconds,
                )
                for group, url in runtimes.items()
            )
        )

        runtime_statuses: dict[str, Any] = {}
        all_healthy = bool(runtimes)
        for (group, _url), (is_ok, info) in zip(runtimes.items(), checks, strict=True):
            gw_metrics.runtime_healthy.labels(runtime_group=group).set(1.0 if is_ok else 0.0)
            runtime_statuses[group] = {"healthy": is_ok, "details": info}
            if not is_ok:
                all_healthy = False

        body = {
            "status": "healthy" if all_healthy else "degraded",
            "models_configured": len(loaded_catalog.list_models(enabled_only=True)),
            "runtimes": runtime_statuses,
        }
        return JSONResponse(
            content=body,
            status_code=(
                status.HTTP_200_OK if all_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
            ),
        )

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(
            content=gw_metrics.render_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.get("/v1/models", response_model=list[ModelCatalogSummary])
    async def list_models() -> list[ModelCatalogSummary]:
        return [
            ModelCatalogSummary(
                model_name=entry.model_name,
                model_alias=entry.model_alias,
                runtime_group=entry.runtime_group,
                loader_type=entry.loader_type,
                schema_type=entry.schema_type,
                timeout_seconds=entry.timeout_seconds,
                max_batch_size=entry.max_batch_size,
                feature_count=len(entry.feature_columns),
                enabled=entry.enabled,
                owner=entry.owner,
                description=entry.description,
            )
            for entry in loaded_catalog.list_models(enabled_only=True)
        ]

    @app.post("/v1/models/{model_name}/predict", response_model=PredictResponse)
    async def predict(model_name: str, payload: PredictRequest) -> PredictResponse:
        entry = _require_model(model_name)
        canonical = _validate_single_record(entry, payload.features)
        try:
            return await client.predict(entry, canonical)
        except RuntimeTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except RuntimeUnavailableError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=str(exc),
            ) from exc

    @app.post("/v1/models/{model_name}/predict/batch", response_model=BatchPredictResponse)
    async def predict_batch(
        model_name: str,
        payload: BatchPredictRequest,
    ) -> BatchPredictResponse:
        entry = _require_model(model_name)
        if len(payload.instances) > entry.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Batch size {len(payload.instances)} exceeds max_batch_size="
                    f"{entry.max_batch_size} for model '{entry.model_name}'."
                ),
            )

        canonical_instances = [
            _validate_single_record(entry, instance) for instance in payload.instances
        ]
        try:
            return await client.predict_batch(entry, canonical_instances)
        except RuntimeTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except RuntimeUnavailableError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=str(exc),
            ) from exc

    @app.post("/v1/predict/multi", response_model=MultiPredictResponse)
    async def predict_multi(payload: MultiPredictRequest) -> JSONResponse:
        started = time.perf_counter()
        budget_seconds = min(payload.timeout_seconds, cfg.max_multi_timeout_seconds)
        deadline = started + budget_seconds

        items = payload.resolved_items()

        async def _call_one(
            model_name: str,
            raw_features: dict[str, Any],
        ) -> MultiPredictModelOutcome:
            item_start = time.perf_counter()
            entry = loaded_catalog.get_model(model_name, enabled_only=True)
            if entry is None:
                return MultiPredictModelOutcome(
                    model_name=model_name,
                    status="error",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error=f"Model '{model_name}' not found in catalog.",
                    latency_ms=round((time.perf_counter() - item_start) * 1000.0, 3),
                )

            try:
                canonical = normalize_feature_mapping(
                    raw_features,
                    feature_columns=entry.feature_columns,
                )
            except FeatureValidationError as exc:
                return MultiPredictModelOutcome(
                    model_name=model_name,
                    status="error",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    error=str(exc),
                    latency_ms=round((time.perf_counter() - item_start) * 1000.0, 3),
                )

            remaining = max(0.05, deadline - time.perf_counter())
            per_model_timeout = min(entry.timeout_seconds, remaining)
            try:
                prediction = await client.predict(
                    entry,
                    canonical,
                    timeout_seconds=per_model_timeout,
                )
                return MultiPredictModelOutcome(
                    model_name=model_name,
                    status="ok",
                    status_code=status.HTTP_200_OK,
                    result=prediction,
                    latency_ms=round((time.perf_counter() - item_start) * 1000.0, 3),
                )
            except RuntimeTimeoutError as exc:
                return MultiPredictModelOutcome(
                    model_name=model_name,
                    status="error",
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    error=str(exc),
                    latency_ms=round((time.perf_counter() - item_start) * 1000.0, 3),
                )
            except RuntimeUnavailableError as exc:
                return MultiPredictModelOutcome(
                    model_name=model_name,
                    status="error",
                    status_code=exc.status_code,
                    error=str(exc),
                    latency_ms=round((time.perf_counter() - item_start) * 1000.0, 3),
                )

        outcomes = await asyncio.gather(
            *(_call_one(model_name, features) for model_name, features in items)
        )

        total_seconds = time.perf_counter() - started
        gw_metrics.multi_predict_duration_seconds.observe(total_seconds)

        results_map = {outcome.model_name: outcome for outcome in outcomes}
        succeeded = sum(1 for outcome in outcomes if outcome.status == "ok")
        failed = len(outcomes) - succeeded

        if failed == 0:
            agg_status = "ok"
            http_status = status.HTTP_200_OK
        elif succeeded > 0:
            agg_status = "partial"
            http_status = status.HTTP_207_MULTI_STATUS
        else:
            agg_status = "error"
            codes = {outcome.status_code for outcome in outcomes}
            if codes == {status.HTTP_504_GATEWAY_TIMEOUT}:
                http_status = status.HTTP_504_GATEWAY_TIMEOUT
            elif codes == {status.HTTP_404_NOT_FOUND}:
                http_status = status.HTTP_404_NOT_FOUND
            elif codes == {status.HTTP_422_UNPROCESSABLE_ENTITY}:
                http_status = status.HTTP_422_UNPROCESSABLE_ENTITY
            else:
                http_status = status.HTTP_503_SERVICE_UNAVAILABLE

        response_model = MultiPredictResponse(
            status=agg_status,
            results=results_map,
            succeeded=succeeded,
            failed=failed,
            total_latency_ms=round(total_seconds * 1000.0, 3),
        )
        return JSONResponse(
            content=response_model.model_dump(mode="json"),
            status_code=http_status,
        )

    @app.post("/v1/models/{model_name}/reload", response_model=ReloadResponse)
    async def reload_model(model_name: str) -> ReloadResponse:
        entry = _require_model(model_name)
        try:
            return await client.reload_model(entry)
        except RuntimeTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except RuntimeUnavailableError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=str(exc),
            ) from exc

    return app


app = create_gateway_app()
