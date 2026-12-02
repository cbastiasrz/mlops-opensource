from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.config import ServingSettings, load_settings
from src.api.inference_logger import AsyncInferenceLogger, build_inference_log_record
from src.api.metrics import ServingMetrics
from src.api.model_loader import ModelManager, ModelNotLoadedError
from src.api.preprocessing import FeatureValidationError
from src.api.schemas import (
    BatchPredictItem,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    else:
        logging.getLogger("src.api").setLevel(level)


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-RFC8259 JSON values (NaN/Inf/exceptions) into safe primitives."""
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, str | int | bool) or value is None:
        return value
    return str(value)


def _build_health_response(
    manager: ModelManager,
    settings: ServingSettings,
    *,
    error_override: str | None = None,
) -> HealthResponse:
    loaded = manager.loaded_model
    error_message = error_override if error_override is not None else manager.last_error
    is_healthy = loaded is not None and error_override is None

    return HealthResponse(
        status="ok" if is_healthy else "degraded",
        model_loaded=loaded is not None,
        model_name=loaded.model_name if loaded is not None else settings.model_name,
        model_alias=loaded.model_alias if loaded is not None else settings.model_alias,
        model_version=loaded.model_version if loaded is not None else None,
        run_id=loaded.run_id if loaded is not None else None,
        data_dvc_md5=loaded.data_dvc_md5 if loaded is not None else None,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
        error=error_message,
    )


def create_app(
    settings: ServingSettings | None = None,
    model_manager: ModelManager | None = None,
    metrics: ServingMetrics | None = None,
    inference_logger: AsyncInferenceLogger | None = None,
) -> FastAPI:
    """Create and wire the FastAPI inference application."""
    active_settings = settings or load_settings()
    _configure_logging(active_settings.log_level)

    manager = model_manager or ModelManager(active_settings)
    serving_metrics = metrics or ServingMetrics()
    audit_logger = inference_logger or AsyncInferenceLogger(
        log_path=active_settings.inference_log_path,
        enabled=active_settings.inference_log_enabled,
        max_queue_size=active_settings.inference_log_queue_size,
        on_logged=serving_metrics.record_audit_logged,
        on_dropped=serving_metrics.record_audit_dropped,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        reload_task: asyncio.Task[None] | None = None

        async def _background_reload_loop() -> None:
            interval = active_settings.model_reload_interval_seconds
            while not manager.is_loaded:
                await asyncio.sleep(interval)
                if manager.is_loaded:
                    break
                try:
                    loaded_in_bg = await asyncio.to_thread(manager.load)
                except Exception as exc:
                    logger.warning(
                        "Background model reload failed for %s@%s: %s",
                        active_settings.model_name,
                        active_settings.model_alias,
                        exc,
                    )
                    continue
                serving_metrics.set_model_loaded(loaded_in_bg)
                logger.info(
                    "Background model reload succeeded: %s@%s (version=%s, run_id=%s)",
                    loaded_in_bg.model_name,
                    loaded_in_bg.model_alias,
                    loaded_in_bg.model_version,
                    loaded_in_bg.run_id,
                )
                break

        if manager.is_loaded:
            loaded = manager.loaded_model
            if loaded is not None:
                serving_metrics.set_model_loaded(loaded)
        else:
            loaded = await asyncio.to_thread(manager.load_with_retries)
            if loaded is not None:
                serving_metrics.set_model_loaded(loaded)
            else:
                serving_metrics.set_model_unloaded()
                if active_settings.model_reload_interval_seconds > 0:
                    reload_task = asyncio.create_task(
                        _background_reload_loop(),
                        name="model-background-reload",
                    )

        await audit_logger.start()
        try:
            yield
        finally:
            if reload_task is not None and not reload_task.done():
                reload_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reload_task
            await audit_logger.stop()

    app = FastAPI(
        title="MLOps Model Serving API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = active_settings
    app.state.model_manager = manager
    app.state.metrics = serving_metrics
    app.state.inference_logger = audit_logger

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> Response:
        if request.url.path in ("/predict", "/predict/batch"):
            serving_metrics.record_error("validation_error")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": _sanitize_json_value(exc.errors())},
        )

    @app.middleware("http")
    async def prometheus_http_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_seconds = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = getattr(route, "path", None) or request.url.path
            serving_metrics.observe_http_request(
                method=request.method,
                endpoint=endpoint,
                status_code=status_code,
                duration_seconds=duration_seconds,
            )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> JSONResponse:
        payload = _build_health_response(manager, active_settings)
        http_status = (
            status.HTTP_200_OK
            if payload.model_loaded
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return JSONResponse(status_code=http_status, content=payload.model_dump())

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.post("/predict", response_model=PredictResponse)
    async def predict(request_body: PredictRequest) -> PredictResponse:
        start = time.perf_counter()
        canonical_features = request_body.features.to_canonical_dict()
        try:
            results, loaded = await asyncio.to_thread(
                manager.predict_records,
                [canonical_features],
            )
        except ModelNotLoadedError as exc:
            serving_metrics.record_error("model_not_loaded")
            logger.warning("Prediction rejected because model is not loaded: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except FeatureValidationError as exc:
            serving_metrics.record_error("validation_error")
            logger.warning("Prediction feature validation failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            serving_metrics.record_error("inference_error")
            logger.exception("Unexpected error during single prediction: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Inference failed due to an internal error.",
            ) from exc

        duration_seconds = time.perf_counter() - start
        latency_ms = round(duration_seconds * 1000.0, 3)
        item = results[0]
        serving_metrics.record_prediction(
            model_name=loaded.model_name,
            model_version=loaded.model_version,
            predicted_class=item["predicted_label"],
            duration_seconds=duration_seconds,
        )
        audit_logger.enqueue(
            build_inference_log_record(
                endpoint="/predict",
                model_name=loaded.model_name,
                model_alias=loaded.model_alias,
                model_version=loaded.model_version,
                run_id=loaded.run_id,
                features=canonical_features,
                prediction=item["prediction"],
                predicted_label=item["predicted_label"],
                probability=item["probability"],
                probabilities=item["probabilities"],
                latency_ms=latency_ms,
            )
        )

        return PredictResponse(
            prediction=item["prediction"],
            predicted_label=item["predicted_label"],
            probability=item["probability"],
            probabilities=item["probabilities"],
            model_name=loaded.model_name,
            model_alias=loaded.model_alias,
            model_version=loaded.model_version,
            run_id=loaded.run_id,
            latency_ms=latency_ms,
        )

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    async def predict_batch(request_body: BatchPredictRequest) -> BatchPredictResponse:
        start = time.perf_counter()
        records = [instance.to_canonical_dict() for instance in request_body.instances]
        try:
            results, loaded = await asyncio.to_thread(
                manager.predict_records,
                records,
            )
        except ModelNotLoadedError as exc:
            serving_metrics.record_error("model_not_loaded")
            logger.warning(
                "Batch prediction rejected because model is not loaded: %s", exc
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except FeatureValidationError as exc:
            serving_metrics.record_error("validation_error")
            logger.warning("Batch prediction feature validation failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            serving_metrics.record_error("inference_error")
            logger.exception("Unexpected error during batch prediction: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Batch inference failed due to an internal error.",
            ) from exc

        duration_seconds = time.perf_counter() - start
        latency_ms = round(duration_seconds * 1000.0, 3)
        serving_metrics.observe_prediction_duration(
            model_name=loaded.model_name,
            model_version=loaded.model_version,
            duration_seconds=duration_seconds,
        )
        items: list[BatchPredictItem] = []
        for record_features, result in zip(records, results, strict=True):
            serving_metrics.record_prediction(
                model_name=loaded.model_name,
                model_version=loaded.model_version,
                predicted_class=result["predicted_label"],
                duration_seconds=None,
            )
            items.append(BatchPredictItem(**result))
            audit_logger.enqueue(
                build_inference_log_record(
                    endpoint="/predict/batch",
                    model_name=loaded.model_name,
                    model_alias=loaded.model_alias,
                    model_version=loaded.model_version,
                    run_id=loaded.run_id,
                    features=record_features,
                    prediction=result["prediction"],
                    predicted_label=result["predicted_label"],
                    probability=result["probability"],
                    probabilities=result["probabilities"],
                    latency_ms=latency_ms,
                )
            )

        return BatchPredictResponse(
            predictions=items,
            count=len(items),
            model_name=loaded.model_name,
            model_alias=loaded.model_alias,
            model_version=loaded.model_version,
            run_id=loaded.run_id,
            latency_ms=latency_ms,
        )

    @app.post("/model/reload", response_model=HealthResponse)
    async def reload_model() -> JSONResponse:
        try:
            loaded = await asyncio.to_thread(manager.load)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.error(
                "Manual model reload failed for %s@%s: %s",
                active_settings.model_name,
                active_settings.model_alias,
                error_msg,
            )
            serving_metrics.record_error("model_reload_error")
            if manager.loaded_model is None:
                serving_metrics.set_model_unloaded()
            payload = _build_health_response(
                manager,
                active_settings,
                error_override=error_msg,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        serving_metrics.set_model_loaded(loaded)
        payload = _build_health_response(manager, active_settings)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=payload.model_dump(),
        )

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        await asyncio.to_thread(
            serving_metrics.refresh_drift_metrics_from_file,
            active_settings.drift_status_path,
        )
        payload, content_type = serving_metrics.render()
        return Response(content=payload, media_type=content_type)

    return app


app = create_app()
