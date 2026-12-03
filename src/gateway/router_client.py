from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from src.common.catalog import ModelCatalogEntry
from src.common.contracts import (
    BatchPredictResponse,
    InternalBatchPredictRequest,
    InternalPredictRequest,
    PredictResponse,
    ReloadResponse,
)


class RuntimeTimeoutError(TimeoutError):
    """Raised when a downstream Golden Runtime exceeds its latency budget."""


class RuntimeUnavailableError(RuntimeError):
    """Raised when a downstream Golden Runtime is unreachable or returns 5xx."""

    def __init__(self, message: str, *, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


class RuntimeRouterClient:
    """Async HTTP client routing validated requests to Golden Runtimes."""

    def __init__(
        self,
        *,
        runtime_transports: Mapping[str, httpx.AsyncBaseTransport] | None = None,
        default_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._runtime_transports = dict(runtime_transports or {})
        self._default_transport = default_transport
        self._clients: dict[str, httpx.AsyncClient] = {}

    def _get_client(self, runtime_group: str, base_url: str) -> httpx.AsyncClient:
        key = f"{runtime_group}::{base_url}"
        client = self._clients.get(key)
        if client is None:
            transport = self._runtime_transports.get(runtime_group, self._default_transport)
            client = httpx.AsyncClient(
                base_url=base_url.rstrip("/"),
                transport=transport,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=40),
            )
            self._clients[key] = client
        return client

    async def close(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()

    async def predict(
        self,
        entry: ModelCatalogEntry,
        canonical_features: dict[str, float],
        *,
        timeout_seconds: float | None = None,
    ) -> PredictResponse:
        client = self._get_client(entry.runtime_group, entry.runtime_url)
        timeout = timeout_seconds if timeout_seconds is not None else entry.timeout_seconds
        payload = InternalPredictRequest(
            model_name=entry.model_name,
            features=canonical_features,
        ).model_dump(mode="json")

        try:
            resp = await client.post("/internal/predict", json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise RuntimeTimeoutError(
                f"Runtime '{entry.runtime_group}' timed out after {timeout:.2f}s "
                f"for model '{entry.model_name}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeUnavailableError(
                f"Runtime '{entry.runtime_group}' unreachable for model "
                f"'{entry.model_name}': {exc}"
            ) from exc

        if resp.status_code == 200:
            return PredictResponse.model_validate(resp.json())

        detail = _extract_error_detail(resp)
        raise RuntimeUnavailableError(
            f"Runtime '{entry.runtime_group}' returned HTTP {resp.status_code}: {detail}",
            status_code=503 if resp.status_code >= 500 else resp.status_code,
        )

    async def predict_batch(
        self,
        entry: ModelCatalogEntry,
        canonical_instances: list[dict[str, float]],
        *,
        timeout_seconds: float | None = None,
    ) -> BatchPredictResponse:
        client = self._get_client(entry.runtime_group, entry.runtime_url)
        timeout = timeout_seconds if timeout_seconds is not None else entry.timeout_seconds
        payload = InternalBatchPredictRequest(
            model_name=entry.model_name,
            instances=canonical_instances,
        ).model_dump(mode="json")

        try:
            resp = await client.post("/internal/predict/batch", json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise RuntimeTimeoutError(
                f"Runtime '{entry.runtime_group}' timed out after {timeout:.2f}s "
                f"for batch model '{entry.model_name}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeUnavailableError(
                f"Runtime '{entry.runtime_group}' unreachable for batch model "
                f"'{entry.model_name}': {exc}"
            ) from exc

        if resp.status_code == 200:
            return BatchPredictResponse.model_validate(resp.json())

        detail = _extract_error_detail(resp)
        raise RuntimeUnavailableError(
            f"Runtime '{entry.runtime_group}' returned HTTP {resp.status_code}: {detail}",
            status_code=503 if resp.status_code >= 500 else resp.status_code,
        )

    async def reload_model(
        self,
        entry: ModelCatalogEntry,
        *,
        timeout_seconds: float = 20.0,
    ) -> ReloadResponse:
        client = self._get_client(entry.runtime_group, entry.runtime_url)
        try:
            resp = await client.post(
                f"/internal/models/{entry.model_name}/reload",
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise RuntimeTimeoutError(
                f"Reload timed out on runtime '{entry.runtime_group}' for '{entry.model_name}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeUnavailableError(
                f"Runtime '{entry.runtime_group}' unreachable during reload: {exc}"
            ) from exc

        if resp.status_code == 200:
            return ReloadResponse.model_validate(resp.json())

        detail = _extract_error_detail(resp)
        raise RuntimeUnavailableError(
            f"Reload failed on '{entry.runtime_group}' (HTTP {resp.status_code}): {detail}",
            status_code=503 if resp.status_code >= 500 else resp.status_code,
        )

    async def check_runtime_health(
        self,
        runtime_group: str,
        runtime_url: str,
        *,
        timeout_seconds: float = 3.0,
    ) -> tuple[bool, dict[str, Any]]:
        client = self._get_client(runtime_group, runtime_url)
        try:
            resp = await client.get("/health", timeout=timeout_seconds)
            if resp.status_code == 200:
                return True, resp.json()
            return False, {"status": "unhealthy", "http_status": resp.status_code}
        except Exception as exc:
            return False, {"status": "unreachable", "error": str(exc)}


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        return resp.text[:300]
    return resp.text[:300]
