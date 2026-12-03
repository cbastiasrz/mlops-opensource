from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.common.catalog import MODEL_NAME_PATTERN

_AUDIT_MODEL_NAME_RE = re.compile(MODEL_NAME_PATTERN)

DEFAULT_MULTI_PREDICT_TIMEOUT_SECONDS = 25.0
MAX_MULTI_PREDICT_TIMEOUT_SECONDS = 30.0
MAX_MULTI_PREDICT_MODELS = 20


class PredictRequest(BaseModel):
    """Single-instance prediction request payload accepted by the Gateway."""

    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any]


class BatchPredictRequest(BaseModel):
    """Batch prediction request payload accepted by the Gateway."""

    model_config = ConfigDict(extra="forbid")

    instances: list[dict[str, Any]] = Field(..., min_length=1)


class MultiModelItemRequest(BaseModel):
    """Per-model request entry for heterogeneous multi-model fan-out."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_name: str = Field(..., min_length=1)
    features: dict[str, Any]


class MultiPredictRequest(BaseModel):
    """Fan-out multi-model prediction request.

    Supports either:
    - Shared features mode: ``{"models": ["m1", "m2"], "features": {...}}``
    - Per-model mode: ``{"requests": [{"model_name": "m1", "features": {...}}, ...]}``
    """

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    models: list[str] | None = Field(default=None, min_length=1, max_length=MAX_MULTI_PREDICT_MODELS)
    features: dict[str, Any] | None = None
    requests: list[MultiModelItemRequest] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_MULTI_PREDICT_MODELS,
    )
    timeout_seconds: float = Field(
        default=DEFAULT_MULTI_PREDICT_TIMEOUT_SECONDS,
        gt=0.0,
        le=MAX_MULTI_PREDICT_TIMEOUT_SECONDS,
    )

    @model_validator(mode="after")
    def _validate_mode(self) -> MultiPredictRequest:
        has_shared = self.models is not None or self.features is not None
        has_explicit = self.requests is not None

        if has_shared and has_explicit:
            raise ValueError(
                "Specify either ('models' + 'features') OR 'requests', not both."
            )
        if not has_shared and not has_explicit:
            raise ValueError(
                "Must specify either ('models' + 'features') OR 'requests'."
            )
        if has_shared:
            if not self.models or self.features is None:
                raise ValueError(
                    "Both 'models' (non-empty list) and 'features' are required in shared mode."
                )
            if len(set(self.models)) != len(self.models):
                raise ValueError("Duplicate model names in 'models' are not allowed.")
        elif self.requests is not None:
            names = [item.model_name for item in self.requests]
            if len(set(names)) != len(names):
                raise ValueError("Duplicate model_name entries in 'requests' are not allowed.")
        return self

    def resolved_items(self) -> list[tuple[str, dict[str, Any]]]:
        if self.requests is not None:
            return [(item.model_name, item.features) for item in self.requests]
        assert self.models is not None and self.features is not None
        return [(name, self.features) for name in self.models]


class PredictResponse(BaseModel):
    """Single-instance prediction response returned by Runtimes and Gateway."""

    model_config = ConfigDict(protected_namespaces=())

    prediction: int
    predicted_label: str
    probability: float | None = None
    probabilities: dict[str, float] | None = None
    model_name: str
    model_version: str
    model_alias: str
    runtime_group: str
    latency_ms: float


class BatchPredictionItem(BaseModel):
    """Per-instance prediction item inside a batch response."""

    prediction: int
    predicted_label: str
    probability: float | None = None
    probabilities: dict[str, float] | None = None


class BatchPredictResponse(BaseModel):
    """Batch prediction response returned by Runtimes and Gateway."""

    model_config = ConfigDict(protected_namespaces=())

    predictions: list[BatchPredictionItem]
    count: int
    model_name: str
    model_version: str
    model_alias: str
    runtime_group: str
    latency_ms: float


class MultiPredictModelOutcome(BaseModel):
    """Outcome of a single model inside POST /v1/predict/multi."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    status: Literal["ok", "error"]
    status_code: int
    result: PredictResponse | None = None
    error: str | None = None
    latency_ms: float


class MultiPredictResponse(BaseModel):
    """Aggregated response for POST /v1/predict/multi (supports 200 / 207 / 503 / 504)."""

    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "partial", "error"]
    results: dict[str, MultiPredictModelOutcome]
    succeeded: int
    failed: int
    total_latency_ms: float


class InternalPredictRequest(BaseModel):
    """Canonicalized internal prediction payload sent from Gateway to a Runtime."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_name: str = Field(..., min_length=1)
    features: dict[str, float]


class InternalBatchPredictRequest(BaseModel):
    """Canonicalized internal batch payload sent from Gateway to a Runtime."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_name: str = Field(..., min_length=1)
    instances: list[dict[str, float]] = Field(..., min_length=1)


class ReloadResponse(BaseModel):
    """Response returned when invalidating/reloading a model on a Runtime."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_name: str
    runtime_group: str
    model_alias: str
    model_version: str | None = None
    previous_version: str | None = None
    evicted_from_memory: bool = False


class ModelCatalogSummary(BaseModel):
    """Public model summary exposed by GET /v1/models."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_alias: str
    runtime_group: str
    loader_type: str
    schema_type: str
    timeout_seconds: float
    max_batch_size: int
    feature_count: int
    enabled: bool
    owner: str
    description: str = ""


class AuditEvent(BaseModel):
    """Structured inference audit event sent asynchronously from Runtimes to Audit Collector."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    event_id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    model_name: str = Field(..., min_length=1)
    model_version: str = Field(..., min_length=1)
    runtime_group: str = Field(..., min_length=1)
    prediction: int
    predicted_label: str
    probability: float | None = None
    latency_ms: float = Field(..., ge=0.0)
    features_json: str = Field(..., min_length=2)

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        clean = value.strip()
        if not _AUDIT_MODEL_NAME_RE.match(clean):
            raise ValueError(
                f"Invalid audit model_name {value!r}: must match {MODEL_NAME_PATTERN}."
            )
        return clean


class AuditEventBatch(BaseModel):
    """Micro-batch payload posted to Audit Collector POST /v1/events."""

    model_config = ConfigDict(extra="forbid")

    events: list[AuditEvent] = Field(..., min_length=1, max_length=5000)
