from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from src.api.preprocessing import FEATURE_COLUMNS, FEATURE_SNAKE_TO_CANONICAL

_CANONICAL_FEATURE_SET: frozenset[str] = frozenset(FEATURE_COLUMNS)


def _validate_strict_finite_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(
            "Feature value must be a finite numeric value (int or float)."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(
            "Feature value must be finite (NaN and Inf are not allowed)."
        )
    return numeric


StrictFiniteFloat = Annotated[
    float, BeforeValidator(_validate_strict_finite_float)
]


class BreastCancerFeatures(BaseModel):
    """Strict schema for the 30 Wisconsin Breast Cancer features."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    mean_radius: StrictFiniteFloat = Field(..., alias="mean radius")
    mean_texture: StrictFiniteFloat = Field(..., alias="mean texture")
    mean_perimeter: StrictFiniteFloat = Field(..., alias="mean perimeter")
    mean_area: StrictFiniteFloat = Field(..., alias="mean area")
    mean_smoothness: StrictFiniteFloat = Field(..., alias="mean smoothness")
    mean_compactness: StrictFiniteFloat = Field(..., alias="mean compactness")
    mean_concavity: StrictFiniteFloat = Field(..., alias="mean concavity")
    mean_concave_points: StrictFiniteFloat = Field(..., alias="mean concave points")
    mean_symmetry: StrictFiniteFloat = Field(..., alias="mean symmetry")
    mean_fractal_dimension: StrictFiniteFloat = Field(
        ..., alias="mean fractal dimension"
    )
    radius_error: StrictFiniteFloat = Field(..., alias="radius error")
    texture_error: StrictFiniteFloat = Field(..., alias="texture error")
    perimeter_error: StrictFiniteFloat = Field(..., alias="perimeter error")
    area_error: StrictFiniteFloat = Field(..., alias="area error")
    smoothness_error: StrictFiniteFloat = Field(..., alias="smoothness error")
    compactness_error: StrictFiniteFloat = Field(..., alias="compactness error")
    concavity_error: StrictFiniteFloat = Field(..., alias="concavity error")
    concave_points_error: StrictFiniteFloat = Field(..., alias="concave points error")
    symmetry_error: StrictFiniteFloat = Field(..., alias="symmetry error")
    fractal_dimension_error: StrictFiniteFloat = Field(
        ..., alias="fractal dimension error"
    )
    worst_radius: StrictFiniteFloat = Field(..., alias="worst radius")
    worst_texture: StrictFiniteFloat = Field(..., alias="worst texture")
    worst_perimeter: StrictFiniteFloat = Field(..., alias="worst perimeter")
    worst_area: StrictFiniteFloat = Field(..., alias="worst area")
    worst_smoothness: StrictFiniteFloat = Field(..., alias="worst smoothness")
    worst_compactness: StrictFiniteFloat = Field(..., alias="worst compactness")
    worst_concavity: StrictFiniteFloat = Field(..., alias="worst concavity")
    worst_concave_points: StrictFiniteFloat = Field(..., alias="worst concave points")
    worst_symmetry: StrictFiniteFloat = Field(..., alias="worst symmetry")
    worst_fractal_dimension: StrictFiniteFloat = Field(
        ..., alias="worst fractal dimension"
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_duplicate_aliases(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        seen_canonical: dict[str, str] = {}
        for key in data:
            if not isinstance(key, str):
                continue
            canonical = FEATURE_SNAKE_TO_CANONICAL.get(key, key)
            if canonical in _CANONICAL_FEATURE_SET:
                if canonical in seen_canonical:
                    raise ValueError(
                        f"Duplicate feature provided for '{canonical}': "
                        f"'{seen_canonical[canonical]}' and '{key}'."
                    )
                seen_canonical[canonical] = key
        return data

    def to_canonical_dict(self) -> dict[str, float]:
        """Return all 30 features keyed by canonical space-separated names in order."""
        return {
            canonical: float(getattr(self, snake_name))
            for snake_name, canonical in FEATURE_SNAKE_TO_CANONICAL.items()
        }


class PredictRequest(BaseModel):
    """Single-instance prediction request payload."""

    model_config = ConfigDict(extra="forbid")

    features: BreastCancerFeatures


class BatchPredictRequest(BaseModel):
    """Batch prediction request payload."""

    model_config = ConfigDict(extra="forbid")

    instances: list[BreastCancerFeatures] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    """Single-instance prediction response payload."""

    model_config = ConfigDict(protected_namespaces=())

    prediction: int
    predicted_label: str
    probability: float | None = None
    probabilities: dict[str, float] | None = None
    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    latency_ms: float


class BatchPredictItem(BaseModel):
    """Individual prediction entry within a batch response."""

    prediction: int
    predicted_label: str
    probability: float | None = None
    probabilities: dict[str, float] | None = None


class BatchPredictResponse(BaseModel):
    """Batch prediction response payload."""

    model_config = ConfigDict(protected_namespaces=())

    predictions: list[BatchPredictItem]
    count: int
    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Readiness and model metadata status payload."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_name: str
    model_alias: str
    model_version: str | None = None
    run_id: str | None = None
    data_dvc_md5: str | None = None
    mlflow_tracking_uri: str
    error: str | None = None
