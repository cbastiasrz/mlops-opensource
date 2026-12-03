from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any

FEATURE_COLUMNS: tuple[str, ...] = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
)

FEATURE_SNAKE_TO_CANONICAL: dict[str, str] = {
    col.replace(" ", "_"): col for col in FEATURE_COLUMNS
}

CLASS_LABELS: dict[int, str] = {
    0: "malignant",
    1: "benign",
}


class FeatureValidationError(ValueError):
    """Raised when input features or model outputs fail validation."""


def build_snake_to_canonical_map(feature_columns: Sequence[str]) -> dict[str, str]:
    """Map snake_case aliases to canonical feature column names."""
    return {col.replace(" ", "_"): col for col in feature_columns}


def _validate_numeric_feature(feature_name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise FeatureValidationError(
            f"Feature '{feature_name}' must be a finite numeric value, "
            f"got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise FeatureValidationError(
            f"Feature '{feature_name}' must be a finite number, got {value!r}."
        )
    return numeric


def normalize_feature_mapping(
    raw_features: Mapping[str, Any],
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> dict[str, float]:
    """Validate and normalize a feature mapping to canonical column order."""
    if not isinstance(raw_features, Mapping):
        raise FeatureValidationError(
            f"Feature record must be a mapping, got {type(raw_features).__name__}."
        )

    ordered_columns = tuple(feature_columns)
    canonical_set = frozenset(ordered_columns)
    snake_to_canonical = build_snake_to_canonical_map(ordered_columns)

    normalized: dict[str, float] = {}
    seen_sources: dict[str, str] = {}
    unknown_keys: list[str] = []

    for key, value in raw_features.items():
        if not isinstance(key, str):
            raise FeatureValidationError(
                f"Feature key must be a string, got {type(key).__name__}."
            )

        if key in canonical_set:
            canonical = key
        elif key in snake_to_canonical:
            canonical = snake_to_canonical[key]
        else:
            unknown_keys.append(key)
            continue

        if canonical in seen_sources:
            raise FeatureValidationError(
                f"Duplicate feature for '{canonical}': "
                f"both '{seen_sources[canonical]}' and '{key}' were provided."
            )

        seen_sources[canonical] = key
        normalized[canonical] = _validate_numeric_feature(canonical, value)

    if unknown_keys:
        unknown_sorted = ", ".join(sorted(unknown_keys))
        raise FeatureValidationError(f"Unknown feature(s): {unknown_sorted}.")

    missing = [col for col in ordered_columns if col not in normalized]
    if missing:
        missing_joined = ", ".join(missing)
        raise FeatureValidationError(f"Missing required feature(s): {missing_joined}.")

    return {col: normalized[col] for col in ordered_columns}


def build_feature_matrix(
    records: Sequence[Mapping[str, Any]],
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> list[list[float]]:
    """Validate records and return a 2D list of floats in canonical column order."""
    if (
        isinstance(records, str | bytes | Mapping)
        or not isinstance(records, Sequence)
        or len(records) == 0
    ):
        raise FeatureValidationError(
            "At least one feature record is required to build an inference batch."
        )

    ordered_columns = tuple(feature_columns)
    return [
        [
            normalized[col]
            for col in ordered_columns
        ]
        for normalized in (
            normalize_feature_mapping(record, feature_columns=ordered_columns)
            for record in records
        )
    ]


def build_feature_dataframe(
    records: Sequence[Mapping[str, Any]],
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> Any:
    """Validate records and build a float64 pandas DataFrame in canonical column order."""
    if (
        isinstance(records, str | bytes | Mapping)
        or not isinstance(records, Sequence)
        or len(records) == 0
    ):
        raise FeatureValidationError(
            "At least one feature record is required to build an inference batch."
        )

    ordered_columns = tuple(feature_columns)
    rows = [
        normalize_feature_mapping(record, feature_columns=ordered_columns)
        for record in records
    ]

    import pandas as pd

    return pd.DataFrame(rows, columns=list(ordered_columns), dtype="float64")


def map_prediction_output(
    pred_class: int,
    probabilities: Sequence[float] | None = None,
    *,
    class_labels: Mapping[int, str] = CLASS_LABELS,
) -> dict[str, Any]:
    """Map raw class prediction and optional class probabilities to API output."""
    if isinstance(pred_class, bool) or not isinstance(pred_class, Integral):
        raise FeatureValidationError(
            f"Predicted class must be an integer, got {type(pred_class).__name__}."
        )

    class_idx = int(pred_class)
    if class_idx not in class_labels:
        raise FeatureValidationError(
            f"Predicted class {class_idx} is not supported; "
            f"expected one of {sorted(class_labels)}."
        )

    prob_map: dict[str, float] | None = None
    predicted_probability: float | None = None

    if probabilities is not None:
        if len(probabilities) != len(class_labels):
            raise FeatureValidationError(
                f"Expected {len(class_labels)} class probabilities, "
                f"got {len(probabilities)}."
            )

        validated_probs: list[float] = []
        for idx, raw_prob in enumerate(probabilities):
            if isinstance(raw_prob, bool) or not isinstance(raw_prob, Real):
                raise FeatureValidationError(
                    f"Probability at index {idx} must be numeric, "
                    f"got {type(raw_prob).__name__}."
                )
            prob_float = float(raw_prob)
            if not math.isfinite(prob_float) or prob_float < 0.0 or prob_float > 1.0:
                raise FeatureValidationError(
                    f"Probability at index {idx} must be finite and within [0, 1], "
                    f"got {raw_prob!r}."
                )
            validated_probs.append(prob_float)

        sorted_classes = sorted(class_labels)
        prob_map = {
            class_labels[cls_id]: validated_probs[pos]
            for pos, cls_id in enumerate(sorted_classes)
        }
        class_pos = sorted_classes.index(class_idx)
        predicted_probability = validated_probs[class_pos]

    return {
        "prediction": class_idx,
        "predicted_label": class_labels[class_idx],
        "probability": predicted_probability,
        "probabilities": prob_map,
    }
