from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.common.contracts import MODEL_NAME_PATTERN

DEFAULT_CATALOG_PATH = Path("models/catalog.yaml")
MAX_MODEL_TIMEOUT_SECONDS = 60.0
DEFAULT_MODEL_TIMEOUT_SECONDS = 15.0
MAX_BATCH_SIZE_LIMIT = 5000

_MODEL_NAME_RE = re.compile(MODEL_NAME_PATTERN)
_ALIAS_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_PINNED_IMAGE_RE = re.compile(r"^[^:\s]+(:[^:/\s]+|@sha256:[0-9a-f]{64})$")

RuntimeGroup = Literal[
    "runtime-ml-sklearn",
    "runtime-ml-gbdt",
    "runtime-dl-onnx",
    "runtime-dl-torch-gpu",
]
LoaderType = Literal["sklearn", "xgboost", "onnxruntime", "pytorch"]
SchemaType = Literal["tabular_numeric"]


def resolve_image_reference(
    image_ref: str,
    *,
    image_registry: str | None = None,
    image_tag: str | None = None,
) -> str:
    """Optionally apply an explicit registry prefix and/or immutable tag override."""
    resolved = image_ref.strip()
    if image_tag:
        clean_tag = image_tag.strip()
        if not clean_tag or clean_tag == "latest":
            raise ValueError(f"Image tag override must be explicit and non-latest, got {image_tag!r}.")
        if "@sha256:" in resolved:
            base = resolved.split("@sha256:", 1)[0]
            resolved = f"{base}@{clean_tag}" if clean_tag.startswith("sha256:") else f"{base}:{clean_tag}"
        elif ":" in resolved.rsplit("/", 1)[-1]:
            base = resolved.rsplit(":", 1)[0]
            resolved = f"{base}:{clean_tag}"
        else:
            resolved = f"{resolved}:{clean_tag}"

    if image_registry:
        clean_registry = image_registry.strip().rstrip("/")
        # Only prepend registry when the image has no explicit host/namespace prefix
        if "/" not in resolved:
            resolved = f"{clean_registry}/{resolved}"

    return resolved


class DriftThresholds(BaseModel):
    """Per-model Evidently drift thresholds."""

    model_config = ConfigDict(extra="forbid")

    stattest_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    drift_share_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    key_feature_drift_count_threshold: int = Field(default=3, ge=1)
    min_current_rows: int = Field(default=20, ge=1)


class ModelCatalogEntry(BaseModel):
    """Declarative specification for a single registered model in models/catalog.yaml."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_name: str
    model_alias: str = "champion"
    runtime_group: RuntimeGroup
    runtime_url: str
    loader_type: LoaderType
    train_image: str
    serve_image: str
    train_module: str
    training_pool: str = "cpu_training_pool"
    schema_type: SchemaType = "tabular_numeric"
    timeout_seconds: float = Field(
        default=DEFAULT_MODEL_TIMEOUT_SECONDS,
        gt=0.0,
        le=MAX_MODEL_TIMEOUT_SECONDS,
    )
    max_batch_size: int = Field(default=1000, ge=1, le=MAX_BATCH_SIZE_LIMIT)
    enabled: bool = True
    owner: str = "mlops-platform"
    description: str = ""
    class_labels: dict[int, str]
    feature_columns: list[str] = Field(..., min_length=1)
    drift_features: list[str] = Field(default_factory=list)
    drift_thresholds: DriftThresholds = Field(default_factory=DriftThresholds)

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        clean = value.strip()
        if not _MODEL_NAME_RE.match(clean):
            raise ValueError(
                f"Invalid model_name {value!r}: must match {_MODEL_NAME_RE.pattern}."
            )
        return clean

    @field_validator("model_alias")
    @classmethod
    def _validate_model_alias(cls, value: str) -> str:
        clean = value.strip()
        if not _ALIAS_RE.match(clean):
            raise ValueError(f"Invalid model_alias {value!r}.")
        return clean

    @field_validator("runtime_url")
    @classmethod
    def _validate_runtime_url(cls, value: str) -> str:
        clean = value.strip().rstrip("/")
        if not (clean.startswith("http://") or clean.startswith("https://")):
            raise ValueError(
                f"runtime_url must start with http:// or https://, got {value!r}."
            )
        return clean

    @field_validator("train_image", "serve_image")
    @classmethod
    def _validate_pinned_image(cls, value: str) -> str:
        clean = value.strip()
        if clean.endswith(":latest"):
            raise ValueError(f"Image reference must never use :latest: {value!r}.")
        if not _PINNED_IMAGE_RE.match(clean):
            raise ValueError(
                f"Image reference must specify an explicit pinned tag or sha256 digest: {value!r}."
            )
        return clean

    @field_validator("train_module", "training_pool", "owner")
    @classmethod
    def _validate_non_empty_str(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Field must be a non-empty string.")
        return clean

    @field_validator("class_labels")
    @classmethod
    def _validate_class_labels(cls, value: dict[int, str]) -> dict[int, str]:
        if len(value) < 2:
            raise ValueError("class_labels must define at least 2 classes.")
        cleaned: dict[int, str] = {}
        for k, v in value.items():
            label = str(v).strip()
            if not label:
                raise ValueError(f"Class label for key {k!r} cannot be empty.")
            cleaned[int(k)] = label
        return cleaned

    @field_validator("feature_columns")
    @classmethod
    def _validate_feature_columns(cls, value: list[str]) -> list[str]:
        cleaned = [col.strip() for col in value]
        if any(not col for col in cleaned):
            raise ValueError("feature_columns cannot contain empty column names.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("feature_columns must not contain duplicate names.")
        return cleaned

    @model_validator(mode="after")
    def _validate_cross_field_consistency(self) -> ModelCatalogEntry:
        feature_set = set(self.feature_columns)
        if len(set(self.drift_features)) != len(self.drift_features):
            raise ValueError(
                f"Model '{self.model_name}' has duplicate entries in drift_features."
            )
        unknown_drift = [col for col in self.drift_features if col not in feature_set]
        if unknown_drift:
            raise ValueError(
                f"Model '{self.model_name}' references unknown drift_features not in "
                f"feature_columns: {unknown_drift}."
            )
        return self

    @property
    def model_uri(self) -> str:
        return f"models:/{self.model_name}@{self.model_alias}"


class ModelCatalog(BaseModel):
    """Top-level declarative multi-model catalog."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    version: str = "1"
    defaults: dict[str, Any] = Field(default_factory=dict)
    models: list[ModelCatalogEntry] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_model_names(self) -> ModelCatalog:
        seen: set[str] = set()
        for entry in self.models:
            if entry.model_name in seen:
                raise ValueError(f"Duplicate model_name in catalog: '{entry.model_name}'.")
            seen.add(entry.model_name)
        return self

    def get_model(self, model_name: str, *, enabled_only: bool = False) -> ModelCatalogEntry | None:
        for entry in self.models:
            if entry.model_name == model_name:
                if enabled_only and not entry.enabled:
                    return None
                return entry
        return None

    def list_models(
        self,
        *,
        runtime_group: str | None = None,
        enabled_only: bool = True,
    ) -> list[ModelCatalogEntry]:
        result: list[ModelCatalogEntry] = []
        for entry in self.models:
            if enabled_only and not entry.enabled:
                continue
            if runtime_group is not None and entry.runtime_group != runtime_group:
                continue
            result.append(entry)
        return result

    def runtime_urls(self, *, enabled_only: bool = True) -> dict[str, str]:
        urls: dict[str, str] = {}
        for entry in self.list_models(enabled_only=enabled_only):
            urls.setdefault(entry.runtime_group, entry.runtime_url)
        return urls


def _resolve_catalog_path(path: Path | str | None) -> Path:
    if path is not None:
        return Path(path)
    env_path = os.getenv("MODEL_CATALOG_PATH")
    if env_path:
        return Path(env_path)
    direct = DEFAULT_CATALOG_PATH
    if direct.is_file():
        return direct
    repo_relative = Path(__file__).resolve().parents[2] / DEFAULT_CATALOG_PATH
    return repo_relative


def _merge_model_defaults(
    defaults: dict[str, Any],
    item: dict[str, Any],
) -> dict[str, Any]:
    """Apply top-level catalog defaults to a model entry (merging nested dicts like drift_thresholds)."""
    merged: dict[str, Any] = {}
    for key, val in defaults.items():
        merged[key] = dict(val) if isinstance(val, dict) else val
    for key, val in item.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **val}
        else:
            merged[key] = val
    return merged


def load_catalog(
    path: Path | str | None = None,
    *,
    image_registry: str | None = None,
    image_tag: str | None = None,
) -> ModelCatalog:
    """Load and strictly validate models/catalog.yaml."""
    import yaml

    resolved_path = _resolve_catalog_path(path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Model catalog not found: {resolved_path}")

    raw_data = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Model catalog must be a YAML mapping, got {type(raw_data).__name__}.")

    raw_defaults = raw_data.get("defaults")
    if raw_defaults is not None and not isinstance(raw_defaults, dict):
        raise ValueError(
            f"Model catalog 'defaults' must be a YAML mapping, got {type(raw_defaults).__name__}."
        )
    defaults_map: dict[str, Any] = dict(raw_defaults) if isinstance(raw_defaults, dict) else {}

    registry_override = (
        image_registry if image_registry is not None else os.getenv("IMAGE_REGISTRY", "").strip() or None
    )
    tag_override = (
        image_tag if image_tag is not None else os.getenv("MLOPS_IMAGE_TAG", "").strip() or None
    )

    raw_models = raw_data.get("models")
    if isinstance(raw_models, list) and (defaults_map or registry_override or tag_override):
        updated_models: list[Any] = []
        for item in raw_models:
            if isinstance(item, dict):
                copied = _merge_model_defaults(defaults_map, item) if defaults_map else dict(item)
                if registry_override or tag_override:
                    if "train_image" in copied and isinstance(copied["train_image"], str):
                        copied["train_image"] = resolve_image_reference(
                            copied["train_image"],
                            image_registry=registry_override,
                            image_tag=tag_override,
                        )
                    if "serve_image" in copied and isinstance(copied["serve_image"], str):
                        copied["serve_image"] = resolve_image_reference(
                            copied["serve_image"],
                            image_registry=registry_override,
                            image_tag=tag_override,
                        )
                updated_models.append(copied)
            else:
                updated_models.append(item)
        raw_data = dict(raw_data)
        raw_data["models"] = updated_models

    return ModelCatalog.model_validate(raw_data)
