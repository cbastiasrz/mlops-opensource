from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_RUNTIME_GROUP = "runtime-ml-sklearn"
DEFAULT_MLFLOW_TRACKING_URI = "http://mlflow:5000"
DEFAULT_MODEL_CATALOG_PATH = "models/catalog.yaml"
DEFAULT_AUDIT_COLLECTOR_URL = "http://audit-collector:8090"
DEFAULT_AUDIT_ENABLED = True
DEFAULT_AUDIT_QUEUE_SIZE = 2048
DEFAULT_AUDIT_BATCH_SIZE = 50
DEFAULT_AUDIT_FLUSH_INTERVAL_SECONDS = 1.0
DEFAULT_AUDIT_TIMEOUT_SECONDS = 2.0
DEFAULT_WORKER_MAX_MODELS_IN_MEMORY = 5
DEFAULT_WORKER_MAX_DISK_MODELS = 10
DEFAULT_MODEL_CACHE_DIR = "/var/lib/mlops/model_cache"
DEFAULT_ALIAS_REFRESH_TTL_SECONDS = 30.0
DEFAULT_RUNTIME_HOST = "0.0.0.0"
DEFAULT_RUNTIME_PORT = 8001
DEFAULT_LOG_LEVEL = "INFO"


def _parse_int(name: str, raw: str | None, default: int, *, min_value: int, max_value: int | None = None) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < min_value or (max_value is not None and value > max_value):
        raise ValueError(f"{name} out of bounds: {value}.")
    return value


def _parse_float(name: str, raw: str | None, default: float, *, min_value: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean flag value: {raw!r}.")


@dataclass(frozen=True)
class RuntimeSettings:
    runtime_group: str = DEFAULT_RUNTIME_GROUP
    mlflow_tracking_uri: str = DEFAULT_MLFLOW_TRACKING_URI
    catalog_path: Path = Path(DEFAULT_MODEL_CATALOG_PATH)
    audit_collector_url: str = DEFAULT_AUDIT_COLLECTOR_URL
    audit_enabled: bool = DEFAULT_AUDIT_ENABLED
    audit_queue_size: int = DEFAULT_AUDIT_QUEUE_SIZE
    audit_batch_size: int = DEFAULT_AUDIT_BATCH_SIZE
    audit_flush_interval_seconds: float = DEFAULT_AUDIT_FLUSH_INTERVAL_SECONDS
    audit_timeout_seconds: float = DEFAULT_AUDIT_TIMEOUT_SECONDS
    max_models_in_memory: int = DEFAULT_WORKER_MAX_MODELS_IN_MEMORY
    max_disk_models: int = DEFAULT_WORKER_MAX_DISK_MODELS
    model_cache_dir: Path = Path(DEFAULT_MODEL_CACHE_DIR)
    alias_refresh_ttl_seconds: float = DEFAULT_ALIAS_REFRESH_TTL_SECONDS
    host: str = DEFAULT_RUNTIME_HOST
    port: int = DEFAULT_RUNTIME_PORT
    log_level: str = DEFAULT_LOG_LEVEL


def load_runtime_settings(env: Mapping[str, str] | None = None) -> RuntimeSettings:
    source = os.environ if env is None else env
    return RuntimeSettings(
        runtime_group=(source.get("RUNTIME_GROUP") or DEFAULT_RUNTIME_GROUP).strip(),
        mlflow_tracking_uri=(
            source.get("MLFLOW_TRACKING_URI") or DEFAULT_MLFLOW_TRACKING_URI
        ).strip().rstrip("/"),
        catalog_path=Path((source.get("MODEL_CATALOG_PATH") or DEFAULT_MODEL_CATALOG_PATH).strip()),
        audit_collector_url=(
            source.get("AUDIT_COLLECTOR_URL") or DEFAULT_AUDIT_COLLECTOR_URL
        ).strip().rstrip("/"),
        audit_enabled=_parse_bool(source.get("AUDIT_ENABLED"), DEFAULT_AUDIT_ENABLED),
        audit_queue_size=_parse_int(
            "AUDIT_QUEUE_SIZE",
            source.get("AUDIT_QUEUE_SIZE"),
            DEFAULT_AUDIT_QUEUE_SIZE,
            min_value=1,
        ),
        audit_batch_size=_parse_int(
            "AUDIT_BATCH_SIZE",
            source.get("AUDIT_BATCH_SIZE"),
            DEFAULT_AUDIT_BATCH_SIZE,
            min_value=1,
        ),
        audit_flush_interval_seconds=_parse_float(
            "AUDIT_FLUSH_INTERVAL_SECONDS",
            source.get("AUDIT_FLUSH_INTERVAL_SECONDS"),
            DEFAULT_AUDIT_FLUSH_INTERVAL_SECONDS,
            min_value=0.05,
        ),
        audit_timeout_seconds=_parse_float(
            "AUDIT_TIMEOUT_SECONDS",
            source.get("AUDIT_TIMEOUT_SECONDS"),
            DEFAULT_AUDIT_TIMEOUT_SECONDS,
            min_value=0.1,
        ),
        max_models_in_memory=_parse_int(
            "WORKER_MAX_MODELS_IN_MEMORY",
            source.get("WORKER_MAX_MODELS_IN_MEMORY"),
            DEFAULT_WORKER_MAX_MODELS_IN_MEMORY,
            min_value=1,
        ),
        max_disk_models=_parse_int(
            "WORKER_MAX_DISK_MODELS",
            source.get("WORKER_MAX_DISK_MODELS"),
            DEFAULT_WORKER_MAX_DISK_MODELS,
            min_value=1,
        ),
        model_cache_dir=Path(
            (source.get("MODEL_CACHE_DIR") or DEFAULT_MODEL_CACHE_DIR).strip()
        ),
        alias_refresh_ttl_seconds=_parse_float(
            "ALIAS_REFRESH_TTL_SECONDS",
            source.get("ALIAS_REFRESH_TTL_SECONDS"),
            DEFAULT_ALIAS_REFRESH_TTL_SECONDS,
            min_value=0.0,
        ),
        host=(source.get("RUNTIME_HOST") or DEFAULT_RUNTIME_HOST).strip(),
        port=_parse_int(
            "RUNTIME_PORT",
            source.get("RUNTIME_PORT"),
            DEFAULT_RUNTIME_PORT,
            min_value=1,
            max_value=65535,
        ),
        log_level=(source.get("RUNTIME_LOG_LEVEL") or source.get("LOG_LEVEL") or DEFAULT_LOG_LEVEL)
        .strip()
        .upper(),
    )
