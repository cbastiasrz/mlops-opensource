from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MLFLOW_TRACKING_URI = "http://mlflow:5000"
DEFAULT_SERVING_MODEL_NAME = "breast-cancer-classifier"
DEFAULT_SERVING_MODEL_ALIAS = "champion"
DEFAULT_SERVING_HOST = "0.0.0.0"
DEFAULT_SERVING_PORT = 8000
DEFAULT_MODEL_LOAD_MAX_RETRIES = 5
DEFAULT_MODEL_LOAD_RETRY_DELAY_SECONDS = 2.0
DEFAULT_MODEL_RELOAD_INTERVAL_SECONDS = 15.0
DEFAULT_LOG_LEVEL = "INFO"


@dataclass(frozen=True)
class ServingSettings:
    """Runtime configuration for the model serving API."""

    mlflow_tracking_uri: str = DEFAULT_MLFLOW_TRACKING_URI
    model_name: str = DEFAULT_SERVING_MODEL_NAME
    model_alias: str = DEFAULT_SERVING_MODEL_ALIAS
    host: str = DEFAULT_SERVING_HOST
    port: int = DEFAULT_SERVING_PORT
    model_load_max_retries: int = DEFAULT_MODEL_LOAD_MAX_RETRIES
    model_load_retry_delay_seconds: float = DEFAULT_MODEL_LOAD_RETRY_DELAY_SECONDS
    model_reload_interval_seconds: float = DEFAULT_MODEL_RELOAD_INTERVAL_SECONDS
    log_level: str = DEFAULT_LOG_LEVEL

    @property
    def model_uri(self) -> str:
        """Return the MLflow alias-based model URI."""
        return f"models:/{self.model_name}@{self.model_alias}"


def _read_str(env: Mapping[str, str], key: str, default: str) -> str:
    raw = env.get(key)
    if raw is None:
        return default
    cleaned = raw.strip()
    return cleaned if cleaned else default


def _read_int(
    env: Mapping[str, str],
    key: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    raw = env.get(key)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"Environment variable '{key}' must be an integer, got {raw!r}."
            ) from exc

    if min_value is not None and value < min_value:
        raise ValueError(
            f"Environment variable '{key}' must be >= {min_value}, got {value}."
        )
    if max_value is not None and value > max_value:
        raise ValueError(
            f"Environment variable '{key}' must be <= {max_value}, got {value}."
        )
    return value


def _read_float(
    env: Mapping[str, str],
    key: str,
    default: float,
    *,
    min_value: float | None = None,
) -> float:
    raw = env.get(key)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"Environment variable '{key}' must be a float, got {raw!r}."
            ) from exc

    if min_value is not None and value < min_value:
        raise ValueError(
            f"Environment variable '{key}' must be >= {min_value}, got {value}."
        )
    return value


def load_settings(env: Mapping[str, str] | None = None) -> ServingSettings:
    """Load and validate serving configuration from environment variables."""
    source = os.environ if env is None else env
    return ServingSettings(
        mlflow_tracking_uri=_read_str(
            source, "MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI
        ),
        model_name=_read_str(
            source, "SERVING_MODEL_NAME", DEFAULT_SERVING_MODEL_NAME
        ),
        model_alias=_read_str(
            source, "SERVING_MODEL_ALIAS", DEFAULT_SERVING_MODEL_ALIAS
        ),
        host=_read_str(source, "SERVING_HOST", DEFAULT_SERVING_HOST),
        port=_read_int(
            source,
            "SERVING_PORT",
            DEFAULT_SERVING_PORT,
            min_value=1,
            max_value=65535,
        ),
        model_load_max_retries=_read_int(
            source,
            "MODEL_LOAD_MAX_RETRIES",
            DEFAULT_MODEL_LOAD_MAX_RETRIES,
            min_value=1,
        ),
        model_load_retry_delay_seconds=_read_float(
            source,
            "MODEL_LOAD_RETRY_DELAY_SECONDS",
            DEFAULT_MODEL_LOAD_RETRY_DELAY_SECONDS,
            min_value=0.0,
        ),
        model_reload_interval_seconds=_read_float(
            source,
            "MODEL_RELOAD_INTERVAL_SECONDS",
            DEFAULT_MODEL_RELOAD_INTERVAL_SECONDS,
            min_value=0.0,
        ),
        log_level=_read_str(source, "LOG_LEVEL", DEFAULT_LOG_LEVEL).upper(),
    )
