from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_CATALOG_PATH = "models/catalog.yaml"
DEFAULT_GATEWAY_HOST = "0.0.0.0"
DEFAULT_GATEWAY_PORT = 8000
DEFAULT_REQUEST_TIMEOUT_SECONDS = 15.0
DEFAULT_MULTI_TIMEOUT_SECONDS = 25.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 3.0
DEFAULT_LOG_LEVEL = "INFO"


def _parse_int(name: str, raw: str | None, default: int, *, min_value: int, max_value: int) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < min_value or value > max_value:
        raise ValueError(f"{name} must be within [{min_value}, {max_value}], got {value}.")
    return value


def _parse_float(name: str, raw: str | None, default: float, *, min_value: float, max_value: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    if value < min_value or value > max_value:
        raise ValueError(f"{name} must be within [{min_value}, {max_value}], got {value}.")
    return value


@dataclass(frozen=True)
class GatewaySettings:
    catalog_path: Path = Path(DEFAULT_MODEL_CATALOG_PATH)
    host: str = DEFAULT_GATEWAY_HOST
    port: int = DEFAULT_GATEWAY_PORT
    default_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_multi_timeout_seconds: float = DEFAULT_MULTI_TIMEOUT_SECONDS
    health_timeout_seconds: float = DEFAULT_HEALTH_TIMEOUT_SECONDS
    log_level: str = DEFAULT_LOG_LEVEL


def load_gateway_settings(env: Mapping[str, str] | None = None) -> GatewaySettings:
    source = os.environ if env is None else env
    return GatewaySettings(
        catalog_path=Path((source.get("MODEL_CATALOG_PATH") or DEFAULT_MODEL_CATALOG_PATH).strip()),
        host=(source.get("GATEWAY_HOST") or DEFAULT_GATEWAY_HOST).strip(),
        port=_parse_int(
            "GATEWAY_PORT",
            source.get("GATEWAY_PORT"),
            DEFAULT_GATEWAY_PORT,
            min_value=1,
            max_value=65535,
        ),
        default_timeout_seconds=_parse_float(
            "GATEWAY_DEFAULT_TIMEOUT_SECONDS",
            source.get("GATEWAY_DEFAULT_TIMEOUT_SECONDS"),
            DEFAULT_REQUEST_TIMEOUT_SECONDS,
            min_value=0.1,
            max_value=60.0,
        ),
        max_multi_timeout_seconds=_parse_float(
            "GATEWAY_MAX_MULTI_TIMEOUT_SECONDS",
            source.get("GATEWAY_MAX_MULTI_TIMEOUT_SECONDS"),
            DEFAULT_MULTI_TIMEOUT_SECONDS,
            min_value=0.5,
            max_value=30.0,
        ),
        health_timeout_seconds=_parse_float(
            "GATEWAY_HEALTH_TIMEOUT_SECONDS",
            source.get("GATEWAY_HEALTH_TIMEOUT_SECONDS"),
            DEFAULT_HEALTH_TIMEOUT_SECONDS,
            min_value=0.2,
            max_value=15.0,
        ),
        log_level=(source.get("GATEWAY_LOG_LEVEL") or source.get("LOG_LEVEL") or DEFAULT_LOG_LEVEL)
        .strip()
        .upper(),
    )
