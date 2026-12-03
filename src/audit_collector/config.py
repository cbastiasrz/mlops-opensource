from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_AUDIT_HOST = "0.0.0.0"
DEFAULT_AUDIT_PORT = 8090
DEFAULT_AUDIT_S3_ENDPOINT_URL = "http://minio:9000"
DEFAULT_AUDIT_S3_BUCKET = "inference-logs"
DEFAULT_AUDIT_S3_REGION = "us-east-1"
DEFAULT_AUDIT_MAX_BUFFER_RECORDS = 10000
DEFAULT_AUDIT_FLUSH_BATCH_SIZE = 200
DEFAULT_AUDIT_FLUSH_INTERVAL_SECONDS = 5.0
DEFAULT_LOG_LEVEL = "INFO"


def _parse_int(name: str, raw: str | None, default: int, *, min_value: int, max_value: int | None = None) -> int:
    if raw is None or raw.strip() == "":
        return default
    value = int(raw.strip())
    if value < min_value or (max_value is not None and value > max_value):
        raise ValueError(f"{name} out of range: {value}.")
    return value


def _parse_float(name: str, raw: str | None, default: float, *, min_value: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    value = float(raw.strip())
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


@dataclass(frozen=True)
class AuditCollectorSettings:
    host: str = DEFAULT_AUDIT_HOST
    port: int = DEFAULT_AUDIT_PORT
    s3_endpoint_url: str = DEFAULT_AUDIT_S3_ENDPOINT_URL
    s3_bucket: str = DEFAULT_AUDIT_S3_BUCKET
    s3_region: str = DEFAULT_AUDIT_S3_REGION
    s3_access_key: str = ""
    s3_secret_key: str = ""
    local_output_dir: Path | None = None
    max_buffer_records: int = DEFAULT_AUDIT_MAX_BUFFER_RECORDS
    flush_batch_size: int = DEFAULT_AUDIT_FLUSH_BATCH_SIZE
    flush_interval_seconds: float = DEFAULT_AUDIT_FLUSH_INTERVAL_SECONDS
    log_level: str = DEFAULT_LOG_LEVEL


def load_audit_collector_settings(
    env: Mapping[str, str] | None = None,
) -> AuditCollectorSettings:
    source = os.environ if env is None else env
    raw_local_dir = (source.get("AUDIT_LOCAL_OUTPUT_DIR") or "").strip()
    return AuditCollectorSettings(
        host=(source.get("AUDIT_HOST") or DEFAULT_AUDIT_HOST).strip(),
        port=_parse_int(
            "AUDIT_PORT",
            source.get("AUDIT_PORT"),
            DEFAULT_AUDIT_PORT,
            min_value=1,
            max_value=65535,
        ),
        s3_endpoint_url=(
            source.get("AUDIT_S3_ENDPOINT_URL") or DEFAULT_AUDIT_S3_ENDPOINT_URL
        ).strip().rstrip("/"),
        s3_bucket=(
            source.get("MINIO_AUDIT_BUCKET")
            or source.get("AUDIT_S3_BUCKET")
            or DEFAULT_AUDIT_S3_BUCKET
        ).strip(),
        s3_region=(source.get("AUDIT_S3_REGION") or DEFAULT_AUDIT_S3_REGION).strip(),
        s3_access_key=(source.get("AUDIT_S3_ACCESS_KEY") or "").strip(),
        s3_secret_key=(source.get("AUDIT_S3_SECRET_KEY") or "").strip(),
        local_output_dir=Path(raw_local_dir) if raw_local_dir else None,
        max_buffer_records=_parse_int(
            "AUDIT_MAX_BUFFER_RECORDS",
            source.get("AUDIT_MAX_BUFFER_RECORDS"),
            DEFAULT_AUDIT_MAX_BUFFER_RECORDS,
            min_value=1,
        ),
        flush_batch_size=_parse_int(
            "AUDIT_FLUSH_BATCH_SIZE",
            source.get("AUDIT_FLUSH_BATCH_SIZE"),
            DEFAULT_AUDIT_FLUSH_BATCH_SIZE,
            min_value=1,
        ),
        flush_interval_seconds=_parse_float(
            "AUDIT_FLUSH_INTERVAL_SECONDS",
            source.get("AUDIT_FLUSH_INTERVAL_SECONDS"),
            DEFAULT_AUDIT_FLUSH_INTERVAL_SECONDS,
            min_value=0.1,
        ),
        log_level=(source.get("AUDIT_LOG_LEVEL") or source.get("LOG_LEVEL") or DEFAULT_LOG_LEVEL)
        .strip()
        .upper(),
    )
