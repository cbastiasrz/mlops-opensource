from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

logger = logging.getLogger(__name__)

VALID_SEVERITIES: frozenset[str] = frozenset({"info", "warning", "critical"})


def _sanitize_url_for_logs(url: str) -> str:
    """Return scheme and host for safe logging without exposing webhook path tokens."""
    parsed = urllib_parse.urlparse(url)
    host = parsed.hostname or "unknown-host"
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme}://{host}{port}"


def build_drift_alert_payload(
    drift_summary: dict[str, Any],
    *,
    severity: str = "warning",
) -> dict[str, Any]:
    """Build a structured, Slack-compatible drift alert payload."""
    normalized_severity = severity.strip().lower()
    if normalized_severity not in VALID_SEVERITIES:
        raise ValueError(
            f"Unsupported alert severity {severity!r}; "
            f"expected one of {sorted(VALID_SEVERITIES)}."
        )

    drifted_count = int(drift_summary.get("drifted_features_count", 0))
    total_count = int(drift_summary.get("total_features_count", 0))
    drifted_share = float(drift_summary.get("drifted_features_share", 0.0))
    key_drifted = list(drift_summary.get("key_features_drifted", []))
    key_drifted_count = int(
        drift_summary.get("key_features_drifted_count", len(key_drifted))
    )
    current_rows = int(drift_summary.get("current_rows", 0))
    missing_share = float(drift_summary.get("missing_values_share", 0.0))

    key_features_detail = ", ".join(key_drifted) if key_drifted else "none"
    text = (
        f"[{normalized_severity.upper()}] Data drift alert: "
        f"{drifted_count}/{total_count} features drifted ({drifted_share:.1%}), "
        f"{key_drifted_count} key clinical features drifted ({key_features_detail}), "
        f"current_rows={current_rows}, missing_values_share={missing_share:.2%}."
    )

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": "model_data_drift_detected",
        "severity": normalized_severity,
        "text": text,
        "drift_summary": dict(drift_summary),
    }


def write_alert_record(
    alert_payload: dict[str, Any],
    alerts_path: Path | str,
) -> Path:
    """Append a structured JSONL alert record to alerts_path, creating parent dirs."""
    target = Path(alerts_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(alert_payload, sort_keys=True, default=str)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(f"{serialized}\n")
    logger.info("Recorded drift alert to %s", target)
    return target


def send_webhook_alert(
    alert_payload: dict[str, Any],
    webhook_url: str | None = None,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Send a JSON alert payload to an HTTP/HTTPS webhook with default TLS verification."""
    raw_url = (
        webhook_url
        if webhook_url is not None
        else os.getenv("ALERT_WEBHOOK_URL", "")
    )
    target_url = raw_url.strip()

    if not target_url:
        logger.info("Alert webhook URL is not configured; skipping webhook delivery.")
        return {"sent": False, "reason": "webhook_not_configured"}

    parsed = urllib_parse.urlparse(target_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        logger.warning(
            "Invalid alert webhook URL scheme or host (scheme=%r); skipping delivery.",
            parsed.scheme,
        )
        return {
            "sent": False,
            "reason": "invalid_webhook_url",
            "error": "Webhook URL must start with http:// or https:// and include a host.",
        }

    payload_to_send = dict(alert_payload)
    if not payload_to_send.get("text"):
        severity = str(payload_to_send.get("severity", "warning")).upper()
        payload_to_send["text"] = f"[{severity}] MLOps data drift alert triggered."

    body = json.dumps(payload_to_send, default=str).encode("utf-8")
    req = urllib_request.Request(
        target_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "mlops-drift-monitor/1.0",
        },
        method="POST",
    )
    safe_target = _sanitize_url_for_logs(target_url)

    try:
        with urllib_request.urlopen(req, timeout=timeout_seconds) as response:
            status_code = int(getattr(response, "status", response.getcode()))
    except urllib_error.HTTPError as exc:
        logger.error(
            "Alert webhook %s returned HTTP %s: %s",
            safe_target,
            exc.code,
            exc.reason,
        )
        return {
            "sent": False,
            "reason": "http_error",
            "status_code": int(exc.code),
            "error": str(exc.reason),
        }
    except (urllib_error.URLError, TimeoutError, OSError) as exc:
        logger.error(
            "Failed to deliver alert webhook to %s: %s",
            safe_target,
            exc,
        )
        return {
            "sent": False,
            "reason": "network_error",
            "error": str(exc),
        }

    if 200 <= status_code < 300:
        logger.info("Alert webhook delivered to %s (HTTP %s).", safe_target, status_code)
        return {
            "sent": True,
            "reason": "delivered",
            "status_code": status_code,
        }

    logger.error(
        "Alert webhook %s responded with unexpected HTTP status %s.",
        safe_target,
        status_code,
    )
    return {
        "sent": False,
        "reason": "unexpected_http_status",
        "status_code": status_code,
    }


def emit_drift_alert(
    drift_summary: dict[str, Any],
    *,
    alerts_log_path: Path | str,
    webhook_url: str | None = None,
    severity: str = "warning",
) -> dict[str, Any]:
    """Build, persist, and optionally dispatch a structured drift alert."""
    payload = build_drift_alert_payload(drift_summary, severity=severity)
    written_path = write_alert_record(payload, alerts_log_path)
    webhook_result = send_webhook_alert(payload, webhook_url=webhook_url)
    return {
        "alert_logged": True,
        "alerts_path": str(written_path),
        "webhook": webhook_result,
    }

