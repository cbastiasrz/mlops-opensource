from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.api.preprocessing import FEATURE_COLUMNS, FEATURE_SNAKE_TO_CANONICAL

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

KEY_DRIFT_FEATURES: tuple[str, ...] = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean concavity",
    "mean concave points",
    "worst radius",
    "worst perimeter",
    "worst area",
    "worst concave points",
)

DEFAULT_STATTEST_THRESHOLD = 0.05
DEFAULT_DRIFT_SHARE_THRESHOLD = 0.30
DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD = 3
DEFAULT_MIN_CURRENT_ROWS = 20

DEFAULT_INFERENCE_LOG_PATH = Path("/var/lib/mlops/inference_logs/predictions.jsonl")
DEFAULT_REPORTS_DIR = Path("/var/lib/mlops/monitoring_reports")
DEFAULT_STATUS_FILENAME = "latest_drift_status.json"
DEFAULT_ALERTS_FILENAME = "alerts.jsonl"

_CANONICAL_FEATURE_SET: frozenset[str] = frozenset(FEATURE_COLUMNS)


def _coerce_float_or_nan(value: Any, *, column: str, line_number: int) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        logger.warning(
            "Ignoring boolean value for feature '%s' at inference log line %d.",
            column,
            line_number,
        )
        return float("nan")
    if isinstance(value, Real):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else float("nan")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        logger.warning(
            "Ignoring non-numeric value %r for feature '%s' at inference log line %d.",
            value,
            column,
            line_number,
        )
        return float("nan")
    return numeric if math.isfinite(numeric) else float("nan")


def _extract_feature_row(
    raw_features: Mapping[str, Any],
    *,
    line_number: int,
) -> dict[str, float] | None:
    normalized: dict[str, float] = {}
    for key, value in raw_features.items():
        if not isinstance(key, str):
            continue
        if key in _CANONICAL_FEATURE_SET:
            canonical = key
        elif key in FEATURE_SNAKE_TO_CANONICAL:
            canonical = FEATURE_SNAKE_TO_CANONICAL[key]
        else:
            continue
        normalized[canonical] = _coerce_float_or_nan(
            value,
            column=canonical,
            line_number=line_number,
        )

    if not normalized:
        return None

    return {col: normalized.get(col, float("nan")) for col in FEATURE_COLUMNS}


def load_inference_logs(
    log_path: Path | str,
    *,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Read serving JSONL inference logs into a canonical feature DataFrame."""
    if max_rows is not None and max_rows <= 0:
        raise ValueError(f"max_rows must be a positive integer, got {max_rows}.")

    import pandas as pd

    path = Path(log_path)
    if not path.is_file():
        logger.info(
            "Inference log file does not exist yet at %s; returning empty DataFrame.",
            path,
        )
        return pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype="float64")

    rows: list[dict[str, Any]] = []
    has_prediction = False
    skipped_lines = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                skipped_lines += 1
                logger.warning(
                    "Skipping malformed JSON line %d in %s: %s",
                    line_number,
                    path,
                    exc,
                )
                continue

            if not isinstance(record, Mapping):
                skipped_lines += 1
                logger.warning(
                    "Skipping non-object JSON record at line %d in %s.",
                    line_number,
                    path,
                )
                continue

            raw_features = record.get("features")
            if not isinstance(raw_features, Mapping):
                skipped_lines += 1
                logger.warning(
                    "Skipping inference log line %d in %s: missing 'features' object.",
                    line_number,
                    path,
                )
                continue

            row = _extract_feature_row(raw_features, line_number=line_number)
            if row is None:
                skipped_lines += 1
                logger.warning(
                    "Skipping inference log line %d in %s: no canonical features found.",
                    line_number,
                    path,
                )
                continue

            full_row: dict[str, Any] = dict(row)
            if "prediction" in record and record["prediction"] is not None:
                pred_value = record["prediction"]
                if not isinstance(pred_value, bool) and isinstance(pred_value, Real):
                    full_row["prediction"] = int(pred_value)
                    has_prediction = True
                else:
                    logger.warning(
                        "Ignoring non-numeric prediction %r at line %d in %s.",
                        pred_value,
                        line_number,
                        path,
                    )
            rows.append(full_row)

    if skipped_lines:
        logger.warning(
            "Loaded %d valid inference records from %s (%d malformed lines skipped).",
            len(rows),
            path,
            skipped_lines,
        )

    if max_rows is not None and len(rows) > max_rows:
        rows = rows[-max_rows:]

    columns = list(FEATURE_COLUMNS)
    if has_prediction:
        columns.append("prediction")

    if not rows:
        return pd.DataFrame(columns=columns, dtype="float64")

    frame = pd.DataFrame(rows, columns=columns)
    for col in FEATURE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return frame


def evaluate_drift_decision(
    drifted_columns: list[str],
    total_columns: int,
    *,
    drift_share_threshold: float = DEFAULT_DRIFT_SHARE_THRESHOLD,
    key_features: Sequence[str] = KEY_DRIFT_FEATURES,
    key_feature_drift_count_threshold: int = DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate business alerting rules from per-column drift outcomes."""
    if total_columns < 0:
        raise ValueError(f"total_columns must be non-negative, got {total_columns}.")

    unique_drifted = list(dict.fromkeys(drifted_columns))
    drifted_features_count = len(unique_drifted)
    drifted_features_share = (
        float(drifted_features_count) / float(total_columns)
        if total_columns > 0
        else 0.0
    )

    key_feature_set = set(key_features)
    key_features_drifted = [col for col in unique_drifted if col in key_feature_set]
    key_features_drifted_count = len(key_features_drifted)

    dataset_drift_detected = (
        total_columns > 0 and drifted_features_share >= drift_share_threshold
    )
    alert_triggered = total_columns > 0 and (
        (drifted_features_share >= drift_share_threshold)
        or (key_features_drifted_count >= key_feature_drift_count_threshold)
    )

    return {
        "drifted_features_count": drifted_features_count,
        "total_features_count": total_columns,
        "drifted_features_share": drifted_features_share,
        "drifted_columns": unique_drifted,
        "key_features_drifted": key_features_drifted,
        "key_features_drifted_count": key_features_drifted_count,
        "dataset_drift_detected": bool(dataset_drift_detected),
        "alert_triggered": bool(alert_triggered),
    }


def _parse_evidently_report_dict(
    report_dict: Mapping[str, Any],
    feature_columns: Sequence[str],
) -> dict[str, Any]:
    """Extract per-column drift results and missing-value share from Evidently as_dict()."""
    drifted_column_set: set[str] = set()
    evidently_dataset_drift: bool | None = None
    missing_values_share: float | None = None

    metrics = report_dict.get("metrics", [])
    if not isinstance(metrics, list):
        metrics = []

    for entry in metrics:
        if not isinstance(entry, Mapping):
            continue
        metric_name = str(entry.get("metric", ""))
        result = entry.get("result")
        if not isinstance(result, Mapping):
            continue

        if metric_name == "DatasetDriftMetric":
            if "dataset_drift" in result:
                evidently_dataset_drift = bool(result["dataset_drift"])

        if metric_name == "DataDriftTable" or "drift_by_columns" in result:
            drift_by_columns = result.get("drift_by_columns")
            if isinstance(drift_by_columns, Mapping):
                for col_name, col_info in drift_by_columns.items():
                    if isinstance(col_info, Mapping) and bool(
                        col_info.get("drift_detected", False)
                    ):
                        drifted_column_set.add(str(col_name))
            if evidently_dataset_drift is None and "dataset_drift" in result:
                evidently_dataset_drift = bool(result["dataset_drift"])

        if metric_name == "DatasetMissingValuesMetric":
            current_info = result.get("current")
            if isinstance(current_info, Mapping):
                raw_share = current_info.get("share_of_missing_values")
                if not isinstance(raw_share, bool) and isinstance(raw_share, Real):
                    missing_values_share = float(raw_share)

        if metric_name == "DatasetSummaryMetric" and missing_values_share is None:
            current_info = result.get("current")
            if isinstance(current_info, Mapping):
                n_missing = current_info.get("number_of_missing_values")
                n_rows = current_info.get("number_of_rows")
                n_cols = current_info.get("number_of_columns")
                if (
                    isinstance(n_missing, Real)
                    and isinstance(n_rows, Real)
                    and isinstance(n_cols, Real)
                    and float(n_rows) * float(n_cols) > 0.0
                ):
                    missing_values_share = float(n_missing) / (
                        float(n_rows) * float(n_cols)
                    )

    ordered_drifted = [col for col in feature_columns if col in drifted_column_set]
    extras = sorted(drifted_column_set - set(ordered_drifted))
    ordered_drifted.extend(extras)

    return {
        "drifted_columns": ordered_drifted,
        "evidently_dataset_drift": evidently_dataset_drift,
        "missing_values_share": missing_values_share,
    }


def _write_json_atomic(payload: dict[str, Any], target_path: Path) -> Path:
    """Atomically write JSON to target_path via a same-directory temp file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
    return target_path


def _select_feature_columns(reference_df: pd.DataFrame) -> list[str]:
    canonical = [col for col in FEATURE_COLUMNS if col in reference_df.columns]
    if canonical:
        return canonical
    excluded = {"target", "prediction"}
    return [str(col) for col in reference_df.columns if str(col) not in excluded]


def run_evidently_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    reports_dir: Path | str,
    status_path: Path | str | None = None,
    stattest_threshold: float = DEFAULT_STATTEST_THRESHOLD,
    drift_share_threshold: float = DEFAULT_DRIFT_SHARE_THRESHOLD,
    key_feature_drift_count_threshold: int = DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD,
    min_current_rows: int = DEFAULT_MIN_CURRENT_ROWS,
) -> dict[str, Any]:
    """Run Evidently DataDrift + DataQuality report and atomically persist latest status."""
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    resolved_status_path = (
        Path(status_path)
        if status_path is not None
        else reports_path / DEFAULT_STATUS_FILENAME
    )

    feature_cols = _select_feature_columns(reference_df)
    if not feature_cols:
        raise ValueError("Reference DataFrame does not contain any feature columns.")

    ref_features = reference_df.loc[:, feature_cols].copy()
    cur_features = current_df.reindex(columns=feature_cols).copy()

    now = datetime.now(UTC)
    timestamp_iso = now.isoformat()
    timestamp_epoch = int(now.timestamp())

    fallback_missing_share = (
        float(cur_features.isna().sum().sum()) / float(cur_features.size)
        if cur_features.size > 0
        else 0.0
    )

    if len(cur_features) < min_current_rows:
        logger.info(
            "Skipping Evidently drift test: current_rows=%d < min_current_rows=%d.",
            len(cur_features),
            min_current_rows,
        )
        summary: dict[str, Any] = {
            "timestamp": timestamp_iso,
            "timestamp_epoch": timestamp_epoch,
            "status": "insufficient_data",
            "dataset_drift_detected": False,
            "drifted_features_share": 0.0,
            "drifted_features_count": 0,
            "total_features_count": len(feature_cols),
            "key_features_drifted_count": 0,
            "key_features_drifted": [],
            "reference_rows": int(len(ref_features)),
            "current_rows": int(len(cur_features)),
            "missing_values_share": fallback_missing_share,
            "alert_triggered": False,
            "report_html_path": None,
            "report_json_path": None,
        }
        _write_json_atomic(summary, resolved_status_path)
        return summary

    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.report import Report

    report = Report(
        metrics=[
            DataDriftPreset(
                stattest_threshold=stattest_threshold,
                drift_share=drift_share_threshold,
            ),
            DataQualityPreset(),
        ]
    )
    report.run(reference_data=ref_features, current_data=cur_features)

    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    html_path = reports_path / f"drift_report_{ts_slug}.html"
    json_path = reports_path / f"drift_report_{ts_slug}.json"

    report.save_html(str(html_path))
    report.save_json(str(json_path))
    report_dict = report.as_dict()

    parsed = _parse_evidently_report_dict(report_dict, feature_cols)
    decision = evaluate_drift_decision(
        parsed["drifted_columns"],
        len(feature_cols),
        drift_share_threshold=drift_share_threshold,
        key_features=KEY_DRIFT_FEATURES,
        key_feature_drift_count_threshold=key_feature_drift_count_threshold,
    )

    dataset_drift_detected = (
        bool(parsed["evidently_dataset_drift"])
        if parsed["evidently_dataset_drift"] is not None
        else bool(decision["dataset_drift_detected"])
    )
    missing_values_share = (
        float(parsed["missing_values_share"])
        if parsed["missing_values_share"] is not None
        else fallback_missing_share
    )
    alert_triggered = bool(decision["alert_triggered"])

    summary = {
        "timestamp": timestamp_iso,
        "timestamp_epoch": timestamp_epoch,
        "status": "drift_detected" if (alert_triggered or dataset_drift_detected) else "ok",
        "dataset_drift_detected": dataset_drift_detected,
        "drifted_features_share": float(decision["drifted_features_share"]),
        "drifted_features_count": int(decision["drifted_features_count"]),
        "total_features_count": int(decision["total_features_count"]),
        "key_features_drifted_count": int(decision["key_features_drifted_count"]),
        "key_features_drifted": list(decision["key_features_drifted"]),
        "reference_rows": int(len(ref_features)),
        "current_rows": int(len(cur_features)),
        "missing_values_share": missing_values_share,
        "alert_triggered": alert_triggered,
        "report_html_path": str(html_path),
        "report_json_path": str(json_path),
    }

    _write_json_atomic(summary, resolved_status_path)
    return summary
