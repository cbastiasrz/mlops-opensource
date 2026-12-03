from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.common.preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_SNAKE_TO_CANONICAL,
    build_snake_to_canonical_map,
)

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
DEFAULT_REPORTS_DIR = Path("/tmp/monitoring_reports")
DEFAULT_STATUS_FILENAME = "latest_drift_status.json"
DEFAULT_ALERTS_FILENAME = "alerts.jsonl"
DEFAULT_PUSHGATEWAY_URL = "http://pushgateway:9091"
DEFAULT_DRIFT_EXPERIMENT = "phase5-drift-monitoring"


def _coerce_float_or_nan(value: Any, *, column: str, line_number: int) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        logger.warning(
            "Ignoring boolean value for feature '%s' at inference record %d.",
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
            "Ignoring non-numeric value %r for feature '%s' at inference record %d.",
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
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> dict[str, float] | None:
    ordered_cols = tuple(feature_columns)
    canonical_set = frozenset(ordered_cols)
    snake_map = (
        FEATURE_SNAKE_TO_CANONICAL
        if ordered_cols == FEATURE_COLUMNS
        else build_snake_to_canonical_map(ordered_cols)
    )

    normalized: dict[str, float] = {}
    for key, value in raw_features.items():
        if not isinstance(key, str):
            continue
        if key in canonical_set:
            canonical = key
        elif key in snake_map:
            canonical = snake_map[key]
        else:
            continue
        normalized[canonical] = _coerce_float_or_nan(
            value,
            column=canonical,
            line_number=line_number,
        )

    if not normalized:
        return None

    return {col: normalized.get(col, float("nan")) for col in ordered_cols}


def _records_to_feature_dataframe(
    rows: list[dict[str, Any]],
    *,
    feature_columns: Sequence[str],
    has_prediction: bool,
    max_rows: int | None,
) -> pd.DataFrame:
    import pandas as pd

    if max_rows is not None and len(rows) > max_rows:
        rows = rows[-max_rows:]

    columns = list(feature_columns)
    if has_prediction:
        columns.append("prediction")

    if not rows:
        return pd.DataFrame(columns=columns, dtype="float64")

    frame = pd.DataFrame(rows, columns=columns)
    for col in feature_columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return frame


def load_inference_logs(
    log_path: Path | str,
    *,
    max_rows: int | None = None,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Read legacy JSONL inference logs into a canonical feature DataFrame."""
    if max_rows is not None and max_rows <= 0:
        raise ValueError(f"max_rows must be a positive integer, got {max_rows}.")

    import pandas as pd

    path = Path(log_path)
    if not path.is_file():
        logger.info(
            "Inference log file does not exist yet at %s; returning empty DataFrame.",
            path,
        )
        return pd.DataFrame(columns=list(feature_columns), dtype="float64")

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
                continue

            raw_features = record.get("features")
            if not isinstance(raw_features, Mapping):
                skipped_lines += 1
                continue

            row = _extract_feature_row(
                raw_features,
                line_number=line_number,
                feature_columns=feature_columns,
            )
            if row is None:
                skipped_lines += 1
                continue

            full_row: dict[str, Any] = dict(row)
            if "prediction" in record and record["prediction"] is not None:
                pred_value = record["prediction"]
                if not isinstance(pred_value, bool) and isinstance(pred_value, Real):
                    full_row["prediction"] = int(pred_value)
                    has_prediction = True
            rows.append(full_row)

    if skipped_lines:
        logger.warning(
            "Loaded %d valid inference records from %s (%d malformed lines skipped).",
            len(rows),
            path,
            skipped_lines,
        )

    return _records_to_feature_dataframe(
        rows,
        feature_columns=feature_columns,
        has_prediction=has_prediction,
        max_rows=max_rows,
    )


def _decode_parquet_tables_to_df(
    tables: list[Any],
    *,
    feature_columns: Sequence[str],
    max_rows: int | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    has_prediction = False
    record_idx = 0

    for table in tables:
        pydict = table.to_pydict()
        features_col = pydict.get("features_json") or []
        preds_col = pydict.get("prediction") or [None] * len(features_col)
        for raw_json, pred_val in zip(features_col, preds_col, strict=False):
            record_idx += 1
            if not isinstance(raw_json, str):
                continue
            try:
                parsed_features = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed_features, Mapping):
                continue
            row = _extract_feature_row(
                parsed_features,
                line_number=record_idx,
                feature_columns=feature_columns,
            )
            if row is None:
                continue
            full_row: dict[str, Any] = dict(row)
            if pred_val is not None and not isinstance(pred_val, bool):
                full_row["prediction"] = int(pred_val)
                has_prediction = True
            rows.append(full_row)

    return _records_to_feature_dataframe(
        rows,
        feature_columns=feature_columns,
        has_prediction=has_prediction,
        max_rows=max_rows,
    )


def load_parquet_inference_logs_local(
    root_dir: Path | str,
    *,
    model_name: str,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Read partitioned Parquet audit files for model_name from a local directory."""
    import pandas as pd
    import pyarrow.parquet as pq

    base = Path(root_dir)
    model_dir = base / f"model_name={model_name}"
    search_root = model_dir if model_dir.is_dir() else base
    parquet_files = sorted(search_root.rglob("*.parquet"))
    if not parquet_files:
        return pd.DataFrame(columns=list(feature_columns), dtype="float64")

    tables = [pq.ParquetFile(path).read() for path in parquet_files]
    return _decode_parquet_tables_to_df(
        tables,
        feature_columns=feature_columns,
        max_rows=max_rows,
    )


def load_parquet_inference_logs_s3(
    *,
    model_name: str,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    bucket: str = "inference-logs",
    endpoint_url: str = "http://minio:9000",
    access_key: str = "",
    secret_key: str = "",
    region_name: str = "us-east-1",
    max_rows: int | None = None,
    s3_client: Any | None = None,
) -> pd.DataFrame:
    """Read partitioned Parquet audit files for model_name from MinIO/S3 using explicit AUDIT_S3 creds."""
    import pandas as pd
    import pyarrow.parquet as pq

    if s3_client is None:
        import boto3
        from botocore.config import Config

        s3_client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region_name,
            config=Config(s3={"addressing_style": "path"}),
        )

    prefix = f"model_name={model_name}/"
    keys: list[str] = []
    continuation: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        response = s3_client.list_objects_v2(**kwargs)
        for obj in response.get("Contents", []):
            key = str(obj.get("Key", ""))
            if key.endswith(".parquet"):
                keys.append(key)
        if not response.get("IsTruncated"):
            break
        continuation = response.get("NextContinuationToken")

    if not keys:
        return pd.DataFrame(columns=list(feature_columns), dtype="float64")

    keys.sort()
    tables: list[Any] = []
    for key in keys:
        body = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
        tables.append(pq.ParquetFile(io.BytesIO(body)).read())

    return _decode_parquet_tables_to_df(
        tables,
        feature_columns=feature_columns,
        max_rows=max_rows,
    )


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


def _select_feature_columns(
    reference_df: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> list[str]:
    canonical = [col for col in feature_columns if col in reference_df.columns]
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
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    key_features: Sequence[str] = KEY_DRIFT_FEATURES,
    model_name: str = "breast-cancer-classifier",
    runtime_group: str = "runtime-ml-sklearn",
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

    feature_cols = _select_feature_columns(reference_df, feature_columns=feature_columns)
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
            "Skipping Evidently drift test for '%s': current_rows=%d < min_current_rows=%d.",
            model_name,
            len(cur_features),
            min_current_rows,
        )
        summary: dict[str, Any] = {
            "model_name": model_name,
            "runtime_group": runtime_group,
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
    html_path = reports_path / f"drift_{model_name}_{ts_slug}.html"
    json_path = reports_path / f"drift_{model_name}_{ts_slug}.json"

    report.save_html(str(html_path))
    report.save_json(str(json_path))
    report_dict = report.as_dict()

    parsed = _parse_evidently_report_dict(report_dict, feature_cols)
    decision = evaluate_drift_decision(
        parsed["drifted_columns"],
        len(feature_cols),
        drift_share_threshold=drift_share_threshold,
        key_features=key_features,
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
        "model_name": model_name,
        "runtime_group": runtime_group,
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


def push_drift_metrics_to_pushgateway(
    *,
    pushgateway_url: str,
    model_name: str,
    runtime_group: str,
    summary: Mapping[str, Any],
    job: str = "evidently_drift",
    push_fn: Callable[..., Any] | None = None,
) -> dict[str, float]:
    """Push per-model drift gauges to Prometheus Pushgateway using grouping_key."""
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()
    drift_flag = 1.0 if (summary.get("dataset_drift_detected") or summary.get("alert_triggered")) else 0.0
    drift_share = float(summary.get("drifted_features_share", 0.0))
    drifted_count = float(summary.get("drifted_features_count", 0.0))
    key_drifted_count = float(summary.get("key_features_drifted_count", 0.0))
    last_run_ts = float(summary.get("timestamp_epoch", int(datetime.now(UTC).timestamp())))

    # Grouping keys supply model_name and runtime_group without duplicating labels on gauges
    Gauge(
        "mlops_data_drift_detected",
        "Whether significant data drift was detected in the latest Evidently run (1=yes, 0=no).",
        registry=registry,
    ).set(drift_flag)
    Gauge(
        "mlops_data_drift_share",
        "Fraction of monitored features exhibiting data drift.",
        registry=registry,
    ).set(drift_share)
    Gauge(
        "mlops_drifted_features_count",
        "Number of features exhibiting data drift.",
        registry=registry,
    ).set(drifted_count)
    Gauge(
        "mlops_key_features_drifted_count",
        "Number of key domain features exhibiting data drift.",
        registry=registry,
    ).set(key_drifted_count)
    Gauge(
        "mlops_drift_last_run_timestamp_seconds",
        "Unix timestamp of the latest Evidently drift monitoring run.",
        registry=registry,
    ).set(last_run_ts)

    sender = push_fn or push_to_gateway
    sender(
        pushgateway_url,
        job=job,
        registry=registry,
        grouping_key={
            "model_name": model_name,
            "runtime_group": runtime_group,
        },
    )
    return {
        "mlops_data_drift_detected": drift_flag,
        "mlops_data_drift_share": drift_share,
        "mlops_drifted_features_count": drifted_count,
        "mlops_key_features_drifted_count": key_drifted_count,
        "mlops_drift_last_run_timestamp_seconds": last_run_ts,
    }


def log_drift_report_to_mlflow(
    *,
    tracking_uri: str,
    experiment_name: str,
    model_name: str,
    runtime_group: str,
    summary: Mapping[str, Any],
) -> str:
    """Log Evidently HTML/JSON artifacts and summary metrics to MLflow via --serve-artifacts."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=f"drift-{model_name}") as run:
        mlflow.set_tags(
            {
                "model_name": model_name,
                "runtime_group": runtime_group,
                "drift_status": str(summary.get("status", "unknown")),
            }
        )
        mlflow.log_metrics(
            {
                "dataset_drift_detected": 1.0 if summary.get("dataset_drift_detected") else 0.0,
                "alert_triggered": 1.0 if summary.get("alert_triggered") else 0.0,
                "drifted_features_share": float(summary.get("drifted_features_share", 0.0)),
                "drifted_features_count": float(summary.get("drifted_features_count", 0.0)),
                "key_features_drifted_count": float(summary.get("key_features_drifted_count", 0.0)),
                "current_rows": float(summary.get("current_rows", 0.0)),
                "reference_rows": float(summary.get("reference_rows", 0.0)),
            }
        )
        html_path = summary.get("report_html_path")
        json_path = summary.get("report_json_path")
        if html_path and Path(str(html_path)).is_file():
            mlflow.log_artifact(str(html_path), artifact_path="evidently_reports")
        if json_path and Path(str(json_path)).is_file():
            mlflow.log_artifact(str(json_path), artifact_path="evidently_reports")
        return str(run.info.run_id)


def _pull_reference_data_isolated(raw_path: Path, processed_dir: Path) -> Path:
    """Run dvc pull with DVC_S3_* isolated to subprocess, then prepare splits."""
    from src.data.prepare import clean_and_split_dataset

    env = dict(os.environ)
    # Explicitly strip AUDIT_S3 and global AWS vars before injecting DVC_S3 into dvc subprocess
    env.pop("AWS_ACCESS_KEY_ID", None)
    env.pop("AWS_SECRET_ACCESS_KEY", None)
    dvc_key = env.get("DVC_S3_ACCESS_KEY", "").strip()
    dvc_secret = env.get("DVC_S3_SECRET_KEY", "").strip()
    if dvc_key and dvc_secret:
        env["AWS_ACCESS_KEY_ID"] = dvc_key
        env["AWS_SECRET_ACCESS_KEY"] = dvc_secret

    dvc_endpoint = env.get("DVC_S3_ENDPOINT_URL", "").strip()
    if dvc_endpoint:
        subprocess.run(
            ["dvc", "remote", "modify", "--local", "minio", "endpointurl", dvc_endpoint],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

    dvc_target = f"{raw_path}.dvc"
    cmd = ["dvc", "pull", dvc_target] if Path(dvc_target).is_file() else ["dvc", "pull"]
    proc = subprocess.run(cmd, env=env, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"dvc pull failed for reference dataset: {proc.stderr.strip() or proc.stdout.strip()}"
        )

    clean_and_split_dataset(raw_path=raw_path, processed_dir=processed_dir)
    return processed_dir / "train.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-model Evidently drift monitoring on partitioned Parquet inference logs."
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--catalog-path", default=os.getenv("MODEL_CATALOG_PATH", "models/catalog.yaml"))
    parser.add_argument("--reference-path", default="data/processed/train.csv")
    parser.add_argument("--raw-path", default="data/raw/breast_cancer.csv")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--pull-dvc", action="store_true")
    parser.add_argument("--parquet-dir", default=None, help="Local Parquet root dir (overrides S3).")
    parser.add_argument("--from-s3", action="store_true", help="Read Parquet logs from MinIO/S3.")
    parser.add_argument("--s3-bucket", default=os.getenv("MINIO_AUDIT_BUCKET", "inference-logs"))
    parser.add_argument(
        "--s3-endpoint-url",
        default=os.getenv("AUDIT_S3_ENDPOINT_URL", "http://minio:9000"),
    )
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument(
        "--pushgateway-url",
        default=os.getenv("PUSHGATEWAY_URL", DEFAULT_PUSHGATEWAY_URL),
    )
    parser.add_argument("--skip-pushgateway", action="store_true")
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
    )
    parser.add_argument("--experiment-name", default=DEFAULT_DRIFT_EXPERIMENT)
    parser.add_argument("--max-rows", type=int, default=5000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    from monitoring.evidently.alerting import emit_drift_alert
    from src.common.catalog import load_catalog

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = parse_args(argv)

    catalog = load_catalog(args.catalog_path)
    entry = catalog.get_model(args.model_name)
    if entry is None:
        raise SystemExit(f"Model '{args.model_name}' not found in catalog '{args.catalog_path}'.")

    reference_path = Path(args.reference_path)
    if args.pull_dvc or not reference_path.is_file():
        reference_path = _pull_reference_data_isolated(
            Path(args.raw_path),
            Path(args.processed_dir),
        )
    reference_df = pd.read_csv(reference_path)

    if args.parquet_dir:
        current_df = load_parquet_inference_logs_local(
            args.parquet_dir,
            model_name=entry.model_name,
            feature_columns=entry.feature_columns,
            max_rows=args.max_rows,
        )
    elif args.from_s3 or os.getenv("AUDIT_S3_ACCESS_KEY"):
        current_df = load_parquet_inference_logs_s3(
            model_name=entry.model_name,
            feature_columns=entry.feature_columns,
            bucket=args.s3_bucket,
            endpoint_url=args.s3_endpoint_url,
            access_key=os.getenv("AUDIT_S3_ACCESS_KEY", ""),
            secret_key=os.getenv("AUDIT_S3_SECRET_KEY", ""),
            max_rows=args.max_rows,
        )
    else:
        current_df = load_inference_logs(
            DEFAULT_INFERENCE_LOG_PATH,
            max_rows=args.max_rows,
            feature_columns=entry.feature_columns,
        )

    thresholds = entry.drift_thresholds
    summary = run_evidently_drift_report(
        reference_df,
        current_df,
        reports_dir=args.reports_dir,
        status_path=Path(args.reports_dir) / f"latest_drift_status_{entry.model_name}.json",
        feature_columns=entry.feature_columns,
        key_features=entry.drift_features or KEY_DRIFT_FEATURES,
        model_name=entry.model_name,
        runtime_group=entry.runtime_group,
        stattest_threshold=thresholds.stattest_threshold,
        drift_share_threshold=thresholds.drift_share_threshold,
        key_feature_drift_count_threshold=thresholds.key_feature_drift_count_threshold,
        min_current_rows=thresholds.min_current_rows,
    )

    if summary.get("alert_triggered") or summary.get("dataset_drift_detected"):
        emit_drift_alert(
            summary,
            alerts_log_path=Path(args.reports_dir) / DEFAULT_ALERTS_FILENAME,
            webhook_url=os.getenv("ALERT_WEBHOOK_URL", "") or None,
        )

    if args.log_mlflow:
        run_id = log_drift_report_to_mlflow(
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
            model_name=entry.model_name,
            runtime_group=entry.runtime_group,
            summary=summary,
        )
        print(f"MLFLOW_RUN_ID={run_id}")

    if not args.skip_pushgateway and args.pushgateway_url:
        push_drift_metrics_to_pushgateway(
            pushgateway_url=args.pushgateway_url,
            model_name=entry.model_name,
            runtime_group=entry.runtime_group,
            summary=summary,
        )

    print(f"MODEL_NAME={entry.model_name}")
    print(f"RUNTIME_GROUP={entry.runtime_group}")
    print(f"DRIFT_STATUS={summary['status']}")
    print(f"CURRENT_ROWS={summary['current_rows']}")
    print(f"DRIFT_SHARE={summary['drifted_features_share']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
