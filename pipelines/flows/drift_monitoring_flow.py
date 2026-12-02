from __future__ import annotations

import argparse
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from prefect import flow, task

from monitoring.evidently.alerting import (
    build_drift_alert_payload,
    send_webhook_alert,
    write_alert_record,
)
from monitoring.evidently.drift import (
    DEFAULT_ALERTS_FILENAME,
    DEFAULT_DRIFT_SHARE_THRESHOLD,
    DEFAULT_INFERENCE_LOG_PATH,
    DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD,
    DEFAULT_MIN_CURRENT_ROWS,
    DEFAULT_REPORTS_DIR,
    DEFAULT_STATTEST_THRESHOLD,
    load_inference_logs,
    run_evidently_drift_report,
)
from src.data.prepare import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_PATH,
    clean_and_split_dataset,
    extract_dataset_traceability,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKING_URI = "http://mlflow:5000"
DEFAULT_DRIFT_EXPERIMENT_NAME = "phase4-drift-monitoring"
DEFAULT_DEPLOYMENT_NAME = "breast-cancer-drift-monitoring"
DEFAULT_TRAINING_DEPLOYMENT_NAME = "training-pipeline/breast-cancer-training"
DEFAULT_WORK_POOL = "mlops-process-pool"
DEFAULT_CRON_SCHEDULE = "0 */6 * * *"


def _build_dvc_subprocess_env() -> dict[str, str]:
    """Build an isolated subprocess env injecting AWS_* solely from DVC_S3_*."""
    access_key = os.getenv("DVC_S3_ACCESS_KEY", "").strip()
    secret_key = os.getenv("DVC_S3_SECRET_KEY", "").strip()
    if not access_key or not secret_key:
        raise RuntimeError(
            "DVC_S3_ACCESS_KEY and DVC_S3_SECRET_KEY must be set to pull DVC data."
        )

    env = os.environ.copy()
    env["AWS_ACCESS_KEY_ID"] = access_key
    env["AWS_SECRET_ACCESS_KEY"] = secret_key
    env.setdefault("AWS_EC2_METADATA_DISABLED", "true")
    return env


def _pull_raw_dataset_via_dvc(raw_file: Path, workdir: Path) -> None:
    dvc_file = Path(f"{raw_file}.dvc")
    cmd = ["dvc", "pull"]
    if dvc_file.is_file():
        cmd.append(str(dvc_file))

    proc = subprocess.run(
        cmd,
        cwd=str(workdir),
        env=_build_dvc_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"DVC pull failed (exit={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )


def _log_drift_to_mlflow(
    drift_summary: dict[str, Any],
    *,
    tracking_uri: str,
    experiment_name: str,
    stattest_threshold: float,
    drift_share_threshold: float,
    key_feature_drift_count_threshold: int,
    min_current_rows: int,
) -> dict[str, str]:
    """Log drift metrics and HTML/JSON reports to MLflow via --serve-artifacts."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    metrics = {
        "dataset_drift_detected": 1.0 if drift_summary["dataset_drift_detected"] else 0.0,
        "alert_triggered": 1.0 if drift_summary["alert_triggered"] else 0.0,
        "drifted_features_share": float(drift_summary["drifted_features_share"]),
        "drifted_features_count": float(drift_summary["drifted_features_count"]),
        "key_features_drifted_count": float(drift_summary["key_features_drifted_count"]),
        "missing_values_share": float(drift_summary["missing_values_share"]),
        "current_rows": float(drift_summary["current_rows"]),
        "reference_rows": float(drift_summary["reference_rows"]),
    }
    params = {
        "stattest_threshold": stattest_threshold,
        "drift_share_threshold": drift_share_threshold,
        "key_feature_drift_count_threshold": key_feature_drift_count_threshold,
        "min_current_rows": min_current_rows,
        "status": drift_summary["status"],
    }
    tags = {
        "drift_status": str(drift_summary["status"]),
        "key_features_drifted": ",".join(drift_summary.get("key_features_drifted", [])),
    }

    with mlflow.start_run(run_name="evidently-drift-check") as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        mlflow.log_metrics(metrics)

        html_path = drift_summary.get("report_html_path")
        if html_path and Path(html_path).is_file():
            mlflow.log_artifact(str(html_path), artifact_path="evidently_reports")

        json_path = drift_summary.get("report_json_path")
        if json_path and Path(json_path).is_file():
            mlflow.log_artifact(str(json_path), artifact_path="evidently_reports")

        return {
            "mlflow_run_id": run.info.run_id,
            "mlflow_experiment_id": run.info.experiment_id,
            "mlflow_experiment_name": experiment_name,
            "mlflow_tracking_uri": tracking_uri,
        }


def _trigger_retraining_deployment(deployment_name: str) -> dict[str, Any]:
    """Trigger the registered Prefect training deployment asynchronously."""
    from prefect.deployments import run_deployment

    try:
        flow_run = run_deployment(name=deployment_name, timeout=0)
    except Exception as exc:
        logger.error(
            "Failed to trigger retraining deployment '%s': %s",
            deployment_name,
            exc,
        )
        return {
            "retraining_triggered": False,
            "retraining_deployment": deployment_name,
            "retraining_flow_run_id": None,
            "retraining_error": str(exc),
        }

    flow_run_id = str(getattr(flow_run, "id", "")) or None
    logger.info(
        "Triggered retraining deployment '%s' (flow_run_id=%s).",
        deployment_name,
        flow_run_id,
    )
    return {
        "retraining_triggered": True,
        "retraining_deployment": deployment_name,
        "retraining_flow_run_id": flow_run_id,
    }


@task(name="load-reference-data", retries=1, retry_delay_seconds=5)
def load_reference_data_task(
    reference_path: str = str(DEFAULT_PROCESSED_DIR / "train.csv"),
    raw_path: str = str(DEFAULT_RAW_PATH),
    processed_dir: str = str(DEFAULT_PROCESSED_DIR),
    repo_root: str | None = None,
) -> dict[str, Any]:
    """Ensure the reference training split exists (via DVC + prepare if missing)."""
    workdir = Path(repo_root) if repo_root is not None else REPO_ROOT
    ref_rel = Path(reference_path)
    ref_file = ref_rel if ref_rel.is_absolute() else workdir / ref_rel

    if not ref_file.is_file():
        raw_rel = Path(raw_path)
        raw_file = raw_rel if raw_rel.is_absolute() else workdir / raw_rel
        proc_rel = Path(processed_dir)
        proc_dir = proc_rel if proc_rel.is_absolute() else workdir / proc_rel

        if not raw_file.is_file():
            logger.info(
                "Reference dataset %s and raw dataset %s missing; pulling via DVC.",
                ref_file,
                raw_file,
            )
            _pull_raw_dataset_via_dvc(raw_file, workdir)

        logger.info(
            "Reference dataset %s missing; generating splits into %s.",
            ref_file,
            proc_dir,
        )
        prepared = clean_and_split_dataset(
            raw_path=raw_file,
            processed_dir=proc_dir,
        )
        ref_file = Path(prepared["train_path"])

    traceability = extract_dataset_traceability(ref_file)
    return {
        "reference_path": str(ref_file),
        "row_count": int(traceability["row_count"]),
        "data_sha256": traceability["data_sha256"],
    }


@task(name="load-production-logs")
def load_production_logs_task(
    inference_log_path: str | None = None,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Inspect recent production inference logs written by the serving API."""
    resolved_path = Path(
        inference_log_path
        or os.getenv("INFERENCE_LOG_PATH", str(DEFAULT_INFERENCE_LOG_PATH))
    )
    frame = load_inference_logs(resolved_path, max_rows=max_rows)
    return {
        "inference_log_path": str(resolved_path),
        "exists": resolved_path.is_file(),
        "row_count": int(len(frame)),
        "max_rows": max_rows,
    }


@task(name="run-evidently-analysis")
def run_evidently_analysis_task(
    reference_path: str,
    inference_log_path: str,
    reports_dir: str | None = None,
    status_path: str | None = None,
    max_rows: int | None = None,
    stattest_threshold: float = DEFAULT_STATTEST_THRESHOLD,
    drift_share_threshold: float = DEFAULT_DRIFT_SHARE_THRESHOLD,
    key_feature_drift_count_threshold: int = DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD,
    min_current_rows: int = DEFAULT_MIN_CURRENT_ROWS,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_DRIFT_EXPERIMENT_NAME,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Run Evidently drift & data quality report and log metrics/artifacts to MLflow."""
    import pandas as pd

    resolved_reports_dir = Path(
        reports_dir
        or os.getenv("MONITORING_REPORTS_DIR", str(DEFAULT_REPORTS_DIR))
    )
    resolved_tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI
    )

    reference_df = pd.read_csv(reference_path)
    current_df = load_inference_logs(inference_log_path, max_rows=max_rows)

    summary = run_evidently_drift_report(
        reference_df,
        current_df,
        reports_dir=resolved_reports_dir,
        status_path=status_path,
        stattest_threshold=stattest_threshold,
        drift_share_threshold=drift_share_threshold,
        key_feature_drift_count_threshold=key_feature_drift_count_threshold,
        min_current_rows=min_current_rows,
    )

    if log_to_mlflow:
        mlflow_meta = _log_drift_to_mlflow(
            summary,
            tracking_uri=resolved_tracking_uri,
            experiment_name=experiment_name,
            stattest_threshold=stattest_threshold,
            drift_share_threshold=drift_share_threshold,
            key_feature_drift_count_threshold=key_feature_drift_count_threshold,
            min_current_rows=min_current_rows,
        )
        summary = {**summary, **mlflow_meta}

    return summary


@task(name="handle-drift-alert-and-retraining")
def handle_drift_alert_and_retraining_task(
    drift_summary: dict[str, Any],
    alerts_path: str | None = None,
    webhook_url: str | None = None,
    auto_trigger_retraining: bool = False,
    training_deployment_name: str = DEFAULT_TRAINING_DEPLOYMENT_NAME,
) -> dict[str, Any]:
    """Persist alert record, dispatch webhook, and optionally trigger retraining."""
    if not bool(drift_summary.get("alert_triggered", False)):
        return {
            "alert_triggered": False,
            "alert_logged": False,
            "alerts_path": None,
            "webhook": {"sent": False, "reason": "no_alert_triggered"},
            "retraining_triggered": False,
            "retraining_deployment": training_deployment_name,
            "retraining_flow_run_id": None,
        }

    is_critical = bool(drift_summary.get("dataset_drift_detected", False)) and (
        int(drift_summary.get("key_features_drifted_count", 0))
        >= DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD
    )
    severity = "critical" if is_critical else "warning"
    alert_payload = build_drift_alert_payload(drift_summary, severity=severity)

    resolved_alerts_path = (
        Path(alerts_path)
        if alerts_path is not None
        else Path(os.getenv("MONITORING_REPORTS_DIR", str(DEFAULT_REPORTS_DIR)))
        / DEFAULT_ALERTS_FILENAME
    )
    written_path = write_alert_record(alert_payload, resolved_alerts_path)
    webhook_result = send_webhook_alert(alert_payload, webhook_url=webhook_url)

    retraining_result: dict[str, Any]
    if auto_trigger_retraining:
        retraining_result = _trigger_retraining_deployment(training_deployment_name)
    else:
        retraining_result = {
            "retraining_triggered": False,
            "retraining_deployment": training_deployment_name,
            "retraining_flow_run_id": None,
        }

    return {
        "alert_triggered": True,
        "severity": severity,
        "alert_logged": True,
        "alerts_path": str(written_path),
        "webhook": webhook_result,
        **retraining_result,
    }


@flow(name="drift-monitoring-pipeline")
def drift_monitoring_pipeline_flow(
    reference_path: str = str(DEFAULT_PROCESSED_DIR / "train.csv"),
    raw_path: str = str(DEFAULT_RAW_PATH),
    processed_dir: str = str(DEFAULT_PROCESSED_DIR),
    inference_log_path: str | None = None,
    reports_dir: str | None = None,
    status_path: str | None = None,
    alerts_path: str | None = None,
    max_rows: int | None = None,
    stattest_threshold: float = DEFAULT_STATTEST_THRESHOLD,
    drift_share_threshold: float = DEFAULT_DRIFT_SHARE_THRESHOLD,
    key_feature_drift_count_threshold: int = DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD,
    min_current_rows: int = DEFAULT_MIN_CURRENT_ROWS,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_DRIFT_EXPERIMENT_NAME,
    webhook_url: str | None = None,
    auto_trigger_retraining: bool = False,
    training_deployment_name: str = DEFAULT_TRAINING_DEPLOYMENT_NAME,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Scheduled end-to-end data drift monitoring, alerting, and optional retraining flow."""
    resolved_tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI
    )
    resolved_reports_dir = reports_dir or os.getenv(
        "MONITORING_REPORTS_DIR", str(DEFAULT_REPORTS_DIR)
    )
    resolved_alerts_path = alerts_path or str(
        Path(resolved_reports_dir) / DEFAULT_ALERTS_FILENAME
    )

    reference_info = load_reference_data_task(
        reference_path=reference_path,
        raw_path=raw_path,
        processed_dir=processed_dir,
    )
    logs_info = load_production_logs_task(
        inference_log_path=inference_log_path,
        max_rows=max_rows,
    )
    drift_summary = run_evidently_analysis_task(
        reference_path=reference_info["reference_path"],
        inference_log_path=logs_info["inference_log_path"],
        reports_dir=resolved_reports_dir,
        status_path=status_path,
        max_rows=max_rows,
        stattest_threshold=stattest_threshold,
        drift_share_threshold=drift_share_threshold,
        key_feature_drift_count_threshold=key_feature_drift_count_threshold,
        min_current_rows=min_current_rows,
        tracking_uri=resolved_tracking_uri,
        experiment_name=experiment_name,
        log_to_mlflow=log_to_mlflow,
    )
    alert_result = handle_drift_alert_and_retraining_task(
        drift_summary=drift_summary,
        alerts_path=resolved_alerts_path,
        webhook_url=webhook_url,
        auto_trigger_retraining=auto_trigger_retraining,
        training_deployment_name=training_deployment_name,
    )

    return {
        "reference": reference_info,
        "production_logs": logs_info,
        "drift_analysis": drift_summary,
        "alerting": alert_result,
    }


def register_deployment(
    *,
    deployment_name: str = DEFAULT_DEPLOYMENT_NAME,
    work_pool_name: str | None = None,
    cron: str = DEFAULT_CRON_SCHEDULE,
    source_dir: Path | str | None = None,
) -> str:
    """Register the scheduled Prefect drift-monitoring deployment on the work pool."""
    resolved_pool = work_pool_name or os.getenv("PREFECT_WORK_POOL", DEFAULT_WORK_POOL)
    resolved_source = str(Path(source_dir) if source_dir is not None else REPO_ROOT)
    deployment_id = drift_monitoring_pipeline_flow.from_source(
        source=resolved_source,
        entrypoint="pipelines/flows/drift_monitoring_flow.py:drift_monitoring_pipeline_flow",
    ).deploy(
        name=deployment_name,
        work_pool_name=resolved_pool,
        cron=cron,
        tags=["phase4", "mlops", "monitoring", "drift"],
    )
    return str(deployment_id)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or register the Prefect drift monitoring pipeline flow."
    )
    parser.add_argument(
        "--register-deployment",
        action="store_true",
        help="Register the scheduled drift monitoring deployment and exit.",
    )
    parser.add_argument("--deployment-name", default=DEFAULT_DEPLOYMENT_NAME)
    parser.add_argument(
        "--work-pool",
        default=os.getenv("PREFECT_WORK_POOL", DEFAULT_WORK_POOL),
    )
    parser.add_argument(
        "--cron",
        default=os.getenv("DRIFT_MONITORING_CRON", DEFAULT_CRON_SCHEDULE),
    )
    parser.add_argument(
        "--reference-path",
        default=str(DEFAULT_PROCESSED_DIR / "train.csv"),
    )
    parser.add_argument(
        "--inference-log-path",
        default=os.getenv("INFERENCE_LOG_PATH", str(DEFAULT_INFERENCE_LOG_PATH)),
    )
    parser.add_argument(
        "--reports-dir",
        default=os.getenv("MONITORING_REPORTS_DIR", str(DEFAULT_REPORTS_DIR)),
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--stattest-threshold",
        type=float,
        default=DEFAULT_STATTEST_THRESHOLD,
    )
    parser.add_argument(
        "--drift-share-threshold",
        type=float,
        default=DEFAULT_DRIFT_SHARE_THRESHOLD,
    )
    parser.add_argument(
        "--key-feature-drift-count-threshold",
        type=int,
        default=DEFAULT_KEY_FEATURE_DRIFT_COUNT_THRESHOLD,
    )
    parser.add_argument(
        "--min-current-rows",
        type=int,
        default=DEFAULT_MIN_CURRENT_ROWS,
    )
    parser.add_argument("--experiment-name", default=DEFAULT_DRIFT_EXPERIMENT_NAME)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument(
        "--auto-trigger-retraining",
        action="store_true",
        help="Automatically trigger the Prefect training deployment when drift alerts fire.",
    )
    parser.add_argument(
        "--training-deployment-name",
        default=DEFAULT_TRAINING_DEPLOYMENT_NAME,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.register_deployment:
        deployment_id = register_deployment(
            deployment_name=args.deployment_name,
            work_pool_name=args.work_pool,
            cron=args.cron,
        )
        print(
            f"REGISTERED_DEPLOYMENT=drift-monitoring-pipeline/{args.deployment_name} "
            f"(id={deployment_id}, pool={args.work_pool}, cron={args.cron})"
        )
        return 0

    result = drift_monitoring_pipeline_flow(
        reference_path=args.reference_path,
        inference_log_path=args.inference_log_path,
        reports_dir=args.reports_dir,
        max_rows=args.max_rows,
        stattest_threshold=args.stattest_threshold,
        drift_share_threshold=args.drift_share_threshold,
        key_feature_drift_count_threshold=args.key_feature_drift_count_threshold,
        min_current_rows=args.min_current_rows,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        auto_trigger_retraining=args.auto_trigger_retraining,
        training_deployment_name=args.training_deployment_name,
    )
    drift = result["drift_analysis"]
    alerting = result["alerting"]
    print(f"DRIFT_STATUS={drift['status']}")
    print(f"DATASET_DRIFT_DETECTED={drift['dataset_drift_detected']}")
    print(f"ALERT_TRIGGERED={drift['alert_triggered']}")
    print(f"DRIFTED_FEATURES_SHARE={drift['drifted_features_share']:.4f}")
    print(f"RETRAINING_TRIGGERED={alerting['retraining_triggered']}")
    if drift.get("mlflow_run_id"):
        print(f"MLFLOW_RUN_ID={drift['mlflow_run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
