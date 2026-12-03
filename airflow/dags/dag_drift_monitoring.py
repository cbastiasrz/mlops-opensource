from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from common.runtime_runner import (
    DEFAULT_IMAGE_TAG,
    DEFAULT_MLFLOW_TRACKING_URI,
    DEFAULT_PUSHGATEWAY_URL,
    build_mapped_container_task,
)
from src.common.catalog import load_catalog

DEFAULT_ARGS = {
    "owner": "mlops-platform",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(seconds=30),
}


def build_drift_monitoring_dag() -> DAG:
    catalog = load_catalog()
    active_models = catalog.list_models(enabled_only=True)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI)
    pushgateway_url = os.getenv("PUSHGATEWAY_URL", DEFAULT_PUSHGATEWAY_URL)
    alert_webhook_url = os.getenv("ALERT_WEBHOOK_URL", "")
    image_tag = os.getenv("MLOPS_IMAGE_TAG", DEFAULT_IMAGE_TAG)
    drift_schedule = os.getenv("DRIFT_MONITORING_CRON", "0 */6 * * *")

    dag = DAG(
        dag_id="dag_drift_monitoring",
        description="Dynamic Task Mapping multi-model Evidently drift monitoring pushing metrics to Prometheus Pushgateway.",
        default_args=DEFAULT_ARGS,
        start_date=datetime(2025, 1, 1),
        schedule=drift_schedule,
        catchup=False,
        max_active_runs=1,
        is_paused_upon_creation=False,
        tags=["mlops", "phase5", "monitoring", "drift", "evidently"],
    )

    commands = [
        [
            "python",
            "-m",
            "monitoring.evidently.drift",
            "--model-name",
            entry.model_name,
            "--pull-dvc",
            "--from-s3",
            "--log-mlflow",
        ]
        for entry in active_models
    ]

    with dag:
        build_mapped_container_task(
            task_id="evidently_drift_check",
            image=f"mlops-monitoring-evidently:{image_tag}",
            commands=commands,
            environment={
                "MLFLOW_TRACKING_URI": tracking_uri,
                "PUSHGATEWAY_URL": pushgateway_url,
                "ALERT_WEBHOOK_URL": alert_webhook_url,
                "MODEL_CATALOG_PATH": "/app/models/catalog.yaml",
            },
            include_dvc_s3=True,
            include_audit_s3=True,
            pool="cpu_training_pool",
            dag=dag,
        )

    return dag


dag = build_drift_monitoring_dag()
