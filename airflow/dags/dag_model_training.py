from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from common.runtime_runner import (
    DEFAULT_MLFLOW_TRACKING_URI,
    build_container_task,
)
from src.common.catalog import load_catalog

DEFAULT_ARGS = {
    "owner": "mlops-platform",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(seconds=30),
}


def build_training_dag() -> DAG:
    catalog = load_catalog()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI)

    dag = DAG(
        dag_id="dag_model_training",
        description="Catalog-driven multi-model training and MLflow Registry promotion in isolated runtime trainers.",
        default_args=DEFAULT_ARGS,
        start_date=datetime(2025, 1, 1),
        schedule=None,
        catchup=False,
        max_active_runs=1,
        is_paused_upon_creation=False,
        tags=["mlops", "phase5", "training", "multimodel"],
    )

    with dag:
        for entry in catalog.list_models(enabled_only=True):
            task_slug = entry.model_name.replace("-", "_")
            build_container_task(
                task_id=f"train_{task_slug}",
                image=entry.train_image,
                command=[
                    "python",
                    "-m",
                    entry.train_module,
                    "--pull-dvc",
                    "--prepare-data",
                    "--promote",
                    "--registered-model-name",
                    entry.model_name,
                ],
                environment={
                    "MLFLOW_TRACKING_URI": tracking_uri,
                    "MODEL_CATALOG_PATH": "/app/models/catalog.yaml",
                },
                include_dvc_s3=True,
                include_audit_s3=False,
                pool=entry.training_pool,
                dag=dag,
            )

    return dag


dag = build_training_dag()
