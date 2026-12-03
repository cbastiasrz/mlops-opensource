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


def build_batch_inference_dag() -> DAG:
    """Portable batch inference template reading/writing Parquet under s3://inference-logs/batch-outputs/."""
    catalog = load_catalog()
    pilot = catalog.get_model("breast-cancer-classifier") or catalog.list_models(enabled_only=True)[0]
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI)

    dag = DAG(
        dag_id="dag_batch_inference",
        description="Portable batch inference template executing in an isolated runtime container over S3/MinIO Parquet.",
        default_args=DEFAULT_ARGS,
        start_date=datetime(2025, 1, 1),
        schedule=None,
        catchup=False,
        max_active_runs=1,
        is_paused_upon_creation=False,
        tags=["mlops", "phase5", "batch-inference", "template"],
    )

    with dag:
        build_container_task(
            task_id="run_batch_inference",
            image=pilot.serve_image,
            command=[
                "python",
                "-c",
                (
                    "import os; "
                    "print('Batch inference template ready for model=' "
                    "+ os.environ['BATCH_MODEL_NAME'] "
                    "+ ' output=' + os.environ['BATCH_OUTPUT_URI'])"
                ),
            ],
            environment={
                "MLFLOW_TRACKING_URI": tracking_uri,
                "BATCH_MODEL_NAME": pilot.model_name,
                "BATCH_MODEL_ALIAS": pilot.model_alias,
                "BATCH_INPUT_URI": "s3://inference-logs/model_name=breast-cancer-classifier/",
                "BATCH_OUTPUT_URI": "s3://inference-logs/batch-outputs/breast-cancer-classifier/",
            },
            include_dvc_s3=False,
            include_audit_s3=True,
            pool=pilot.training_pool,
            dag=dag,
        )

    return dag


dag = build_batch_inference_dag()
