from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from prefect import flow, task

from src.data.prepare import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_PATH,
    DEFAULT_TARGET_COLUMN,
    clean_and_split_dataset,
    extract_dataset_traceability,
)
from src.models.evaluate import (
    DEFAULT_PRIMARY_METRIC,
    DEFAULT_TRACKING_URI,
    evaluate_and_promote,
)
from src.models.train import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
    train_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEPLOYMENT_NAME = "breast-cancer-training"
DEFAULT_WORK_POOL = "mlops-process-pool"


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


@task(name="pull-versioned-data", retries=1, retry_delay_seconds=5)
def pull_versioned_data_task(
    raw_path: str = str(DEFAULT_RAW_PATH),
    repo_root: str | None = None,
) -> dict[str, Any]:
    """Pull versioned raw dataset from MinIO via DVC using scoped S3 credentials."""
    workdir = Path(repo_root) if repo_root is not None else REPO_ROOT
    raw_rel = Path(raw_path)
    raw_file = raw_rel if raw_rel.is_absolute() else workdir / raw_rel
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

    traceability = extract_dataset_traceability(raw_file, dvc_file)
    return {
        "raw_path": str(raw_file),
        "data_dvc_md5": traceability["data_dvc_md5"],
        "data_sha256": traceability["data_sha256"],
        "row_count": traceability["row_count"],
    }


@task(name="clean-and-validate-data")
def clean_and_validate_data_task(
    raw_path: str = str(DEFAULT_RAW_PATH),
    processed_dir: str = str(DEFAULT_PROCESSED_DIR),
    target_column: str = DEFAULT_TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Validate, clean, and split raw dataset into train/test CSVs."""
    return clean_and_split_dataset(
        raw_path=raw_path,
        processed_dir=processed_dir,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
    )


@task(name="train-and-log-model")
def train_and_log_model_task(
    train_path: str,
    test_path: str,
    raw_path: str,
    target_column: str = DEFAULT_TARGET_COLUMN,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str = DEFAULT_MODEL_NAME,
    n_estimators: int = 100,
    max_depth: int = 5,
    random_state: int = 42,
    data_dvc_md5: str | None = None,
) -> dict[str, Any]:
    """Train model on processed splits and log/register version in MLflow."""
    return train_model(
        train_path=train_path,
        test_path=test_path,
        raw_path=raw_path,
        target_column=target_column,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        registered_model_name=registered_model_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        data_dvc_md5=data_dvc_md5,
    )


@task(name="evaluate-and-promote-model")
def evaluate_and_promote_model_task(
    model_name: str,
    model_version: str | int,
    candidate_metrics: dict[str, float],
    tracking_uri: str | None = None,
    primary_metric: str = DEFAULT_PRIMARY_METRIC,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate candidate metrics against thresholds and incumbent champion."""
    return evaluate_and_promote(
        model_name=model_name,
        model_version=model_version,
        candidate_metrics=candidate_metrics,
        tracking_uri=tracking_uri,
        primary_metric=primary_metric,
        thresholds=thresholds,
    )


@flow(name="training-pipeline")
def training_pipeline_flow(
    raw_path: str = str(DEFAULT_RAW_PATH),
    processed_dir: str = str(DEFAULT_PROCESSED_DIR),
    target_column: str = DEFAULT_TARGET_COLUMN,
    test_size: float = 0.2,
    n_estimators: int = 100,
    max_depth: int = 5,
    random_state: int = 42,
    primary_metric: str = DEFAULT_PRIMARY_METRIC,
    thresholds: dict[str, float] | None = None,
    registered_model_name: str = DEFAULT_MODEL_NAME,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """End-to-end automated training and model promotion flow."""
    resolved_tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI
    )

    pulled = pull_versioned_data_task(raw_path=raw_path)
    prepared = clean_and_validate_data_task(
        raw_path=pulled["raw_path"],
        processed_dir=processed_dir,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
    )
    trained = train_and_log_model_task(
        train_path=prepared["train_path"],
        test_path=prepared["test_path"],
        raw_path=pulled["raw_path"],
        target_column=target_column,
        tracking_uri=resolved_tracking_uri,
        experiment_name=experiment_name,
        registered_model_name=registered_model_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        data_dvc_md5=pulled.get("data_dvc_md5"),
    )
    evaluated = evaluate_and_promote_model_task(
        model_name=trained["registered_model_name"],
        model_version=trained["model_version"],
        candidate_metrics=trained["metrics"],
        tracking_uri=resolved_tracking_uri,
        primary_metric=primary_metric,
        thresholds=thresholds,
    )

    return {
        "data": pulled,
        "prepared": {
            "train_path": prepared["train_path"],
            "test_path": prepared["test_path"],
            "train_rows": prepared["train_rows"],
            "test_rows": prepared["test_rows"],
        },
        "training": trained,
        "evaluation": evaluated,
    }


def register_deployment(
    *,
    deployment_name: str = DEFAULT_DEPLOYMENT_NAME,
    work_pool_name: str | None = None,
    source_dir: Path | str | None = None,
) -> str:
    """Register the Prefect deployment on the configured process work pool."""
    resolved_pool = work_pool_name or os.getenv("PREFECT_WORK_POOL", DEFAULT_WORK_POOL)
    resolved_source = str(Path(source_dir) if source_dir is not None else REPO_ROOT)
    deployment_id = training_pipeline_flow.from_source(
        source=resolved_source,
        entrypoint="pipelines/flows/training_flow.py:training_pipeline_flow",
    ).deploy(
        name=deployment_name,
        work_pool_name=resolved_pool,
        tags=["phase2", "mlops", "training"],
    )
    return str(deployment_id)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or register the Prefect training pipeline flow."
    )
    parser.add_argument(
        "--register-deployment",
        action="store_true",
        help="Register the flow deployment in PREFECT_WORK_POOL and exit.",
    )
    parser.add_argument("--deployment-name", default=DEFAULT_DEPLOYMENT_NAME)
    parser.add_argument(
        "--work-pool",
        default=os.getenv("PREFECT_WORK_POOL", DEFAULT_WORK_POOL),
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--primary-metric", default=DEFAULT_PRIMARY_METRIC)
    parser.add_argument("--thresholds-json", default=None)
    parser.add_argument("--registered-model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.register_deployment:
        deployment_id = register_deployment(
            deployment_name=args.deployment_name,
            work_pool_name=args.work_pool,
        )
        print(
            f"REGISTERED_DEPLOYMENT=training-pipeline/{args.deployment_name} "
            f"(id={deployment_id}, pool={args.work_pool})"
        )
        return 0

    thresholds = (
        json.loads(args.thresholds_json) if args.thresholds_json is not None else None
    )
    result = training_pipeline_flow(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
        primary_metric=args.primary_metric,
        thresholds=thresholds,
        registered_model_name=args.registered_model_name,
        experiment_name=args.experiment_name,
    )
    print(f"RUN_ID={result['training']['run_id']}")
    print(f"MODEL_VERSION={result['training']['model_version']}")
    print(f"PROMOTION_DECISION={result['evaluation']['promotion_decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
