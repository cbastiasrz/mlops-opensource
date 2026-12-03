from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.data.prepare import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_PATH,
    DEFAULT_TARGET_COLUMN,
    extract_dataset_traceability,
)
from src.models.evaluate import evaluate_and_promote
from src.models.training_utils import ensure_training_splits

DEFAULT_EXPERIMENT_NAME = "phase2-breast-cancer-pipeline"
DEFAULT_TRACKING_URI = "http://mlflow:5000"
DEFAULT_MODEL_NAME = "breast-cancer-classifier"


def get_git_commit(repo_root: Path | str | None = None) -> str:
    env_commit = os.getenv("GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    cwd = str(repo_root) if repo_root is not None else None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            if commit:
                return commit
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _resolve_model_version(
    model_info: Any,
    *,
    tracking_uri: str,
    registered_model_name: str,
    run_id: str,
) -> str | None:
    version = getattr(model_info, "registered_model_version", None)
    if version is not None:
        return str(version)

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{registered_model_name}'")
    for mv in versions:
        if getattr(mv, "run_id", None) == run_id:
            return str(mv.version)
    return None


def train_model(
    *,
    train_path: Path | str = DEFAULT_PROCESSED_DIR / "train.csv",
    test_path: Path | str = DEFAULT_PROCESSED_DIR / "test.csv",
    raw_path: Path | str = DEFAULT_RAW_PATH,
    target_column: str = DEFAULT_TARGET_COLUMN,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str = DEFAULT_MODEL_NAME,
    n_estimators: int = 100,
    max_depth: int = 5,
    random_state: int = 42,
    run_name: str = "rf-breast-cancer-pipeline",
    data_dvc_md5: str | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    resolved_tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI
    )
    train_file = Path(train_path)
    test_file = Path(test_path)
    raw_file = Path(raw_path)

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    trace_target = raw_file if raw_file.is_file() else train_file
    traceability = extract_dataset_traceability(trace_target)
    resolved_dvc_md5 = data_dvc_md5 or traceability["data_dvc_md5"] or "untracked"
    resolved_sha256 = traceability["data_sha256"]
    resolved_dataset_path = traceability["dataset_path"]
    resolved_git_commit = git_commit or get_git_commit()

    params = {
        "dataset": "breast_cancer",
        "model_type": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_state": random_state,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "dataset_path": resolved_dataset_path,
        "data_sha256": resolved_sha256,
        "data_dvc_md5": resolved_dvc_md5,
        "git_commit": resolved_git_commit,
    }
    tags = {
        "dataset_path": resolved_dataset_path,
        "data_sha256": resolved_sha256,
        "data_dvc_md5": resolved_dvc_md5,
        "git_commit": resolved_git_commit,
    }

    mlflow.set_tracking_uri(resolved_tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, model.predict(X_train))
        input_example = X_train.iloc[:5]

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
        )

        run_id = run.info.run_id
        experiment_id = run.info.experiment_id
        artifact_uri = run.info.artifact_uri

    model_version = _resolve_model_version(
        model_info,
        tracking_uri=resolved_tracking_uri,
        registered_model_name=registered_model_name,
        run_id=run_id,
    )

    return {
        "tracking_uri": resolved_tracking_uri,
        "experiment_name": experiment_name,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "artifact_uri": artifact_uri,
        "registered_model_name": registered_model_name,
        "model_version": model_version,
        "params": params,
        "tags": tags,
        "metrics": metrics,
        "dataset_traceability": traceability,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train model on processed splits and register in MLflow."
    )
    parser.add_argument(
        "--train-path", default=str(DEFAULT_PROCESSED_DIR / "train.csv")
    )
    parser.add_argument(
        "--test-path", default=str(DEFAULT_PROCESSED_DIR / "test.csv")
    )
    parser.add_argument("--raw-path", default=str(DEFAULT_RAW_PATH))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--registered-model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--pull-dvc", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--promote", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_path: Path | str = args.train_path
    test_path: Path | str = args.test_path
    if args.pull_dvc or args.prepare_data:
        train_path, test_path = ensure_training_splits(
            raw_path=args.raw_path,
            processed_dir=args.processed_dir,
            target_column=args.target_column,
            pull_dvc=args.pull_dvc,
            prepare_data=args.prepare_data,
        )
    result = train_model(
        train_path=train_path,
        test_path=test_path,
        raw_path=args.raw_path,
        target_column=args.target_column,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        registered_model_name=args.registered_model_name,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )
    print(f"RUN_ID={result['run_id']}")
    print(f"MODEL_NAME={result['registered_model_name']}")
    print(f"MODEL_VERSION={result['model_version']}")
    for metric_name, metric_value in result["metrics"].items():
        print(f"METRIC_{metric_name}={metric_value:.4f}")
    if args.promote and result["model_version"] is not None:
        promotion = evaluate_and_promote(
            model_name=result["registered_model_name"],
            model_version=result["model_version"],
            candidate_metrics=result["metrics"],
            tracking_uri=result["tracking_uri"],
        )
        print(f"PROMOTION_DECISION={promotion['promotion_decision']}")
        print(f"PROMOTED_TO_CHAMPION={promotion['promoted_to_champion']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
