from __future__ import annotations

import argparse
import os
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

DEFAULT_EXPERIMENT_NAME = "phase1-baseline-classification"
DEFAULT_TRACKING_URI = "http://mlflow:5000"
DEFAULT_MODEL_NAME = "baseline-breast-cancer-rf"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 baseline classification experiment and log to MLflow."
    )
    parser.add_argument(
        "--experiment-name",
        default=DEFAULT_EXPERIMENT_NAME,
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        help="MLflow tracking server URI.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in RandomForestClassifier.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Maximum depth of trees in RandomForestClassifier.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--registered-model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model name in MLflow Model Registry.",
    )
    return parser.parse_args(argv)


def run_training(
    *,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    n_estimators: int = 100,
    max_depth: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    registered_model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    resolved_tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI
    )

    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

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
    params = {
        "dataset": "breast_cancer",
        "model_type": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "test_size": test_size,
        "random_state": random_state,
    }

    mlflow.set_tracking_uri(resolved_tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="rf-breast-cancer-baseline") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, model.predict(X_train))
        input_example = X_train.iloc[:5]

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
        )

        run_id = run.info.run_id
        experiment_id = run.info.experiment_id
        artifact_uri = run.info.artifact_uri

    return {
        "tracking_uri": resolved_tracking_uri,
        "experiment_name": experiment_name,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "artifact_uri": artifact_uri,
        "params": params,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_training(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        test_size=args.test_size,
        random_state=args.random_state,
        registered_model_name=args.registered_model_name,
    )

    print("=== MLflow Phase 1 Baseline Training Summary ===")
    print(f"TRACKING_URI={result['tracking_uri']}")
    print(f"EXPERIMENT_NAME={result['experiment_name']}")
    print(f"EXPERIMENT_ID={result['experiment_id']}")
    print(f"RUN_ID={result['run_id']}")
    print(f"ARTIFACT_URI={result['artifact_uri']}")
    for metric_name, metric_value in result["metrics"].items():
        print(f"METRIC_{metric_name}={metric_value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
