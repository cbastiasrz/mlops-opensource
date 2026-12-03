from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import pandas as pd
from mlflow.models import infer_signature
from onnx import TensorProto, helper, numpy_helper

from src.data.prepare import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_PATH,
    DEFAULT_TARGET_COLUMN,
    extract_dataset_traceability,
)
from src.models.evaluate import evaluate_and_promote
from src.models.training_utils import (
    DEFAULT_TRACKING_URI,
    compute_binary_classification_metrics,
    ensure_training_splits,
    get_git_commit,
    resolve_model_version,
)

DEFAULT_EXPERIMENT_NAME = "phase5-breast-cancer-mlp-onnx"
DEFAULT_MODEL_NAME = "breast-cancer-mlp-onnx"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def fit_numpy_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    hidden_dim: int = 32,
    epochs: int = 400,
    learning_rate: float = 0.05,
    l2_reg: float = 1e-3,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Train a deterministic 2-layer MLP in pure NumPy with standardization stats."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    n_samples, n_features = X.shape

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    X_norm = (X - mean) / std

    rng = np.random.default_rng(random_state)
    w1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(n_features, hidden_dim))
    b1 = np.zeros((1, hidden_dim), dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, 2))
    b2 = np.zeros((1, 2), dtype=np.float64)

    y_onehot = np.zeros((n_samples, 2), dtype=np.float64)
    y_onehot[np.arange(n_samples), y] = 1.0

    # Adam optimizer for fast, smooth convergence
    m = {"w1": np.zeros_like(w1), "b1": np.zeros_like(b1), "w2": np.zeros_like(w2), "b2": np.zeros_like(b2)}
    v = {"w1": np.zeros_like(w1), "b1": np.zeros_like(b1), "w2": np.zeros_like(w2), "b2": np.zeros_like(b2)}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, epochs + 1):
        z1 = X_norm @ w1 + b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ w2 + b2
        probs = _softmax(logits)

        dlogits = (probs - y_onehot) / float(n_samples)
        grads = {
            "w2": a1.T @ dlogits + l2_reg * w2,
            "b2": np.sum(dlogits, axis=0, keepdims=True),
        }
        da1 = dlogits @ w2.T
        dz1 = da1 * (z1 > 0.0)
        grads["w1"] = X_norm.T @ dz1 + l2_reg * w1
        grads["b1"] = np.sum(dz1, axis=0, keepdims=True)

        params = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
        for key, param in params.items():
            m[key] = beta1 * m[key] + (1.0 - beta1) * grads[key]
            v[key] = beta2 * v[key] + (1.0 - beta2) * (grads[key] ** 2)
            m_hat = m[key] / (1.0 - beta1**step)
            v_hat = v[key] / (1.0 - beta2**step)
            param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "w1": w1.astype(np.float32),
        "b1": b1.reshape(-1).astype(np.float32),
        "w2": w2.astype(np.float32),
        "b2": b2.reshape(-1).astype(np.float32),
    }


def predict_numpy_mlp(weights: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    x_f32 = np.asarray(X, dtype=np.float32)
    x_norm = (x_f32 - weights["mean"]) / weights["std"]
    h = np.maximum(0.0, x_norm @ weights["w1"] + weights["b1"])
    logits = h @ weights["w2"] + weights["b2"]
    return _softmax(logits.astype(np.float64)).astype(np.float32)


def build_onnx_mlp_model(weights: dict[str, np.ndarray], n_features: int) -> onnx.ModelProto:
    """Build an ONNX graph with embedded (x - mean) / std normalization and Softmax(axis=1)."""
    input_tensor = helper.make_tensor_value_info(
        "float_input", TensorProto.FLOAT, [None, n_features]
    )
    output_tensor = helper.make_tensor_value_info(
        "probabilities", TensorProto.FLOAT, [None, 2]
    )

    initializers = [
        numpy_helper.from_array(weights["mean"], name="norm_mean"),
        numpy_helper.from_array(weights["std"], name="norm_std"),
        numpy_helper.from_array(weights["w1"], name="w1"),
        numpy_helper.from_array(weights["b1"], name="b1"),
        numpy_helper.from_array(weights["w2"], name="w2"),
        numpy_helper.from_array(weights["b2"], name="b2"),
    ]

    nodes = [
        helper.make_node("Sub", ["float_input", "norm_mean"], ["centered"]),
        helper.make_node("Div", ["centered", "norm_std"], ["normalized"]),
        helper.make_node("MatMul", ["normalized", "w1"], ["h1_lin"]),
        helper.make_node("Add", ["h1_lin", "b1"], ["h1_bias"]),
        helper.make_node("Relu", ["h1_bias"], ["h1_act"]),
        helper.make_node("MatMul", ["h1_act", "w2"], ["logits_lin"]),
        helper.make_node("Add", ["logits_lin", "b2"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="breast_cancer_mlp_normalized",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=initializers,
    )
    model_proto = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.checker.check_model(model_proto)
    return model_proto


def train_model(
    *,
    train_path: Path | str = DEFAULT_PROCESSED_DIR / "train.csv",
    test_path: Path | str = DEFAULT_PROCESSED_DIR / "test.csv",
    raw_path: Path | str = DEFAULT_RAW_PATH,
    target_column: str = DEFAULT_TARGET_COLUMN,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str = DEFAULT_MODEL_NAME,
    hidden_dim: int = 32,
    epochs: int = 400,
    learning_rate: float = 0.05,
    l2_reg: float = 1e-3,
    random_state: int = 42,
    run_name: str = "mlp-onnx-breast-cancer-pipeline",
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

    X_train_df = train_df.drop(columns=[target_column])
    y_train = train_df[target_column].to_numpy(dtype=np.int64)
    X_test_df = test_df.drop(columns=[target_column])
    y_test = test_df[target_column].to_numpy(dtype=np.int64)

    X_train_np = X_train_df.to_numpy(dtype=np.float32)
    X_test_np = X_test_df.to_numpy(dtype=np.float32)

    weights = fit_numpy_mlp(
        X_train_np,
        y_train,
        hidden_dim=hidden_dim,
        epochs=epochs,
        learning_rate=learning_rate,
        l2_reg=l2_reg,
        random_state=random_state,
    )
    onnx_model = build_onnx_mlp_model(weights, n_features=X_train_np.shape[1])

    probs_test = predict_numpy_mlp(weights, X_test_np)
    y_pred = np.argmax(probs_test, axis=1)
    metrics = compute_binary_classification_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_prob_pos=probs_test[:, 1],
    )

    trace_target = raw_file if raw_file.is_file() else train_file
    traceability = extract_dataset_traceability(trace_target)
    resolved_dvc_md5 = data_dvc_md5 or traceability["data_dvc_md5"] or "untracked"
    resolved_sha256 = traceability["data_sha256"]
    resolved_dataset_path = traceability["dataset_path"]
    resolved_git_commit = git_commit or get_git_commit()

    params = {
        "dataset": "breast_cancer",
        "model_type": "NumPyMLP_ONNX",
        "runtime_group": "runtime-dl-onnx",
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "l2_reg": l2_reg,
        "random_state": random_state,
        "embedded_normalization": "Sub+Div",
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "dataset_path": resolved_dataset_path,
        "data_sha256": resolved_sha256,
        "data_dvc_md5": resolved_dvc_md5,
        "git_commit": resolved_git_commit,
    }
    tags = {
        "runtime_group": "runtime-dl-onnx",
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

        input_example = X_train_np[:5]
        signature = infer_signature(input_example, predict_numpy_mlp(weights, input_example))

        model_info = mlflow.onnx.log_model(
            onnx_model=onnx_model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
        )

        run_id = run.info.run_id
        experiment_id = run.info.experiment_id
        artifact_uri = run.info.artifact_uri

    model_version = resolve_model_version(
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
        description="Train pure-NumPy MLP, export normalized ONNX graph, and register in MLflow."
    )
    parser.add_argument("--train-path", default=str(DEFAULT_PROCESSED_DIR / "train.csv"))
    parser.add_argument("--test-path", default=str(DEFAULT_PROCESSED_DIR / "test.csv"))
    parser.add_argument("--raw-path", default=str(DEFAULT_RAW_PATH))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--registered-model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2-reg", type=float, default=1e-3)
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
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2_reg=args.l2_reg,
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
