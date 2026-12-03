from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from src.data.prepare import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_PATH,
    DEFAULT_TARGET_COLUMN,
    clean_and_split_dataset,
)

DEFAULT_TRACKING_URI = "http://mlflow:5000"


def get_git_commit(repo_root: Path | str | None = None) -> str:
    """Resolve git commit from GIT_COMMIT env var (for ephemeral images) or git rev-parse."""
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


def run_dvc_pull(
    *,
    targets: list[str] | None = None,
    cwd: Path | str | None = None,
) -> None:
    """Run ``dvc pull`` with isolated DVC_S3_* credentials in the subprocess only."""
    env = dict(os.environ)
    dvc_access = env.get("DVC_S3_ACCESS_KEY", "").strip()
    dvc_secret = env.get("DVC_S3_SECRET_KEY", "").strip()
    if dvc_access and dvc_secret:
        env["AWS_ACCESS_KEY_ID"] = dvc_access
        env["AWS_SECRET_ACCESS_KEY"] = dvc_secret

    cmd = ["dvc", "pull"]
    if targets:
        cmd.extend(targets)

    dvc_endpoint = env.get("DVC_S3_ENDPOINT_URL", "").strip()
    if dvc_endpoint:
        subprocess.run(
            ["dvc", "remote", "modify", "--local", "minio", "endpointurl", dvc_endpoint],
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"dvc pull failed (exit={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )


def ensure_training_splits(
    *,
    raw_path: Path | str = DEFAULT_RAW_PATH,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    target_column: str = DEFAULT_TARGET_COLUMN,
    pull_dvc: bool = False,
    prepare_data: bool = False,
) -> tuple[Path, Path]:
    """Optionally pull raw data via DVC and materialize train/test splits."""
    raw_file = Path(raw_path)
    proc_dir = Path(processed_dir)
    train_file = proc_dir / "train.csv"
    test_file = proc_dir / "test.csv"

    if pull_dvc:
        dvc_target = f"{raw_file}.dvc"
        targets = [dvc_target] if Path(dvc_target).is_file() else None
        run_dvc_pull(targets=targets)

    if prepare_data or not (train_file.is_file() and test_file.is_file()):
        clean_and_split_dataset(
            raw_path=raw_file,
            processed_dir=proc_dir,
            target_column=target_column,
        )

    return train_file, test_file


def resolve_model_version(
    model_info: Any,
    *,
    tracking_uri: str,
    registered_model_name: str,
    run_id: str,
) -> str | None:
    from mlflow.tracking import MlflowClient

    version = getattr(model_info, "registered_model_version", None)
    if version is not None:
        return str(version)

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{registered_model_name}'")
    for mv in versions:
        if getattr(mv, "run_id", None) == run_id:
            return str(mv.version)
    return None


def compute_binary_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_prob_pos: Any,
) -> dict[str, float]:
    """Pure-NumPy accuracy, f1_macro, and roc_auc (tie-aware) for runtimes without sklearn."""
    import numpy as np

    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    scores = np.asarray(y_prob_pos, dtype=np.float64).ravel()

    if yt.size == 0:
        raise ValueError("y_true must not be empty.")

    accuracy = float(np.mean(yt == yp))

    f1_scores: list[float] = []
    for cls in (0, 1):
        tp = float(np.sum((yt == cls) & (yp == cls)))
        fp = float(np.sum((yt != cls) & (yp == cls)))
        fn = float(np.sum((yt == cls) & (yp != cls)))
        denom = 2.0 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    f1_macro = float(sum(f1_scores) / len(f1_scores))

    pos_total = float(np.sum(yt == 1))
    neg_total = float(np.sum(yt == 0))
    if pos_total == 0.0 or neg_total == 0.0:
        roc_auc = 0.0
    else:
        order = np.argsort(-scores, kind="mergesort")
        y_sorted = yt[order]
        s_sorted = scores[order]

        distinct_indices = np.where(np.diff(s_sorted) != 0)[0]
        threshold_indices = np.concatenate([distinct_indices, np.array([yt.size - 1])])

        tps = np.cumsum(y_sorted == 1)[threshold_indices].astype(np.float64)
        fps = np.cumsum(y_sorted == 0)[threshold_indices].astype(np.float64)

        tpr = np.concatenate([[0.0], tps / pos_total])
        fpr = np.concatenate([[0.0], fps / neg_total])

        roc_auc = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "roc_auc": roc_auc,
    }
