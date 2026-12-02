from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_RAW_PATH = Path("data/raw/breast_cancer.csv")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_TARGET_COLUMN = "target"
MIN_ROW_COUNT = 100
MIN_CLASS_RATIO = 0.10


class DataValidationError(ValueError):
    """Raised when dataset fails schema, completeness, size, or balance checks."""


def compute_file_sha256(file_path: Path | str) -> str:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_dvc_md5(dvc_file_path: Path | str) -> str | None:
    path = Path(dvc_file_path)
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^\s*-?\s*md5:\s*([0-9a-fA-F]+)\s*$", text)
    if match:
        return match.group(1).lower()
    return None


def extract_dataset_traceability(
    dataset_path: Path | str,
    dvc_file_path: Path | str | None = None,
) -> dict[str, Any]:
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    resolved_dvc_path = (
        Path(dvc_file_path) if dvc_file_path is not None else Path(f"{path}.dvc")
    )
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise DataValidationError(f"Dataset file is empty: {path}") from exc
        row_count = sum(1 for _ in reader)

    return {
        "dataset_path": str(path),
        "data_sha256": compute_file_sha256(path),
        "data_dvc_md5": parse_dvc_md5(resolved_dvc_path),
        "dvc_file_path": str(resolved_dvc_path) if resolved_dvc_path.is_file() else None,
        "row_count": row_count,
        "column_count": len(headers),
        "columns": headers,
    }


def export_raw_dataset(output_path: Path | str = DEFAULT_RAW_PATH) -> Path:
    from sklearn.datasets import load_breast_cancer

    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.data.copy()
    frame[DEFAULT_TARGET_COLUMN] = dataset.target

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, lineterminator="\n")
    return out_path


def validate_dataset_rows(
    headers: list[str],
    rows: list[dict[str, str]],
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    min_rows: int = MIN_ROW_COUNT,
    min_class_ratio: float = MIN_CLASS_RATIO,
    expected_columns: list[str] | None = None,
) -> dict[str, Any]:
    if not headers:
        raise DataValidationError("Dataset has no header columns.")
    if len(set(headers)) != len(headers):
        raise DataValidationError("Dataset contains duplicate column names.")
    if target_column not in headers:
        raise DataValidationError(
            f"Missing required target column '{target_column}'."
        )

    if expected_columns is not None and list(headers) != list(expected_columns):
        raise DataValidationError(
            f"Schema mismatch: expected columns {expected_columns}, got {headers}."
        )

    if len(rows) < min_rows:
        raise DataValidationError(
            f"Insufficient rows: {len(rows)} < minimum required {min_rows}."
        )

    feature_columns = [col for col in headers if col != target_column]
    if not feature_columns:
        raise DataValidationError("Dataset must contain at least one feature column.")

    class_counts: Counter[int] = Counter()
    for row_idx, row in enumerate(rows, start=1):
        for col in feature_columns:
            raw_val = (row.get(col) or "").strip()
            if raw_val == "" or raw_val.lower() in {"nan", "na", "null", "none"}:
                raise DataValidationError(
                    f"Missing value in column '{col}' at row {row_idx}."
                )
            try:
                num_val = float(raw_val)
            except ValueError as exc:
                raise DataValidationError(
                    f"Non-numeric value '{raw_val}' in column '{col}' at row {row_idx}."
                ) from exc
            if not math.isfinite(num_val):
                raise DataValidationError(
                    f"Non-finite value '{raw_val}' in column '{col}' at row {row_idx}."
                )

        raw_target = (row.get(target_column) or "").strip()
        if raw_target == "" or raw_target.lower() in {"nan", "na", "null", "none"}:
            raise DataValidationError(
                f"Missing target value in column '{target_column}' at row {row_idx}."
            )
        try:
            target_float = float(raw_target)
            target_int = int(target_float)
        except ValueError as exc:
            raise DataValidationError(
                f"Invalid target value '{raw_target}' at row {row_idx}."
            ) from exc
        if not math.isfinite(target_float) or target_float != target_int:
            raise DataValidationError(
                f"Target value must be an integer class label, got '{raw_target}' at row {row_idx}."
            )
        class_counts[target_int] += 1

    if len(class_counts) < 2:
        raise DataValidationError(
            f"Target column '{target_column}' must contain at least 2 classes, got {dict(class_counts)}."
        )

    total_rows = len(rows)
    class_ratios = {cls: count / total_rows for cls, count in sorted(class_counts.items())}
    for cls, ratio in class_ratios.items():
        if ratio < min_class_ratio:
            raise DataValidationError(
                f"Class {cls} ratio {ratio:.4f} is below minimum threshold {min_class_ratio:.4f}."
            )

    return {
        "row_count": total_rows,
        "column_count": len(headers),
        "feature_columns": feature_columns,
        "class_counts": dict(sorted(class_counts.items())),
        "class_ratios": class_ratios,
    }


def _stratified_split(
    rows: list[dict[str, str]],
    *,
    target_column: str,
    test_size: float,
    random_state: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    by_class: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        label = str(int(float(row[target_column].strip())))
        by_class.setdefault(label, []).append(row)

    rng = random.Random(random_state)
    train_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    for label in sorted(by_class.keys()):
        bucket = list(by_class[label])
        rng.shuffle(bucket)
        n_test = max(1, int(round(len(bucket) * test_size)))
        if n_test >= len(bucket):
            n_test = len(bucket) - 1
        test_rows.extend(bucket[:n_test])
        train_rows.extend(bucket[n_test:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def clean_and_split_dataset(
    raw_path: Path | str = DEFAULT_RAW_PATH,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
    min_rows: int = MIN_ROW_COUNT,
    min_class_ratio: float = MIN_CLASS_RATIO,
    expected_columns: list[str] | None = None,
) -> dict[str, Any]:
    raw_file = Path(raw_path)
    if not raw_file.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {raw_file}")

    with raw_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DataValidationError(f"Raw dataset has no header row: {raw_file}")
        headers = [col.strip() for col in reader.fieldnames]

        seen: set[tuple[str, ...]] = set()
        cleaned_rows: list[dict[str, str]] = []
        duplicates_removed = 0

        for raw_row in reader:
            cleaned = {
                key.strip(): (val.strip() if val is not None else "")
                for key, val in raw_row.items()
                if key is not None
            }
            signature = tuple(cleaned.get(col, "") for col in headers)
            if signature in seen:
                duplicates_removed += 1
                continue
            seen.add(signature)
            cleaned_rows.append(cleaned)

    validation = validate_dataset_rows(
        headers,
        cleaned_rows,
        target_column=target_column,
        min_rows=min_rows,
        min_class_ratio=min_class_ratio,
        expected_columns=expected_columns,
    )

    train_rows, test_rows = _stratified_split(
        cleaned_rows,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
    )

    out_dir = Path(processed_dir)
    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    _write_csv(train_path, headers, train_rows)
    _write_csv(test_path, headers, test_rows)

    return {
        "raw_path": str(raw_file),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "duplicates_removed": duplicates_removed,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "feature_columns": validation["feature_columns"],
        "target_column": target_column,
        "validation": validation,
        "raw_traceability": extract_dataset_traceability(raw_file),
        "train_traceability": extract_dataset_traceability(train_path),
        "test_traceability": extract_dataset_traceability(test_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare, validate, and split raw dataset into data/processed/."
    )
    parser.add_argument(
        "--export-raw",
        action="store_true",
        help="Deterministically export raw dataset to --raw-path before preparing.",
    )
    parser.add_argument("--raw-path", default=str(DEFAULT_RAW_PATH))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-rows", type=int, default=MIN_ROW_COUNT)
    parser.add_argument("--min-class-ratio", type=float, default=MIN_CLASS_RATIO)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.export_raw:
        export_raw_dataset(args.raw_path)
    summary = clean_and_split_dataset(
        raw_path=args.raw_path,
        processed_dir=args.processed_dir,
        target_column=args.target_column,
        test_size=args.test_size,
        random_state=args.random_state,
        min_rows=args.min_rows,
        min_class_ratio=args.min_class_ratio,
    )
    print(f"RAW_PATH={summary['raw_path']}")
    print(f"TRAIN_PATH={summary['train_path']}")
    print(f"TEST_PATH={summary['test_path']}")
    print(f"TRAIN_ROWS={summary['train_rows']}")
    print(f"TEST_ROWS={summary['test_rows']}")
    print(f"RAW_SHA256={summary['raw_traceability']['data_sha256']}")
    print(f"RAW_DVC_MD5={summary['raw_traceability']['data_dvc_md5']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
