from __future__ import annotations

import argparse
import json
import os
from typing import Any

from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = "http://mlflow:5000"
DEFAULT_PRIMARY_METRIC = "roc_auc"
DEFAULT_THRESHOLDS: dict[str, float] = {
    "accuracy": 0.90,
    "f1_macro": 0.88,
    "roc_auc": 0.92,
}


def check_quality_thresholds(
    metrics: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    active_thresholds = (
        dict(thresholds) if thresholds is not None else dict(DEFAULT_THRESHOLDS)
    )
    details: dict[str, dict[str, Any]] = {}
    all_passed = True

    for metric_name, min_value in active_thresholds.items():
        actual = metrics.get(metric_name)
        passed = actual is not None and float(actual) >= float(min_value)
        if not passed:
            all_passed = False
        details[metric_name] = {
            "actual": float(actual) if actual is not None else None,
            "threshold": float(min_value),
            "passed": passed,
        }

    return all_passed, details


def _get_incumbent_champion(client: Any, model_name: str, champion_alias: str) -> Any | None:
    try:
        return client.get_model_version_by_alias(model_name, champion_alias)
    except Exception:
        return None


def _set_version_tags(client: Any, model_name: str, version: str, tags: dict[str, str]) -> None:
    for key, value in tags.items():
        client.set_model_version_tag(model_name, str(version), key, str(value))


def evaluate_and_promote(
    *,
    model_name: str,
    model_version: str | int,
    candidate_metrics: dict[str, float],
    tracking_uri: str | None = None,
    primary_metric: str = DEFAULT_PRIMARY_METRIC,
    thresholds: dict[str, float] | None = None,
    staging_alias: str = "staging",
    champion_alias: str = "champion",
    client: Any | None = None,
) -> dict[str, Any]:
    resolved_tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI
    )
    registry_client = client or MlflowClient(tracking_uri=resolved_tracking_uri)
    version_str = str(model_version)

    passed_thresholds, threshold_details = check_quality_thresholds(
        candidate_metrics, thresholds
    )
    candidate_primary = candidate_metrics.get(primary_metric)

    if not passed_thresholds:
        decision = "rejected_threshold"
        _set_version_tags(
            registry_client,
            model_name,
            version_str,
            {
                "promotion_decision": decision,
                "primary_metric": primary_metric,
                "primary_metric_value": (
                    f"{float(candidate_primary):.6f}"
                    if candidate_primary is not None
                    else "missing"
                ),
            },
        )
        return {
            "model_name": model_name,
            "model_version": version_str,
            "passed_thresholds": False,
            "threshold_details": threshold_details,
            "primary_metric": primary_metric,
            "candidate_score": candidate_primary,
            "incumbent_version": None,
            "incumbent_score": None,
            "promoted_to_staging": False,
            "promoted_to_champion": False,
            "promotion_decision": decision,
        }

    registry_client.set_registered_model_alias(model_name, staging_alias, version_str)

    if candidate_primary is None:
        raise ValueError(
            f"Primary metric '{primary_metric}' is missing from candidate_metrics."
        )
    candidate_score = float(candidate_primary)

    incumbent = _get_incumbent_champion(registry_client, model_name, champion_alias)
    if incumbent is None:
        decision = "promoted_initial_champion"
        registry_client.set_registered_model_alias(
            model_name, champion_alias, version_str
        )
        _set_version_tags(
            registry_client,
            model_name,
            version_str,
            {
                "promotion_decision": decision,
                "primary_metric": primary_metric,
                "primary_metric_value": f"{candidate_score:.6f}",
            },
        )
        return {
            "model_name": model_name,
            "model_version": version_str,
            "passed_thresholds": True,
            "threshold_details": threshold_details,
            "primary_metric": primary_metric,
            "candidate_score": candidate_score,
            "incumbent_version": None,
            "incumbent_score": None,
            "promoted_to_staging": True,
            "promoted_to_champion": True,
            "promotion_decision": decision,
        }

    incumbent_version = str(incumbent.version)
    if incumbent_version == version_str:
        decision = "retained_champion"
        _set_version_tags(
            registry_client,
            model_name,
            version_str,
            {
                "promotion_decision": decision,
                "primary_metric": primary_metric,
                "primary_metric_value": f"{candidate_score:.6f}",
            },
        )
        return {
            "model_name": model_name,
            "model_version": version_str,
            "passed_thresholds": True,
            "threshold_details": threshold_details,
            "primary_metric": primary_metric,
            "candidate_score": candidate_score,
            "incumbent_version": incumbent_version,
            "incumbent_score": candidate_score,
            "promoted_to_staging": True,
            "promoted_to_champion": True,
            "promotion_decision": decision,
        }

    incumbent_run = registry_client.get_run(incumbent.run_id)
    incumbent_metrics = getattr(incumbent_run.data, "metrics", {})
    raw_incumbent_score = incumbent_metrics.get(primary_metric)
    incumbent_score = (
        float(raw_incumbent_score) if raw_incumbent_score is not None else float("-inf")
    )

    if candidate_score > incumbent_score:
        decision = "promoted_challenger"
        registry_client.set_registered_model_alias(
            model_name, champion_alias, version_str
        )
        promoted_to_champion = True
    else:
        decision = "rejected_challenger_not_better"
        promoted_to_champion = False

    _set_version_tags(
        registry_client,
        model_name,
        version_str,
        {
            "promotion_decision": decision,
            "primary_metric": primary_metric,
            "primary_metric_value": f"{candidate_score:.6f}",
            "incumbent_champion_version": incumbent_version,
            "incumbent_metric_value": f"{incumbent_score:.6f}",
        },
    )

    return {
        "model_name": model_name,
        "model_version": version_str,
        "passed_thresholds": True,
        "threshold_details": threshold_details,
        "primary_metric": primary_metric,
        "candidate_score": candidate_score,
        "incumbent_version": incumbent_version,
        "incumbent_score": incumbent_score,
        "promoted_to_staging": True,
        "promoted_to_champion": promoted_to_champion,
        "promotion_decision": decision,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate candidate model metrics and automate MLflow alias promotion."
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--metrics-json", required=True)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument("--primary-metric", default=DEFAULT_PRIMARY_METRIC)
    parser.add_argument("--thresholds-json", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    candidate_metrics = json.loads(args.metrics_json)
    thresholds = (
        json.loads(args.thresholds_json) if args.thresholds_json is not None else None
    )
    result = evaluate_and_promote(
        model_name=args.model_name,
        model_version=args.model_version,
        candidate_metrics=candidate_metrics,
        tracking_uri=args.tracking_uri,
        primary_metric=args.primary_metric,
        thresholds=thresholds,
    )
    print(f"PROMOTION_DECISION={result['promotion_decision']}")
    print(f"PROMOTED_TO_STAGING={result['promoted_to_staging']}")
    print(f"PROMOTED_TO_CHAMPION={result['promoted_to_champion']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
