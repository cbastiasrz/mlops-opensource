#!/usr/bin/env bash
set -euo pipefail

# Phase 4 (legacy Prefect drift + JSONL logs) was superseded in Phase 5 by Airflow
# Dynamic Task Mapping (dag_drift_monitoring), partitioned Parquet audit-collector,
# Pushgateway, Prometheus, Grafana, and backup/restore --verify-drill.
# This wrapper preserves Makefile compatibility and delegates to verify-phase5.sh.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "[verify-phase4] NOTICE: Phase 4 (Prefect + JSONL logs) was superseded by the Phase 5 Airflow + Parquet Audit + Pushgateway architecture."
echo "[verify-phase4] Delegating end-to-end verification to infra/scripts/verify-phase5.sh..."
exec bash "${SCRIPT_DIR}/verify-phase5.sh" "$@"
