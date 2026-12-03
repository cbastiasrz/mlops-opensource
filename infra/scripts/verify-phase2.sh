#!/usr/bin/env bash
set -euo pipefail

# Phase 2 (legacy Prefect + DVC pipeline) was superseded in Phase 5 by Apache Airflow
# (dag_model_training) + DVC + isolated Golden Runtime trainers.
# This wrapper preserves Makefile compatibility and delegates to verify-phase5.sh.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "[verify-phase2] NOTICE: Phase 2 (Prefect) was superseded by the Phase 5 Airflow + DVC + Golden Runtimes architecture."
echo "[verify-phase2] Delegating end-to-end verification to infra/scripts/verify-phase5.sh..."
exec bash "${SCRIPT_DIR}/verify-phase5.sh" "$@"
