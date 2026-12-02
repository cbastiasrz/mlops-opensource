#!/usr/bin/env bash
set -euo pipefail

PREFECT_API_URL="${PREFECT_API_URL:-http://prefect-server:4200/api}"
WORK_POOL="${PREFECT_WORK_POOL:-mlops-process-pool}"
HEALTH_URL="${PREFECT_API_URL%/}/health"
MAX_WAIT_SECS="${PREFECT_WAIT_TIMEOUT:-120}"

echo "[prefect-worker] Waiting for Prefect API at ${HEALTH_URL}..."
elapsed=0
until curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; do
    if (( elapsed >= MAX_WAIT_SECS )); then
        echo "[prefect-worker] ERROR: Timed out waiting for Prefect API at ${HEALTH_URL}" >&2
        exit 1
    fi
    sleep 2
    elapsed=$((elapsed + 2))
done
echo "[prefect-worker] Prefect API is healthy."

if ! prefect work-pool inspect "${WORK_POOL}" >/dev/null 2>&1; then
    echo "[prefect-worker] Creating process work pool '${WORK_POOL}'..."
    prefect work-pool create "${WORK_POOL}" --type process
else
    echo "[prefect-worker] Work pool '${WORK_POOL}' already exists."
fi

echo "[prefect-worker] Registering deployment on work pool '${WORK_POOL}'..."
python /workspace/pipelines/flows/training_flow.py --register-deployment --work-pool "${WORK_POOL}"

echo "[prefect-worker] Registering drift monitoring deployment on work pool '${WORK_POOL}'..."
python /workspace/pipelines/flows/drift_monitoring_flow.py --register-deployment --work-pool "${WORK_POOL}" --cron "${DRIFT_MONITORING_CRON:-0 */6 * * *}"

echo "[prefect-worker] Starting Prefect worker for pool '${WORK_POOL}'..."
exec prefect worker start --pool "${WORK_POOL}"
