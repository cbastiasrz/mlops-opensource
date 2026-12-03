#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[verify-phase5] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")

GATEWAY_PORT="${GATEWAY_PORT:-8000}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"
AIRFLOW_PORT="${AIRFLOW_PORT:-8080}"
PROMETHEUS_PORT="${PROMETHEUS_PORT:-9090}"
GRAFANA_PORT="${GRAFANA_PORT:-3000}"

GATEWAY_URL="http://127.0.0.1:${GATEWAY_PORT}"
MLFLOW_URL="http://127.0.0.1:${MLFLOW_PORT}"
AIRFLOW_URL="http://127.0.0.1:${AIRFLOW_PORT}"
PROMETHEUS_URL="http://127.0.0.1:${PROMETHEUS_PORT}"
GRAFANA_URL="http://127.0.0.1:${GRAFANA_PORT}"

TMP_BACKUP_DIR="$(mktemp -d)"
RESTORE_SKLEARN_DEFAULT=false

cleanup() {
    local exit_code=$?
    if [[ "${RESTORE_SKLEARN_DEFAULT}" == "true" ]]; then
        echo "[verify-phase5] Restoring runtime-sklearn to default WORKER_MAX_MODELS_IN_MEMORY=${WORKER_MAX_MODELS_IN_MEMORY:-5}..."
        "${COMPOSE[@]}" up -d --no-deps runtime-sklearn >/dev/null 2>&1 || true
    fi
    rm -rf "${TMP_BACKUP_DIR}"
    exit "${exit_code}"
}
trap cleanup EXIT

wait_for_healthy() {
    local service="$1"
    local timeout_secs="${2:-240}"
    local elapsed=0
    echo "[verify-phase5] Waiting for service '${service}' to become healthy..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local status
            status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${cid}")"
            if [[ "${status}" == "healthy" ]]; then
                echo "[verify-phase5] Service '${service}' is healthy."
                return 0
            fi
            if [[ "${status}" == "exited" || "${status}" == "dead" ]]; then
                echo "[verify-phase5] ERROR: Service '${service}' entered state '${status}'." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done
    echo "[verify-phase5] ERROR: Timed out waiting for '${service}'." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

wait_for_exit_zero() {
    local service="$1"
    local timeout_secs="${2:-180}"
    local elapsed=0
    echo "[verify-phase5] Waiting for one-shot service '${service}' to exit 0..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -a -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}:{{.State.ExitCode}}' "${cid}")"
            if [[ "${state}" == "exited:0" ]]; then
                echo "[verify-phase5] Service '${service}' exited 0."
                return 0
            fi
            if [[ "${state}" == exited:* && "${state}" != "exited:0" ]]; then
                echo "[verify-phase5] ERROR: Service '${service}' failed (${state})." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done
    echo "[verify-phase5] ERROR: Timed out waiting for '${service}'." >&2
    return 1
}

wait_for_dag_run() {
    local dag_id="$1"
    local run_id="$2"
    local timeout_secs="${3:-300}"
    local elapsed=0
    echo "[verify-phase5] Waiting for Airflow DAG '${dag_id}' run '${run_id}'..."
    while (( elapsed < timeout_secs )); do
        local state
        state="$(curl -fsS -u "${AIRFLOW_ADMIN_USER}:${AIRFLOW_ADMIN_PASSWORD}" \
            "${AIRFLOW_URL}/api/v1/dags/${dag_id}/dagRuns/${run_id}" \
            | python3 -c "import json, sys; print(json.load(sys.stdin).get('state', 'unknown'))")"
        if [[ "${state}" == "success" ]]; then
            echo "[verify-phase5] DAG '${dag_id}' run '${run_id}' succeeded."
            return 0
        fi
        if [[ "${state}" == "failed" ]]; then
            echo "[verify-phase5] ERROR: DAG '${dag_id}' run '${run_id}' failed." >&2
            return 1
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo "[verify-phase5] ERROR: Timed out waiting for DAG '${dag_id}' run '${run_id}'." >&2
    return 1
}

echo "[verify-phase5] === Step 1/6: Build & start multi-model + Airflow stack ==="
make build
make up

wait_for_healthy "postgres" 180
wait_for_healthy "minio" 180
wait_for_exit_zero "minio-init" 120
wait_for_healthy "mlflow" 180
wait_for_healthy "audit-collector" 180
wait_for_healthy "pushgateway" 120
wait_for_healthy "runtime-sklearn" 180
wait_for_healthy "runtime-gbdt" 180
wait_for_healthy "runtime-onnx" 180
wait_for_healthy "gateway" 180
wait_for_healthy "docker-proxy" 120
wait_for_exit_zero "airflow-init" 180
wait_for_healthy "airflow-webserver" 240
wait_for_healthy "airflow-scheduler" 240
wait_for_healthy "prometheus" 120
wait_for_healthy "grafana" 180
wait_for_healthy "cadvisor" 120
wait_for_healthy "node-exporter" 120

echo "[verify-phase5] Ensuring DVC dataset is pushed to MinIO..."
make dvc-push

echo "[verify-phase5] === Step 2/6: Trigger Airflow dag_model_training for 4 pilot models ==="
TRAIN_RUN_ID="verify_p5_train_$(date -u +%Y%m%dT%H%M%SZ)"
curl -fsS -u "${AIRFLOW_ADMIN_USER}:${AIRFLOW_ADMIN_PASSWORD}" \
    -X POST -H "Content-Type: application/json" \
    -d "{\"dag_run_id\": \"${TRAIN_RUN_ID}\"}" \
    "${AIRFLOW_URL}/api/v1/dags/dag_model_training/dagRuns" >/dev/null
wait_for_dag_run "dag_model_training" "${TRAIN_RUN_ID}" 360

for model_name in breast-cancer-classifier breast-cancer-logreg breast-cancer-xgb breast-cancer-mlp-onnx; do
    curl -fsS "${MLFLOW_URL}/api/2.0/mlflow/registered-models/alias?name=${model_name}&alias=champion" >/dev/null
    echo "[verify-phase5] Verified MLflow champion alias for '${model_name}'."
done

echo "[verify-phase5] === Step 3/6: Multi-model Gateway traffic, fan-out & live LRU eviction ==="
SAMPLE_FEATURES="$(python3 - <<'PY'
import csv, json
with open("data/processed/test.csv", encoding="utf-8") as fh:
    row = next(csv.DictReader(fh))
row.pop("target", None)
print(json.dumps({k: float(v) for k, v in row.items()}))
PY
)"

DRIFTED_FEATURES="$(python3 - <<'PY'
import csv, json
with open("data/processed/test.csv", encoding="utf-8") as fh:
    row = next(csv.DictReader(fh))
row.pop("target", None)
print(json.dumps({k: float(v) * 4.5 + 25.0 for k, v in row.items()}))
PY
)"

for model_name in breast-cancer-classifier breast-cancer-logreg breast-cancer-xgb breast-cancer-mlp-onnx; do
    t0="$(date +%s)"
    curl -fsS -X POST -H "Content-Type: application/json" \
        -d "{\"features\": ${SAMPLE_FEATURES}}" \
        "${GATEWAY_URL}/v1/models/${model_name}/predict" >/dev/null
    t1="$(date +%s)"
    echo "[verify-phase5] Cold predict '${model_name}' completed in $((t1 - t0))s."
done

# Multi-model parallel fan-out (all 4 models < 30s)
t0="$(date +%s)"
curl -fsS -X POST -H "Content-Type: application/json" \
    -d "{\"models\": [\"breast-cancer-classifier\", \"breast-cancer-logreg\", \"breast-cancer-xgb\", \"breast-cancer-mlp-onnx\"], \"features\": ${SAMPLE_FEATURES}}" \
    "${GATEWAY_URL}/v1/predict/multi" >/dev/null
t1="$(date +%s)"
echo "[verify-phase5] Parallel /v1/predict/multi (4 models) completed in $((t1 - t0))s."

# Verify 404 and 422
code_404="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Content-Type: application/json" -d "{\"features\": ${SAMPLE_FEATURES}}" "${GATEWAY_URL}/v1/models/nonexistent-model/predict")"
[[ "${code_404}" == "404" ]] || { echo "[verify-phase5] ERROR: Expected 404, got ${code_404}" >&2; exit 1; }
code_422="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Content-Type: application/json" -d '{"features": {"mean radius": "invalid"}}' "${GATEWAY_URL}/v1/models/breast-cancer-classifier/predict")"
[[ "${code_422}" == "422" ]] || { echo "[verify-phase5] ERROR: Expected 422, got ${code_422}" >&2; exit 1; }

# Live LRU eviction test on runtime-sklearn (temporarily WORKER_MAX_MODELS_IN_MEMORY=1)
echo "[verify-phase5] Testing live LRU eviction on runtime-sklearn (WORKER_MAX_MODELS_IN_MEMORY=1)..."
RESTORE_SKLEARN_DEFAULT=true
WORKER_MAX_MODELS_IN_MEMORY=1 "${COMPOSE[@]}" up -d --no-deps runtime-sklearn
wait_for_healthy "runtime-sklearn" 120
curl -fsS -X POST -H "Content-Type: application/json" -d "{\"features\": ${SAMPLE_FEATURES}}" "${GATEWAY_URL}/v1/models/breast-cancer-classifier/predict" >/dev/null
curl -fsS -X POST -H "Content-Type: application/json" -d "{\"features\": ${SAMPLE_FEATURES}}" "${GATEWAY_URL}/v1/models/breast-cancer-logreg/predict" >/dev/null
evictions="$("${COMPOSE[@]}" exec -T runtime-sklearn python -c "import urllib.request, re; txt=urllib.request.urlopen('http://127.0.0.1:8001/metrics').read().decode(); m=re.search(r'mlops_worker_cache_evictions_total\{[^}]*\}\s+([0-9.]+)', txt); print(m.group(1) if m else '0')")"
echo "[verify-phase5] Observed mlops_worker_cache_evictions_total=${evictions}"
python3 -c "assert float('${evictions}') >= 1.0, 'Expected LRU eviction >= 1'"
"${COMPOSE[@]}" up -d --no-deps runtime-sklearn
RESTORE_SKLEARN_DEFAULT=false
wait_for_healthy "runtime-sklearn" 120

echo "[verify-phase5] === Step 4/6: Send drifted traffic, flush Parquet audit & verify credential isolation ==="
for _ in $(seq 1 25); do
    curl -fsS -X POST -H "Content-Type: application/json" \
        -d "{\"models\": [\"breast-cancer-classifier\", \"breast-cancer-logreg\", \"breast-cancer-xgb\", \"breast-cancer-mlp-onnx\"], \"features\": ${DRIFTED_FEATURES}}" \
        "${GATEWAY_URL}/v1/predict/multi" >/dev/null
done
sleep 2
"${COMPOSE[@]}" exec -T audit-collector python -c "import urllib.request; req=urllib.request.Request('http://127.0.0.1:8090/v1/flush', method='POST'); print(urllib.request.urlopen(req).read().decode())"

for svc in gateway runtime-sklearn runtime-gbdt runtime-onnx; do
    if "${COMPOSE[@]}" exec -T "${svc}" env | grep -Eq '^(AWS|MINIO|MLFLOW_S3|DVC_S3|AUDIT_S3|POSTGRES)_'; then
        echo "[verify-phase5] ERROR: Forbidden S3/DB credentials found in service '${svc}'!" >&2
        exit 1
    fi
done
echo "[verify-phase5] Verified zero S3/MinIO/DB credentials in gateway and all runtimes."

echo "[verify-phase5] === Step 5/6: Trigger Airflow dag_drift_monitoring & verify Pushgateway/Prometheus/Grafana ==="
DRIFT_RUN_ID="verify_p5_drift_$(date -u +%Y%m%dT%H%M%SZ)"
curl -fsS -u "${AIRFLOW_ADMIN_USER}:${AIRFLOW_ADMIN_PASSWORD}" \
    -X POST -H "Content-Type: application/json" \
    -d "{\"dag_run_id\": \"${DRIFT_RUN_ID}\"}" \
    "${AIRFLOW_URL}/api/v1/dags/dag_drift_monitoring/dagRuns" >/dev/null
wait_for_dag_run "dag_drift_monitoring" "${DRIFT_RUN_ID}" 360

sleep 12
curl -fsS "${PROMETHEUS_URL}/api/v1/query?query=mlops_data_drift_detected" | grep -q '"mlops_data_drift_detected"'
curl -fsS -u "${GRAFANA_ADMIN_USER}:${GRAFANA_ADMIN_PASSWORD}" "${GRAFANA_URL}/api/dashboards/uid/mlops-observability" | grep -q '"mlops-observability"'
echo "[verify-phase5] Verified Pushgateway -> Prometheus drift metrics and Grafana dashboard."

echo "[verify-phase5] === Step 6/6: Backup, restore --verify-drill & restart persistence ==="
bash infra/scripts/backup.sh --output-dir "${TMP_BACKUP_DIR}"
bash infra/scripts/restore.sh --backup-dir "${TMP_BACKUP_DIR}" --verify-drill

"${COMPOSE[@]}" down
"${COMPOSE[@]}" up -d
wait_for_healthy "postgres" 180
wait_for_healthy "minio" 180
wait_for_healthy "mlflow" 180
wait_for_healthy "gateway" 180
wait_for_healthy "airflow-webserver" 240

curl -fsS "${GATEWAY_URL}/health" >/dev/null
echo "[verify-phase5] SUCCESS: Phase 5 E2E verification completed."
