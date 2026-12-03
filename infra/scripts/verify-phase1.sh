#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[verify-phase1] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
    echo "[verify-phase1] ERROR: Missing ${COMPOSE_FILE}. Step 3 must provide infra/docker-compose.yml before running verification." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" --profile experimentation)

POSTGRES_USER="${POSTGRES_USER:-mlops}"
POSTGRES_DB="${POSTGRES_DB:-postgres}"
MLFLOW_DB="${MLFLOW_DB:-mlflow_db}"
AIRFLOW_DB="${AIRFLOW_DB:-airflow_db}"
MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET:-mlflow-artifacts}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"

wait_for_healthy() {
    local service="$1"
    local timeout_secs="${2:-180}"
    local elapsed=0

    echo "[verify-phase1] Waiting for service '${service}' to become healthy..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local status
            status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${cid}")"
            if [[ "${status}" == "healthy" ]]; then
                echo "[verify-phase1] Service '${service}' is healthy."
                return 0
            fi
            if [[ "${status}" == "exited" || "${status}" == "dead" ]]; then
                echo "[verify-phase1] ERROR: Service '${service}' entered state '${status}'." >&2
                "${COMPOSE[@]}" logs --tail=50 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase1] ERROR: Timed out waiting for '${service}' to become healthy." >&2
    "${COMPOSE[@]}" logs --tail=50 "${service}" >&2 || true
    return 1
}

wait_for_exit_zero() {
    local service="$1"
    local timeout_secs="${2:-120}"
    local elapsed=0

    echo "[verify-phase1] Waiting for one-shot service '${service}' to complete with exit code 0..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -a -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}:{{.State.ExitCode}}' "${cid}")"
            if [[ "${state}" == "exited:0" ]]; then
                echo "[verify-phase1] Service '${service}' completed with exit code 0."
                return 0
            fi
            if [[ "${state}" == exited:* && "${state}" != "exited:0" ]]; then
                echo "[verify-phase1] ERROR: Service '${service}' failed (${state})." >&2
                "${COMPOSE[@]}" logs --tail=50 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[verify-phase1] ERROR: Timed out waiting for '${service}' to exit 0." >&2
    "${COMPOSE[@]}" logs --tail=50 "${service}" >&2 || true
    return 1
}

wait_for_stack() {
    wait_for_healthy "postgres" 180
    wait_for_healthy "minio" 180
    wait_for_exit_zero "minio-init" 120
    wait_for_healthy "mlflow" 180
    wait_for_healthy "jupyter" 180
}

verify_mlflow_run_http() {
    local run_id="$1"
    local ui_code
    ui_code="$(curl -fsS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${MLFLOW_PORT}/")"
    if [[ "${ui_code}" != "200" ]]; then
        echo "[verify-phase1] ERROR: MLflow UI returned HTTP ${ui_code} (expected 200)." >&2
        return 1
    fi
    echo "[verify-phase1] MLflow UI responded HTTP 200."

    local run_json
    run_json="$(curl -fsS "http://127.0.0.1:${MLFLOW_PORT}/api/2.0/mlflow/runs/get?run_id=${run_id}")"
    RUN_JSON="${run_json}" EXPECTED_RUN_ID="${run_id}" python3 - <<'PY'
import json
import os
import sys

payload = json.loads(os.environ["RUN_JSON"])
run = payload.get("run", {})
info = run.get("info", {})
data = run.get("data", {})

actual_id = info.get("run_id")
expected_id = os.environ["EXPECTED_RUN_ID"]
if actual_id != expected_id:
    print(f"Mismatch run_id: {actual_id} != {expected_id}", file=sys.stderr)
    sys.exit(1)

params = {p["key"]: p["value"] for p in data.get("params", [])}
metrics = {m["key"]: m["value"] for m in data.get("metrics", [])}

if not params:
    print("No parameters logged in MLflow run", file=sys.stderr)
    sys.exit(1)

for required_metric in ("accuracy", "f1_macro", "roc_auc"):
    if required_metric not in metrics:
        print(f"Missing required metric: {required_metric}", file=sys.stderr)
        sys.exit(1)

print(
    f"[verify-phase1] Verified MLflow run_id={actual_id} "
    f"(params={len(params)}, metrics={metrics})"
)
PY
}

resolve_mc_image() {
    local mc_image
    mc_image="$(COMPOSE_FILE="${COMPOSE_FILE}" python3 - <<'PY'
import os
import re
from pathlib import Path

text = Path(os.environ["COMPOSE_FILE"]).read_text(encoding="utf-8")
in_services = False
in_minio_init = False
svc_indent = None

for raw_line in text.splitlines():
    stripped = raw_line.strip()
    if not stripped or stripped.startswith("#"):
        continue
    indent = len(raw_line) - len(raw_line.lstrip())
    if indent == 0:
        in_services = stripped.startswith("services:")
        in_minio_init = False
        continue
    if not in_services:
        continue
    if svc_indent is None:
        svc_indent = indent
    if indent == svc_indent:
        in_minio_init = bool(re.match(r"^minio-init:\s*(?:#.*)?$", stripped))
        continue
    if in_minio_init and stripped.startswith("image:"):
        val = stripped.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
        print(val)
        break
PY
)"
    if [[ -z "${mc_image}" ]]; then
        echo "[verify-phase1] ERROR: Could not extract pinned image for service 'minio-init' from ${COMPOSE_FILE}." >&2
        return 1
    fi
    if [[ "${mc_image}" == *":latest" ]]; then
        echo "[verify-phase1] ERROR: minio-init image must be pinned, found ${mc_image}." >&2
        return 1
    fi
    printf '%s\n' "${mc_image}"
}

resolve_network_name() {
    local net_name
    net_name="$(docker network ls --filter "label=com.docker.compose.network=mlops-net" --format '{{.Name}}' | head -n 1 || true)"
    if [[ -z "${net_name}" ]]; then
        net_name="mlops-net"
    fi
    printf '%s\n' "${net_name}"
}

verify_minio_artifacts() {
    local run_id="$1"
    local mc_image
    local network_name
    mc_image="$(resolve_mc_image)"
    network_name="$(resolve_network_name)"

    echo "[verify-phase1] Checking physical model artifacts in MinIO bucket '${MINIO_MLFLOW_BUCKET}' using ${mc_image} on network '${network_name}'..."
    local listing
    listing="$(docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
        -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
        -e MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
        "${mc_image}" \
        -ec 'mc alias set verify http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null && mc ls --recursive "verify/${MINIO_MLFLOW_BUCKET}"')"

    if [[ -z "${listing}" ]]; then
        echo "[verify-phase1] ERROR: Bucket '${MINIO_MLFLOW_BUCKET}' is empty." >&2
        return 1
    fi

    if ! printf '%s\n' "${listing}" | grep -q "${run_id}"; then
        echo "[verify-phase1] ERROR: No artifacts for run_id '${run_id}' found in '${MINIO_MLFLOW_BUCKET}'." >&2
        printf '%s\n' "${listing}" >&2
        return 1
    fi

    if ! printf '%s\n' "${listing}" | grep -q "MLmodel"; then
        echo "[verify-phase1] ERROR: MLmodel artifact file not found in '${MINIO_MLFLOW_BUCKET}'." >&2
        printf '%s\n' "${listing}" >&2
        return 1
    fi

    echo "[verify-phase1] Verified physical model artifacts in MinIO for run_id=${run_id}:"
    printf '%s\n' "${listing}" | grep "${run_id}" | head -n 10
}

echo "[verify-phase1] Step 1/8: Building and starting Phase 1 stack..."
"${COMPOSE[@]}" up -d --build

echo "[verify-phase1] Step 2/8: Waiting for service healthchecks and minio-init..."
wait_for_stack

echo "[verify-phase1] Step 3/8: Verifying PostgreSQL databases '${MLFLOW_DB}' and '${AIRFLOW_DB}'..."
for db in "${MLFLOW_DB}" "${AIRFLOW_DB}"; do
    exists="$("${COMPOSE[@]}" exec -T postgres psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" -tAc "SELECT 1 FROM pg_database WHERE datname='${db}'")"
    if [[ "${exists}" != "1" ]]; then
        echo "[verify-phase1] ERROR: Database '${db}' does not exist in PostgreSQL." >&2
        exit 1
    fi
    echo "[verify-phase1] PostgreSQL database '${db}' exists."
done

echo "[verify-phase1] Step 4/8: Verifying Jupyter environment isolation..."
JUPYTER_ENV="$("${COMPOSE[@]}" exec -T jupyter env)"
if ! printf '%s\n' "${JUPYTER_ENV}" | grep -qx "MLFLOW_TRACKING_URI=http://mlflow:5000"; then
    echo "[verify-phase1] ERROR: jupyter does not have MLFLOW_TRACKING_URI=http://mlflow:5000." >&2
    exit 1
fi
if printf '%s\n' "${JUPYTER_ENV}" | grep -Eq '^(AWS_|MINIO_)'; then
    echo "[verify-phase1] ERROR: jupyter exposes forbidden AWS_* or MINIO_* credentials:" >&2
    printf '%s\n' "${JUPYTER_ENV}" | grep -E '^(AWS_|MINIO_)' >&2
    exit 1
fi
echo "[verify-phase1] Verified jupyter has MLFLOW_TRACKING_URI=http://mlflow:5000 and zero AWS_*/MINIO_* vars."

echo "[verify-phase1] Step 5/8: Running baseline training script inside jupyter..."
TRAIN_OUTPUT="$("${COMPOSE[@]}" exec -T jupyter python /workspace/src/models/train_baseline.py)"
printf '%s\n' "${TRAIN_OUTPUT}"
RUN_ID="$(printf '%s\n' "${TRAIN_OUTPUT}" | awk -F= '/^RUN_ID=/{print $2; exit}' | tr -d '\r')"
if [[ -z "${RUN_ID}" ]]; then
    echo "[verify-phase1] ERROR: Could not capture RUN_ID from train_baseline.py output." >&2
    exit 1
fi
echo "[verify-phase1] Captured RUN_ID=${RUN_ID}"

echo "[verify-phase1] Step 6/8: Verifying MLflow UI and run metadata via HTTP..."
verify_mlflow_run_http "${RUN_ID}"

echo "[verify-phase1] Step 7/8: Verifying physical model artifacts in MinIO..."
verify_minio_artifacts "${RUN_ID}"

echo "[verify-phase1] Step 8/8: Verifying persistence across 'docker compose down' and 'docker compose up -d'..."
"${COMPOSE[@]}" down
"${COMPOSE[@]}" up -d
wait_for_stack
verify_mlflow_run_http "${RUN_ID}"
verify_minio_artifacts "${RUN_ID}"

echo "[verify-phase1] SUCCESS: All Phase 1 checks passed (including persistence after restart)."
