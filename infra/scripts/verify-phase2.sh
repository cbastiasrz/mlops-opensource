#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[verify-phase2] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
    echo "[verify-phase2] ERROR: Missing ${COMPOSE_FILE}." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")

MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET:-mlflow-artifacts}"
MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET:-dvc-storage}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"
PREFECT_PORT="${PREFECT_PORT:-4200}"
PREFECT_WORK_POOL="${PREFECT_WORK_POOL:-mlops-process-pool}"
DEPLOYMENT_FQN="training-pipeline/breast-cancer-training"
MODEL_NAME="breast-cancer-classifier"

wait_for_healthy() {
    local service="$1"
    local timeout_secs="${2:-180}"
    local elapsed=0

    echo "[verify-phase2] Waiting for service '${service}' to become healthy..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local status
            status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${cid}")"
            if [[ "${status}" == "healthy" ]]; then
                echo "[verify-phase2] Service '${service}' is healthy."
                return 0
            fi
            if [[ "${status}" == "exited" || "${status}" == "dead" ]]; then
                echo "[verify-phase2] ERROR: Service '${service}' entered state '${status}'." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase2] ERROR: Timed out waiting for '${service}' to become healthy." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

wait_for_exit_zero() {
    local service="$1"
    local timeout_secs="${2:-120}"
    local elapsed=0

    echo "[verify-phase2] Waiting for one-shot service '${service}' to complete with exit code 0..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -a -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}:{{.State.ExitCode}}' "${cid}")"
            if [[ "${state}" == "exited:0" ]]; then
                echo "[verify-phase2] Service '${service}' completed with exit code 0."
                return 0
            fi
            if [[ "${state}" == exited:* && "${state}" != "exited:0" ]]; then
                echo "[verify-phase2] ERROR: Service '${service}' failed (${state})." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[verify-phase2] ERROR: Timed out waiting for '${service}' to exit 0." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

wait_for_stack() {
    wait_for_healthy "postgres" 180
    wait_for_healthy "minio" 180
    wait_for_exit_zero "minio-init" 120
    wait_for_healthy "mlflow" 180
    wait_for_healthy "jupyter" 180
    wait_for_healthy "prefect-server" 180
    wait_for_healthy "prefect-worker" 180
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
    if [[ -z "${mc_image}" || "${mc_image}" == *":latest" ]]; then
        echo "[verify-phase2] ERROR: Could not resolve pinned minio-init image from ${COMPOSE_FILE}." >&2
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

verify_dvc_minio_bucket_and_isolation() {
    local mc_image
    local network_name
    mc_image="$(resolve_mc_image)"
    network_name="$(resolve_network_name)"

    echo "[verify-phase2] Checking MinIO bucket '${MINIO_DVC_BUCKET}' and least-privilege DVC isolation..."
    docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e DVC_S3_ACCESS_KEY="${DVC_S3_ACCESS_KEY}" \
        -e DVC_S3_SECRET_KEY="${DVC_S3_SECRET_KEY}" \
        -e MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET}" \
        -e MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
        "${mc_image}" \
        -ec '
            mc alias set dvc http://minio:9000 "$DVC_S3_ACCESS_KEY" "$DVC_S3_SECRET_KEY" >/dev/null
            mc ls "dvc/${MINIO_DVC_BUCKET}" >/dev/null
            if mc ls "dvc/${MINIO_MLFLOW_BUCKET}" >/dev/null 2>&1; then
                echo "ERROR: DVC credentials unexpectedly have access to ${MINIO_MLFLOW_BUCKET}" >&2
                exit 1
            fi
        '

    local server_env
    server_env="$("${COMPOSE[@]}" exec -T prefect-server env)"
    if printf '%s\n' "${server_env}" | grep -Eq '^(AWS_|MINIO_|DVC_S3_|MLFLOW_S3_)'; then
        echo "[verify-phase2] ERROR: prefect-server exposes forbidden MinIO/AWS/S3 variables." >&2
        return 1
    fi

    local worker_env
    worker_env="$("${COMPOSE[@]}" exec -T prefect-worker env)"
    if ! printf '%s\n' "${worker_env}" | grep -qx "MLFLOW_TRACKING_URI=http://mlflow:5000"; then
        echo "[verify-phase2] ERROR: prefect-worker missing MLFLOW_TRACKING_URI=http://mlflow:5000." >&2
        return 1
    fi
    if printf '%s\n' "${worker_env}" | grep -Eq '^(MINIO_ROOT_|MLFLOW_S3_|AWS_ACCESS_KEY_ID=|AWS_SECRET_ACCESS_KEY=|POSTGRES_)'; then
        echo "[verify-phase2] ERROR: prefect-worker exposes forbidden credentials." >&2
        return 1
    fi
    echo "[verify-phase2] Verified DVC bucket '${MINIO_DVC_BUCKET}' and credential isolation."
}

verify_dvc_objects_in_minio() {
    local mc_image
    local network_name
    mc_image="$(resolve_mc_image)"
    network_name="$(resolve_network_name)"

    local listing
    listing="$(docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e DVC_S3_ACCESS_KEY="${DVC_S3_ACCESS_KEY}" \
        -e DVC_S3_SECRET_KEY="${DVC_S3_SECRET_KEY}" \
        -e MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET}" \
        "${mc_image}" \
        -ec 'mc alias set dvc http://minio:9000 "$DVC_S3_ACCESS_KEY" "$DVC_S3_SECRET_KEY" >/dev/null && mc ls --recursive "dvc/${MINIO_DVC_BUCKET}"')"

    LISTING="${listing}" python3 - <<'PY'
import os
import re
import sys
from pathlib import Path

listing = os.environ["LISTING"]
expected_md5s = []

for pointer in (Path("data/raw/breast_cancer.csv.dvc"), Path("dvc.lock")):
    if not pointer.is_file():
        print(f"Missing DVC pointer file: {pointer}", file=sys.stderr)
        sys.exit(1)
    text = pointer.read_text(encoding="utf-8")
    for match in re.finditer(r"(?m)^\s*-?\s*md5:\s*([0-9a-f]{32})\s*$", text):
        md5 = match.group(1)
        if pointer.name == "dvc.lock":
            # skip src/data/prepare.py dep md5; check data CSV outputs/deps
            pass
        expected_md5s.append(md5)

# Verify raw dataset and both processed CSV md5 objects exist in MinIO
raw_md5 = re.search(r"(?m)^\s*-?\s*md5:\s*([0-9a-f]{32})\s*$", Path("data/raw/breast_cancer.csv.dvc").read_text(encoding="utf-8")).group(1)
lock_text = Path("dvc.lock").read_text(encoding="utf-8")
outs_section = lock_text.split("outs:", 1)[1]
out_md5s = re.findall(r"(?m)^\s*md5:\s*([0-9a-f]{32})\s*$", outs_section)

required = [raw_md5, *out_md5s]
for md5 in required:
    rel_key = f"files/md5/{md5[:2]}/{md5[2:]}"
    if rel_key not in listing:
        print(f"Missing DVC object in MinIO: {rel_key}", file=sys.stderr)
        sys.exit(1)

print(f"[verify-phase2] Verified {len(required)} DVC objects in MinIO bucket '{os.environ.get('MINIO_DVC_BUCKET', 'dvc-storage')}'.")
PY
}

verify_dvc_push_cold_pull_and_integrity() {
    echo "[verify-phase2] Verifying Git hygiene (no tracked CSVs or .dvc/config.local)..."
    local bad_tracked
    bad_tracked="$(git ls-files 'data/raw/*.csv' 'data/processed/*.csv' '.dvc/config.local' '.dvc/cache/**')"
    if [[ -n "${bad_tracked}" ]]; then
        echo "[verify-phase2] ERROR: Forbidden data/secret files tracked in Git:" >&2
        printf '%s\n' "${bad_tracked}" >&2
        return 1
    fi

    echo "[verify-phase2] Running dvc push -> local delete -> cold dvc pull..."
    "${COMPOSE[@]}" exec -T prefect-worker sh -c 'AWS_ACCESS_KEY_ID="$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$DVC_S3_SECRET_KEY" AWS_EC2_METADATA_DISABLED=true dvc push'

    rm -rf data/raw/breast_cancer.csv data/processed/train.csv data/processed/test.csv .dvc/cache
    if [[ -f data/raw/breast_cancer.csv || -f data/processed/train.csv || -f data/processed/test.csv ]]; then
        echo "[verify-phase2] ERROR: Failed to remove local CSV files before cold dvc pull." >&2
        return 1
    fi

    "${COMPOSE[@]}" exec -T prefect-worker sh -c 'AWS_ACCESS_KEY_ID="$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$DVC_S3_SECRET_KEY" AWS_EC2_METADATA_DISABLED=true dvc pull'

    python3 - <<'PY'
import hashlib
import re
import sys
from pathlib import Path

def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

raw_dvc = Path("data/raw/breast_cancer.csv.dvc").read_text(encoding="utf-8")
expected_raw_md5 = re.search(r"(?m)^\s*-?\s*md5:\s*([0-9a-f]{32})\s*$", raw_dvc).group(1)
actual_raw_md5 = md5_file(Path("data/raw/breast_cancer.csv"))
if actual_raw_md5 != expected_raw_md5:
    print(f"Raw dataset MD5 mismatch: {actual_raw_md5} != {expected_raw_md5}", file=sys.stderr)
    sys.exit(1)

lock_text = Path("dvc.lock").read_text(encoding="utf-8")
outs_section = lock_text.split("outs:", 1)[1]
for match in re.finditer(r"-\s*path:\s*([^\n]+)\n\s*hash:\s*md5\n\s*md5:\s*([0-9a-f]{32})", outs_section):
    rel_path = Path(match.group(1).strip())
    expected_md5 = match.group(2).strip()
    if not rel_path.is_file():
        print(f"Missing pulled output file: {rel_path}", file=sys.stderr)
        sys.exit(1)
    actual_md5 = md5_file(rel_path)
    if actual_md5 != expected_md5:
        print(f"MD5 mismatch for {rel_path}: {actual_md5} != {expected_md5}", file=sys.stderr)
        sys.exit(1)

print("[verify-phase2] Verified cold dvc pull integrity for raw and processed datasets.")
PY

    verify_dvc_objects_in_minio
}

verify_prefect_api_and_deployment() {
    local ui_code
    ui_code="$(curl -fsS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PREFECT_PORT}/")"
    if [[ "${ui_code}" != "200" ]]; then
        echo "[verify-phase2] ERROR: Prefect UI returned HTTP ${ui_code} (expected 200)." >&2
        return 1
    fi

    local health_code
    health_code="$(curl -fsS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PREFECT_PORT}/api/health")"
    if [[ "${health_code}" != "200" ]]; then
        echo "[verify-phase2] ERROR: Prefect /api/health returned HTTP ${health_code} (expected 200)." >&2
        return 1
    fi

    local dep_json
    dep_json="$(curl -fsS "http://127.0.0.1:${PREFECT_PORT}/api/deployments/name/${DEPLOYMENT_FQN}")"
    DEP_JSON="${dep_json}" EXPECTED_POOL="${PREFECT_WORK_POOL}" python3 - <<'PY'
import json
import os
import sys

dep = json.loads(os.environ["DEP_JSON"])
pool = dep.get("work_pool_name")
expected = os.environ["EXPECTED_POOL"]
if pool != expected:
    print(f"Deployment work_pool_name mismatch: {pool} != {expected}", file=sys.stderr)
    sys.exit(1)
print(f"[verify-phase2] Verified Prefect deployment '{dep.get('name')}' (id={dep.get('id')}, pool={pool}).")
PY
}

trigger_and_wait_prefect_run() {
    local extra_args=("$@")
    local run_output
    run_output="$("${COMPOSE[@]}" exec -T prefect-worker prefect deployment run "${DEPLOYMENT_FQN}" "${extra_args[@]}")"
    printf '%s\n' "${run_output}" >&2

    local flow_run_id
    flow_run_id="$(printf '%s\n' "${run_output}" | sed -nE 's/.*UUID:[[:space:]]*([0-9a-fA-F-]{36}).*/\1/p' | head -n 1)"
    if [[ -z "${flow_run_id}" ]]; then
        echo "[verify-phase2] ERROR: Could not parse flow_run_id from prefect deployment run output." >&2
        return 1
    fi

    echo "[verify-phase2] Waiting for Prefect flow run '${flow_run_id}' to reach COMPLETED..." >&2
    local elapsed=0
    local timeout_secs=180
    while (( elapsed < timeout_secs )); do
        local fr_json
        fr_json="$(curl -fsS "http://127.0.0.1:${PREFECT_PORT}/api/flow_runs/${flow_run_id}")"
        local state_type
        state_type="$(FR_JSON="${fr_json}" python3 -c 'import json, os; print(json.loads(os.environ["FR_JSON"]).get("state_type", ""))')"
        if [[ "${state_type}" == "COMPLETED" ]]; then
            echo "[verify-phase2] Prefect flow run '${flow_run_id}' reached COMPLETED." >&2
            printf '%s\n' "${flow_run_id}"
            return 0
        fi
        if [[ "${state_type}" == "FAILED" || "${state_type}" == "CRASHED" || "${state_type}" == "CANCELLED" ]]; then
            echo "[verify-phase2] ERROR: Prefect flow run '${flow_run_id}' ended in state '${state_type}'." >&2
            "${COMPOSE[@]}" logs --tail=80 prefect-worker >&2 || true
            return 1
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase2] ERROR: Timed out waiting for Prefect flow run '${flow_run_id}'." >&2
    "${COMPOSE[@]}" logs --tail=80 prefect-worker >&2 || true
    return 1
}

verify_prefect_flow_run_completed_with_tasks() {
    local flow_run_id="$1"
    local fr_json
    fr_json="$(curl -fsS "http://127.0.0.1:${PREFECT_PORT}/api/flow_runs/${flow_run_id}")"
    local tr_json
    tr_json="$(curl -fsS -X POST "http://127.0.0.1:${PREFECT_PORT}/api/task_runs/filter" \
        -H "Content-Type: application/json" \
        -d "{\"flow_runs\": {\"id\": {\"any_\": [\"${flow_run_id}\"]}}}")"

    FR_JSON="${fr_json}" TR_JSON="${tr_json}" python3 - <<'PY'
import json
import os
import sys

fr = json.loads(os.environ["FR_JSON"])
if fr.get("state_type") != "COMPLETED":
    print(f"Expected flow run COMPLETED, got {fr.get('state_type')}", file=sys.stderr)
    sys.exit(1)

tasks = json.loads(os.environ["TR_JSON"])
completed_names = [t.get("name", "") for t in tasks if t.get("state_type") == "COMPLETED"]
expected_prefixes = (
    "pull-versioned-data",
    "clean-and-validate-data",
    "train-and-log-model",
    "evaluate-and-promote-model",
)
for prefix in expected_prefixes:
    if not any(name.startswith(prefix) for name in completed_names):
        print(f"Missing completed Prefect task '{prefix}' in {completed_names}", file=sys.stderr)
        sys.exit(1)

print(f"[verify-phase2] Verified Prefect flow run {fr.get('id')} COMPLETED with 4 tasks.")
PY
}

get_mlflow_alias_json() {
    local alias_name="$1"
    curl -fsS "http://127.0.0.1:${MLFLOW_PORT}/api/2.0/mlflow/registered-models/alias?name=${MODEL_NAME}&alias=${alias_name}"
}

verify_champion_registry_and_traceability() {
    local champion_json
    champion_json="$(get_mlflow_alias_json "champion")"
    local run_id
    local version
    read -r version run_id < <(CHAMPION_JSON="${champion_json}" python3 -c '
import json, os
mv = json.loads(os.environ["CHAMPION_JSON"])["model_version"]
print(mv["version"], mv["run_id"])
')

    if [[ -z "${version}" || -z "${run_id}" ]]; then
        echo "[verify-phase2] ERROR: Could not resolve champion version/run_id from MLflow." >&2
        return 1
    fi

    local run_json
    run_json="$(curl -fsS "http://127.0.0.1:${MLFLOW_PORT}/api/2.0/mlflow/runs/get?run_id=${run_id}")"
    RUN_JSON="${run_json}" CHAMPION_VERSION="${version}" python3 - <<'PY'
import json
import os
import re
import sys
from pathlib import Path

payload = json.loads(os.environ["RUN_JSON"])
run = payload["run"]
data = run["data"]
metrics = {m["key"]: float(m["value"]) for m in data.get("metrics", [])}
tags = {t["key"]: t["value"] for t in data.get("tags", [])}

for required_metric in ("accuracy", "f1_macro", "roc_auc"):
    if required_metric not in metrics:
        print(f"Missing metric '{required_metric}' in champion run", file=sys.stderr)
        sys.exit(1)

expected_dvc_md5 = re.search(
    r"(?m)^\s*-?\s*md5:\s*([0-9a-f]{32})\s*$",
    Path("data/raw/breast_cancer.csv.dvc").read_text(encoding="utf-8"),
).group(1)

if tags.get("data_dvc_md5") != expected_dvc_md5:
    print(f"Champion tag data_dvc_md5 mismatch: {tags.get('data_dvc_md5')} != {expected_dvc_md5}", file=sys.stderr)
    sys.exit(1)

for req_tag in ("data_sha256", "dataset_path", "git_commit"):
    if not tags.get(req_tag):
        print(f"Missing traceability tag '{req_tag}' on champion run", file=sys.stderr)
        sys.exit(1)

print(
    f"[verify-phase2] Verified MLflow champion v{os.environ['CHAMPION_VERSION']} "
    f"(run_id={run['info']['run_id']}, data_dvc_md5={tags['data_dvc_md5']}, metrics={metrics})"
)
PY
}

verify_minio_mlflow_artifacts() {
    local run_id="$1"
    local mc_image
    local network_name
    mc_image="$(resolve_mc_image)"
    network_name="$(resolve_network_name)"

    local listing
    listing="$(docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
        -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
        -e MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
        "${mc_image}" \
        -ec 'mc alias set verify http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null && mc ls --recursive "verify/${MINIO_MLFLOW_BUCKET}"')"

    if ! printf '%s\n' "${listing}" | grep -q "${run_id}"; then
        echo "[verify-phase2] ERROR: No artifacts for champion run_id '${run_id}' in '${MINIO_MLFLOW_BUCKET}'." >&2
        return 1
    fi
    if ! printf '%s\n' "${listing}" | grep -q "MLmodel"; then
        echo "[verify-phase2] ERROR: MLmodel artifact not found in '${MINIO_MLFLOW_BUCKET}'." >&2
        return 1
    fi
    echo "[verify-phase2] Verified physical MLmodel artifacts in MinIO '${MINIO_MLFLOW_BUCKET}' for run_id=${run_id}."
}

echo "[verify-phase2] Step 1/8: Building and starting full Phase 2 stack..."
"${COMPOSE[@]}" up -d --build
wait_for_stack

echo "[verify-phase2] Step 2/8: Verifying MinIO 'dvc-storage' bucket and credential isolation..."
verify_dvc_minio_bucket_and_isolation

echo "[verify-phase2] Step 3/8: Verifying DVC push -> local delete -> cold dvc pull cycle..."
verify_dvc_push_cold_pull_and_integrity

echo "[verify-phase2] Step 4/8: Verifying Prefect UI/API availability and active deployment..."
verify_prefect_api_and_deployment

echo "[verify-phase2] Step 5/8: Triggering automated Prefect training deployment..."
PRIMARY_FLOW_RUN_ID="$(trigger_and_wait_prefect_run)"
verify_prefect_flow_run_completed_with_tasks "${PRIMARY_FLOW_RUN_ID}"

echo "[verify-phase2] Step 6/8: Verifying MLflow Model Registry champion, DVC traceability, and MinIO artifacts..."
verify_champion_registry_and_traceability
CHAMPION_JSON_BEFORE="$(get_mlflow_alias_json "champion")"
read -r CHAMPION_VERSION_BEFORE CHAMPION_RUN_ID_BEFORE < <(CHAMPION_JSON="${CHAMPION_JSON_BEFORE}" python3 -c '
import json, os
mv = json.loads(os.environ["CHAMPION_JSON"])["model_version"]
print(mv["version"], mv["run_id"])
')
verify_minio_mlflow_artifacts "${CHAMPION_RUN_ID_BEFORE}"

echo "[verify-phase2] Step 7/8: Running degraded challenger flow to verify champion protection against regressions..."
CHALLENGER_FLOW_RUN_ID="$(trigger_and_wait_prefect_run -p n_estimators=1 -p max_depth=1 -p random_state=42)"
verify_prefect_flow_run_completed_with_tasks "${CHALLENGER_FLOW_RUN_ID}"

CHAMPION_JSON_AFTER="$(get_mlflow_alias_json "champion")"
VERSIONS_JSON="$(curl -fsS "http://127.0.0.1:${MLFLOW_PORT}/api/2.0/mlflow/model-versions/search?filter=name%3D%27${MODEL_NAME}%27")"
CHAMPION_VERSION_BEFORE="${CHAMPION_VERSION_BEFORE}" \
CHAMPION_JSON_AFTER="${CHAMPION_JSON_AFTER}" \
VERSIONS_JSON="${VERSIONS_JSON}" \
python3 - <<'PY'
import json
import os
import sys

before_v = os.environ["CHAMPION_VERSION_BEFORE"]
after_mv = json.loads(os.environ["CHAMPION_JSON_AFTER"])["model_version"]
after_v = str(after_mv["version"])

if after_v != before_v:
    print(f"REGRESSION: champion changed from v{before_v} to v{after_v} after degraded challenger!", file=sys.stderr)
    sys.exit(1)

versions = json.loads(os.environ["VERSIONS_JSON"]).get("model_versions", [])
latest = max(versions, key=lambda mv: int(mv["version"]))
if int(latest["version"]) <= int(before_v):
    print(f"Expected a newer challenger version > v{before_v}, latest is v{latest['version']}", file=sys.stderr)
    sys.exit(1)

tags = {t["key"]: t["value"] for t in latest.get("tags", [])}
decision = tags.get("promotion_decision", "")
if not decision.startswith("rejected_"):
    print(f"Expected degraded challenger v{latest['version']} to be rejected, got decision='{decision}'", file=sys.stderr)
    sys.exit(1)

print(
    f"[verify-phase2] Verified champion protection: incumbent v{after_v} retained; "
    f"degraded challenger v{latest['version']} marked '{decision}'."
)
PY

echo "[verify-phase2] Step 8/8: Verifying persistence across 'docker compose down' and 'docker compose up -d'..."
"${COMPOSE[@]}" down
"${COMPOSE[@]}" up -d
wait_for_stack

verify_prefect_api_and_deployment
verify_prefect_flow_run_completed_with_tasks "${PRIMARY_FLOW_RUN_ID}"
verify_prefect_flow_run_completed_with_tasks "${CHALLENGER_FLOW_RUN_ID}"
verify_dvc_objects_in_minio
verify_champion_registry_and_traceability
verify_minio_mlflow_artifacts "${CHAMPION_RUN_ID_BEFORE}"

CHAMPION_VERSION_PERSISTED="$(get_mlflow_alias_json "champion" | python3 -c 'import json, sys; print(json.load(sys.stdin)["model_version"]["version"])')"
if [[ "${CHAMPION_VERSION_PERSISTED}" != "${CHAMPION_VERSION_BEFORE}" ]]; then
    echo "[verify-phase2] ERROR: Champion version changed after restart (${CHAMPION_VERSION_PERSISTED} != ${CHAMPION_VERSION_BEFORE})." >&2
    exit 1
fi

echo "[verify-phase2] SUCCESS: All Phase 2 checks passed (including champion protection and persistence after restart)."
