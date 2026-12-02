#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[verify-phase3] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
    echo "[verify-phase3] ERROR: Missing ${COMPOSE_FILE}." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")

MLFLOW_PORT="${MLFLOW_PORT:-5000}"
PREFECT_PORT="${PREFECT_PORT:-4200}"
SERVING_PORT="${SERVING_PORT:-8000}"
MODEL_NAME="${SERVING_MODEL_NAME:-breast-cancer-classifier}"
MODEL_ALIAS="${SERVING_MODEL_ALIAS:-champion}"
DEPLOYMENT_FQN="training-pipeline/breast-cancer-training"

MLFLOW_URL="http://127.0.0.1:${MLFLOW_PORT}"
PREFECT_URL="http://127.0.0.1:${PREFECT_PORT}"
SERVING_URL="http://127.0.0.1:${SERVING_PORT}"

MAX_SERVING_IMAGE_MB="${MAX_SERVING_IMAGE_MB:-900}"
MAX_LATENCY_MS="${MAX_LATENCY_MS:-2000}"

TMP_DIR="$(mktemp -d)"
MLFLOW_STOPPED_FOR_TEST=0

cleanup() {
    local exit_code=$?
    if [[ "${MLFLOW_STOPPED_FOR_TEST}" -eq 1 ]]; then
        echo "[verify-phase3] Cleanup: restoring stopped 'mlflow' service..." >&2
        "${COMPOSE[@]}" start mlflow >/dev/null 2>&1 || true
        MLFLOW_STOPPED_FOR_TEST=0
    fi
    rm -rf "${TMP_DIR}"
    exit "${exit_code}"
}
trap cleanup EXIT

wait_for_healthy() {
    local service="$1"
    local timeout_secs="${2:-180}"
    local elapsed=0

    echo "[verify-phase3] Waiting for service '${service}' to become healthy..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local status
            status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${cid}")"
            if [[ "${status}" == "healthy" ]]; then
                echo "[verify-phase3] Service '${service}' is healthy."
                return 0
            fi
            if [[ "${status}" == "exited" || "${status}" == "dead" ]]; then
                echo "[verify-phase3] ERROR: Service '${service}' entered state '${status}'." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase3] ERROR: Timed out waiting for '${service}' to become healthy." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

wait_for_exit_zero() {
    local service="$1"
    local timeout_secs="${2:-120}"
    local elapsed=0

    echo "[verify-phase3] Waiting for one-shot service '${service}' to complete with exit code 0..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -a -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}:{{.State.ExitCode}}' "${cid}")"
            if [[ "${state}" == "exited:0" ]]; then
                echo "[verify-phase3] Service '${service}' completed with exit code 0."
                return 0
            fi
            if [[ "${state}" == exited:* && "${state}" != "exited:0" ]]; then
                echo "[verify-phase3] ERROR: Service '${service}' failed (${state})." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[verify-phase3] ERROR: Timed out waiting for '${service}' to exit 0." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

get_serving_container_id() {
    local cid
    cid="$("${COMPOSE[@]}" ps -q serving)"
    if [[ -z "${cid}" ]]; then
        echo "[verify-phase3] ERROR: Could not resolve running container ID for service 'serving'." >&2
        return 1
    fi
    printf '%s\n' "${cid}"
}

get_serving_restart_count() {
    local cid
    cid="$(get_serving_container_id)"
    docker inspect --format '{{.RestartCount}}' "${cid}"
}

get_mlflow_alias_http_code() {
    local alias_name="${1:-${MODEL_ALIAS}}"
    local out_file="${2:-/dev/null}"
    curl -sS -o "${out_file}" -w '%{http_code}' \
        "${MLFLOW_URL}/api/2.0/mlflow/registered-models/alias?name=${MODEL_NAME}&alias=${alias_name}" || true
}

get_mlflow_alias_json() {
    local alias_name="${1:-${MODEL_ALIAS}}"
    curl -fsS "${MLFLOW_URL}/api/2.0/mlflow/registered-models/alias?name=${MODEL_NAME}&alias=${alias_name}"
}

ensure_dvc_data_available() {
    if [[ -f "data/raw/breast_cancer.csv" ]]; then
        echo "[verify-phase3] Local raw dataset found; pushing to DVC remote to ensure MinIO availability..."
        "${COMPOSE[@]}" exec -T prefect-worker sh -c \
            'AWS_ACCESS_KEY_ID="$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$DVC_S3_SECRET_KEY" AWS_EC2_METADATA_DISABLED=true dvc push data/raw/breast_cancer.csv.dvc' \
            >/dev/null 2>&1 || true
    else
        echo "[verify-phase3] Local raw dataset missing; pulling from DVC remote..."
        "${COMPOSE[@]}" exec -T prefect-worker sh -c \
            'AWS_ACCESS_KEY_ID="$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$DVC_S3_SECRET_KEY" AWS_EC2_METADATA_DISABLED=true dvc pull data/raw/breast_cancer.csv.dvc' \
            >/dev/null 2>&1 || true
    fi
}

trigger_and_wait_prefect_run() {
    local extra_args=("$@")
    local run_output
    run_output="$("${COMPOSE[@]}" exec -T prefect-worker prefect deployment run "${DEPLOYMENT_FQN}" ${extra_args[@]+"${extra_args[@]}"})"
    printf '%s\n' "${run_output}" >&2

    local flow_run_id
    flow_run_id="$(printf '%s\n' "${run_output}" | sed -nE 's/.*UUID:[[:space:]]*([0-9a-fA-F-]{36}).*/\1/p' | head -n 1)"
    if [[ -z "${flow_run_id}" ]]; then
        echo "[verify-phase3] ERROR: Could not parse flow_run_id from prefect deployment run output." >&2
        return 1
    fi

    echo "[verify-phase3] Waiting for Prefect flow run '${flow_run_id}' to reach COMPLETED..." >&2
    local elapsed=0
    local timeout_secs=240
    while (( elapsed < timeout_secs )); do
        local fr_json
        fr_json="$(curl -fsS "${PREFECT_URL}/api/flow_runs/${flow_run_id}")"
        local state_type
        state_type="$(FR_JSON="${fr_json}" python3 -c 'import json, os; print(json.loads(os.environ["FR_JSON"]).get("state_type", ""))')"
        if [[ "${state_type}" == "COMPLETED" ]]; then
            echo "[verify-phase3] Prefect flow run '${flow_run_id}' reached COMPLETED." >&2
            printf '%s\n' "${flow_run_id}"
            return 0
        fi
        if [[ "${state_type}" == "FAILED" || "${state_type}" == "CRASHED" || "${state_type}" == "CANCELLED" ]]; then
            echo "[verify-phase3] ERROR: Prefect flow run '${flow_run_id}' ended in state '${state_type}'." >&2
            "${COMPOSE[@]}" logs --tail=80 prefect-worker >&2 || true
            return 1
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase3] ERROR: Timed out waiting for Prefect flow run '${flow_run_id}'." >&2
    "${COMPOSE[@]}" logs --tail=80 prefect-worker >&2 || true
    return 1
}

wait_for_serving_live() {
    local timeout_secs="${1:-180}"
    local expected_max_restarts="${2:-}"
    local elapsed=0

    echo "[verify-phase3] Waiting for serving '/health/live' to return HTTP 200..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q serving)"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}' "${cid}")"
            if [[ "${state}" == "exited" || "${state}" == "dead" ]]; then
                echo "[verify-phase3] ERROR: Service 'serving' entered state '${state}' while waiting for /health/live." >&2
                "${COMPOSE[@]}" logs --tail=80 serving >&2 || true
                return 1
            fi
            if [[ -n "${expected_max_restarts}" ]]; then
                local restarts
                restarts="$(docker inspect --format '{{.RestartCount}}' "${cid}")"
                if (( restarts > expected_max_restarts )); then
                    echo "[verify-phase3] ERROR: Service 'serving' restarted unexpectedly (RestartCount=${restarts} > ${expected_max_restarts})." >&2
                    "${COMPOSE[@]}" logs --tail=80 serving >&2 || true
                    return 1
                fi
            fi
        fi

        local code
        code="$(curl -sS -o "${TMP_DIR}/live.json" -w '%{http_code}' "${SERVING_URL}/health/live" 2>/dev/null || true)"
        if [[ "${code}" == "200" ]]; then
            echo "[verify-phase3] Serving '/health/live' returned HTTP 200."
            return 0
        fi

        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[verify-phase3] ERROR: Timed out waiting for serving '/health/live' to return HTTP 200." >&2
    "${COMPOSE[@]}" logs --tail=80 serving >&2 || true
    return 1
}

ensure_champion_model_exists() {
    local alias_file="${TMP_DIR}/mlflow_alias_check.json"
    local alias_code
    alias_code="$(get_mlflow_alias_http_code "${MODEL_ALIAS}" "${alias_file}")"

    if [[ "${alias_code}" == "200" ]]; then
        echo "[verify-phase3] MLflow already has '${MODEL_NAME}@${MODEL_ALIAS}' registered."
        return 0
    fi

    echo "[verify-phase3] No '${MODEL_NAME}@${MODEL_ALIAS}' found in MLflow (HTTP ${alias_code}); bootstrapping via Prefect..."
    ensure_dvc_data_available

    local flow_run_id
    flow_run_id="$(trigger_and_wait_prefect_run)"
    echo "[verify-phase3] Bootstrap Prefect training run '${flow_run_id}' completed."

    alias_code="$(get_mlflow_alias_http_code "${MODEL_ALIAS}" "${alias_file}")"
    if [[ "${alias_code}" != "200" ]]; then
        echo "[verify-phase3] ERROR: '${MODEL_NAME}@${MODEL_ALIAS}' still unavailable after training (HTTP ${alias_code})." >&2
        return 1
    fi

    # If serving started before the first champion existed, trigger reload once live.
    wait_for_serving_live 180
    local health_code
    health_code="$(curl -sS -o /dev/null -w '%{http_code}' "${SERVING_URL}/health" || true)"
    if [[ "${health_code}" != "200" ]]; then
        echo "[verify-phase3] Triggering POST /model/reload on serving after champion bootstrap..."
        local reload_code
        reload_code="$(curl -sS -X POST -o "${TMP_DIR}/reload.json" -w '%{http_code}' "${SERVING_URL}/model/reload" || true)"
        if [[ "${reload_code}" != "200" ]]; then
            echo "[verify-phase3] ERROR: POST /model/reload returned HTTP ${reload_code}: $(cat "${TMP_DIR}/reload.json")" >&2
            return 1
        fi
    fi
}

audit_serving_security_and_image() {
    echo "[verify-phase3] Auditing serving container user, environment isolation, and image size..."

    local serving_uid serving_user
    serving_uid="$("${COMPOSE[@]}" exec -T serving id -u)"
    serving_user="$("${COMPOSE[@]}" exec -T serving id -un)"
    if [[ ! "${serving_uid}" =~ ^[0-9]+$ || "${serving_uid}" == "0" ]]; then
        echo "[verify-phase3] ERROR: serving container must run as non-root (got uid=${serving_uid}, user=${serving_user})." >&2
        return 1
    fi
    echo "[verify-phase3] Verified serving runs as non-root user '${serving_user}' (uid=${serving_uid})."

    local serving_env
    serving_env="$("${COMPOSE[@]}" exec -T serving env)"
    if ! printf '%s\n' "${serving_env}" | grep -qx "MLFLOW_TRACKING_URI=http://mlflow:5000"; then
        echo "[verify-phase3] ERROR: serving container missing MLFLOW_TRACKING_URI=http://mlflow:5000." >&2
        return 1
    fi

    local forbidden_vars
    forbidden_vars="$(printf '%s\n' "${serving_env}" | awk -F= '/^(AWS_|MINIO_|MLFLOW_S3_|DVC_S3_|POSTGRES_)/ {print $1}' || true)"
    if [[ -n "${forbidden_vars}" ]]; then
        echo "[verify-phase3] ERROR: serving container exposes forbidden environment variables:" >&2
        printf '%s\n' "${forbidden_vars}" >&2
        return 1
    fi
    echo "[verify-phase3] Verified serving env has MLFLOW_TRACKING_URI=http://mlflow:5000 and zero forbidden credentials."

    local serving_cid serving_image_ref image_size_bytes
    serving_cid="$(get_serving_container_id)"
    serving_image_ref="$(docker inspect --format '{{.Config.Image}}' "${serving_cid}")"
    if [[ -z "${serving_image_ref}" ]]; then
        serving_image_ref="$(docker inspect --format '{{.Image}}' "${serving_cid}")"
    fi
    image_size_bytes="$(docker image inspect --format '{{.Size}}' "${serving_image_ref}")"

    IMAGE_SIZE_BYTES="${image_size_bytes}" MAX_MB="${MAX_SERVING_IMAGE_MB}" IMAGE_ID="${serving_image_ref}" python3 - <<'PY'
import os
import sys

size_bytes = int(os.environ["IMAGE_SIZE_BYTES"])
max_mb = float(os.environ["MAX_MB"])
size_mb = size_bytes / (1024 * 1024)
image_id = os.environ["IMAGE_ID"]

print(f"[verify-phase3] Built serving image ({image_id[:19]}) size: {size_mb:.2f} MB (limit: < {max_mb:.0f} MB).")
if size_mb >= max_mb:
    print(
        f"[verify-phase3] ERROR: serving image size {size_mb:.2f} MB exceeds limit {max_mb:.0f} MB.",
        file=sys.stderr,
    )
    sys.exit(1)
PY
}

verify_health_matches_mlflow_champion() {
    local expected_version="${1:-}"
    local expected_run_id="${2:-}"

    local health_file="${TMP_DIR}/health.json"
    local health_code
    health_code="$(curl -sS -o "${health_file}" -w '%{http_code}' "${SERVING_URL}/health")"
    if [[ "${health_code}" != "200" ]]; then
        echo "[verify-phase3] ERROR: GET /health returned HTTP ${health_code} (expected 200): $(cat "${health_file}")" >&2
        return 1
    fi

    local champion_json
    champion_json="$(get_mlflow_alias_json "${MODEL_ALIAS}")"

    HEALTH_FILE="${health_file}" \
    CHAMPION_JSON="${champion_json}" \
    MODEL_NAME="${MODEL_NAME}" \
    MODEL_ALIAS="${MODEL_ALIAS}" \
    EXPECTED_VERSION="${expected_version}" \
    EXPECTED_RUN_ID="${expected_run_id}" \
    python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

health = json.loads(Path(os.environ["HEALTH_FILE"]).read_text(encoding="utf-8"))
champion_mv = json.loads(os.environ["CHAMPION_JSON"])["model_version"]

live_version = str(champion_mv["version"])
live_run_id = str(champion_mv["run_id"])
expected_name = os.environ["MODEL_NAME"]
expected_alias = os.environ["MODEL_ALIAS"]
expected_version = os.environ["EXPECTED_VERSION"]
expected_run_id = os.environ["EXPECTED_RUN_ID"]

if health.get("status") != "ok":
    print(f"Expected health status=='ok', got {health.get('status')!r}", file=sys.stderr)
    sys.exit(1)
if health.get("model_loaded") is not True:
    print(f"Expected model_loaded==True, got {health.get('model_loaded')!r}", file=sys.stderr)
    sys.exit(1)
if health.get("model_name") != expected_name:
    print(f"model_name mismatch: {health.get('model_name')!r} != {expected_name!r}", file=sys.stderr)
    sys.exit(1)
if health.get("model_alias") != expected_alias:
    print(f"model_alias mismatch: {health.get('model_alias')!r} != {expected_alias!r}", file=sys.stderr)
    sys.exit(1)
if str(health.get("model_version")) != live_version:
    print(
        f"model_version mismatch vs MLflow champion: {health.get('model_version')!r} != {live_version!r}",
        file=sys.stderr,
    )
    sys.exit(1)
if health.get("run_id") != live_run_id:
    print(
        f"run_id mismatch vs MLflow champion: {health.get('run_id')!r} != {live_run_id!r}",
        file=sys.stderr,
    )
    sys.exit(1)
if expected_version and str(health.get("model_version")) != expected_version:
    print(
        f"model_version changed unexpectedly: {health.get('model_version')!r} != {expected_version!r}",
        file=sys.stderr,
    )
    sys.exit(1)
if expected_run_id and health.get("run_id") != expected_run_id:
    print(
        f"run_id changed unexpectedly: {health.get('run_id')!r} != {expected_run_id!r}",
        file=sys.stderr,
    )
    sys.exit(1)

print(
    f"[verify-phase3] Verified GET /health (200): status=ok, model={expected_name}@{expected_alias}, "
    f"version={live_version}, run_id={live_run_id}, data_dvc_md5={health.get('data_dvc_md5')}"
)
PY
}

generate_inference_payloads() {
    if [[ ! -f "data/raw/breast_cancer.csv" ]]; then
        ensure_dvc_data_available
    fi

    TMP_DIR="${TMP_DIR}" python3 - <<'PY'
import csv
import json
import os
from pathlib import Path

FEATURE_COLUMNS = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
)

# Realistic Wisconsin Breast Cancer fallback rows (malignant-like and benign-like)
FALLBACK_ROWS = [
    {
        "mean radius": 17.99,
        "mean texture": 10.38,
        "mean perimeter": 122.8,
        "mean area": 1001.0,
        "mean smoothness": 0.1184,
        "mean compactness": 0.2776,
        "mean concavity": 0.3001,
        "mean concave points": 0.1471,
        "mean symmetry": 0.2419,
        "mean fractal dimension": 0.07871,
        "radius error": 1.095,
        "texture error": 0.9053,
        "perimeter error": 8.589,
        "area error": 153.4,
        "smoothness error": 0.006399,
        "compactness error": 0.04904,
        "concavity error": 0.05373,
        "concave points error": 0.01587,
        "symmetry error": 0.03003,
        "fractal dimension error": 0.006193,
        "worst radius": 25.38,
        "worst texture": 17.33,
        "worst perimeter": 184.6,
        "worst area": 2019.0,
        "worst smoothness": 0.1622,
        "worst compactness": 0.6656,
        "worst concavity": 0.7119,
        "worst concave points": 0.2654,
        "worst symmetry": 0.4601,
        "worst fractal dimension": 0.1189,
    },
    {
        "mean radius": 13.54,
        "mean texture": 14.36,
        "mean perimeter": 87.46,
        "mean area": 566.3,
        "mean smoothness": 0.09779,
        "mean compactness": 0.08129,
        "mean concavity": 0.06664,
        "mean concave points": 0.04781,
        "mean symmetry": 0.1885,
        "mean fractal dimension": 0.05766,
        "radius error": 0.2699,
        "texture error": 0.7886,
        "perimeter error": 2.058,
        "area error": 23.56,
        "smoothness error": 0.008462,
        "compactness error": 0.0146,
        "concavity error": 0.02387,
        "concave points error": 0.01315,
        "symmetry error": 0.0198,
        "fractal dimension error": 0.0023,
        "worst radius": 15.11,
        "worst texture": 19.26,
        "worst perimeter": 99.7,
        "worst area": 711.2,
        "worst smoothness": 0.144,
        "worst compactness": 0.1773,
        "worst concavity": 0.239,
        "worst concave points": 0.1288,
        "worst symmetry": 0.2977,
        "worst fractal dimension": 0.07259,
    },
]

csv_path = Path("data/raw/breast_cancer.csv")
selected_rows = []
source_label = "fallback"

if csv_path.is_file():
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames and all(col in reader.fieldnames for col in FEATURE_COLUMNS):
            row_class_0 = None
            row_class_1 = None
            first_two = []
            for raw_row in reader:
                features = {col: float(raw_row[col]) for col in FEATURE_COLUMNS}
                if len(first_two) < 2:
                    first_two.append(features)
                target_val = raw_row.get("target")
                if target_val in ("0", "0.0") and row_class_0 is None:
                    row_class_0 = features
                elif target_val in ("1", "1.0") and row_class_1 is None:
                    row_class_1 = features
                if row_class_0 is not None and row_class_1 is not None:
                    break
            if row_class_0 is not None and row_class_1 is not None:
                selected_rows = [row_class_0, row_class_1]
                source_label = str(csv_path)
            elif len(first_two) == 2:
                selected_rows = first_two
                source_label = str(csv_path)

if len(selected_rows) < 2:
    selected_rows = FALLBACK_ROWS

row0_canonical = selected_rows[0]
row1_canonical = selected_rows[1]
row1_snake = {k.replace(" ", "_"): v for k, v in row1_canonical.items()}

tmp_dir = Path(os.environ["TMP_DIR"])
(tmp_dir / "predict_canonical.json").write_text(
    json.dumps({"features": row0_canonical}), encoding="utf-8"
)
(tmp_dir / "predict_snake.json").write_text(
    json.dumps({"features": row1_snake}), encoding="utf-8"
)
(tmp_dir / "predict_batch.json").write_text(
    json.dumps({"instances": [row0_canonical, row1_snake]}), encoding="utf-8"
)
(tmp_dir / "base_features.json").write_text(
    json.dumps(row0_canonical), encoding="utf-8"
)

print(f"[verify-phase3] Prepared real inference payloads from: {source_label}.")
PY
}

verify_single_prediction() {
    local label="$1"
    local payload_file="$2"
    local expected_version="$3"
    local expected_run_id="$4"

    local resp_file="${TMP_DIR}/resp_${label}.json"
    local meta
    meta="$(curl -sS -X POST "${SERVING_URL}/predict" \
        -H "Content-Type: application/json" \
        --data-binary "@${payload_file}" \
        -o "${resp_file}" \
        -w '%{http_code} %{time_total}')"

    local http_code time_total
    read -r http_code time_total <<< "${meta}"

    if [[ "${http_code}" != "200" ]]; then
        echo "[verify-phase3] ERROR: POST /predict (${label}) returned HTTP ${http_code}: $(cat "${resp_file}")" >&2
        return 1
    fi

    RESP_FILE="${resp_file}" \
    LABEL="${label}" \
    EXPECTED_VERSION="${expected_version}" \
    EXPECTED_RUN_ID="${expected_run_id}" \
    CLIENT_TIME_SECS="${time_total}" \
    MAX_LATENCY_MS="${MAX_LATENCY_MS}" \
    python3 - <<'PY'
import json
import math
import os
import sys
from pathlib import Path

body = json.loads(Path(os.environ["RESP_FILE"]).read_text(encoding="utf-8"))
label = os.environ["LABEL"]
expected_version = os.environ["EXPECTED_VERSION"]
expected_run_id = os.environ["EXPECTED_RUN_ID"]
client_ms = float(os.environ["CLIENT_TIME_SECS"]) * 1000.0
max_ms = float(os.environ["MAX_LATENCY_MS"])

pred = body.get("prediction")
if isinstance(pred, bool) or pred not in (0, 1):
    print(f"[{label}] Invalid prediction value: {pred!r}", file=sys.stderr)
    sys.exit(1)

expected_class_label = "malignant" if pred == 0 else "benign"
if body.get("predicted_label") != expected_class_label:
    print(
        f"[{label}] predicted_label mismatch: {body.get('predicted_label')!r} != {expected_class_label!r}",
        file=sys.stderr,
    )
    sys.exit(1)

probs = body.get("probabilities")
if not isinstance(probs, dict) or set(probs.keys()) != {"malignant", "benign"}:
    print(f"[{label}] Invalid probabilities mapping: {probs!r}", file=sys.stderr)
    sys.exit(1)

prob_sum = 0.0
for k, v in probs.items():
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0.0 <= v <= 1.0):
        print(f"[{label}] Invalid probability for '{k}': {v!r}", file=sys.stderr)
        sys.exit(1)
    prob_sum += float(v)

if abs(prob_sum - 1.0) > 1e-4:
    print(f"[{label}] Probabilities do not sum to ~1.0: sum={prob_sum}", file=sys.stderr)
    sys.exit(1)

if str(body.get("model_version")) != expected_version:
    print(
        f"[{label}] model_version mismatch: {body.get('model_version')!r} != {expected_version!r}",
        file=sys.stderr,
    )
    sys.exit(1)

if expected_run_id and body.get("run_id") != expected_run_id:
    print(
        f"[{label}] run_id mismatch: {body.get('run_id')!r} != {expected_run_id!r}",
        file=sys.stderr,
    )
    sys.exit(1)

latency_ms = body.get("latency_ms")
if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)) or latency_ms >= max_ms:
    print(f"[{label}] Invalid or high server latency_ms={latency_ms!r} (limit < {max_ms})", file=sys.stderr)
    sys.exit(1)

if client_ms >= max_ms:
    print(f"[{label}] High client round-trip latency {client_ms:.2f} ms (limit < {max_ms})", file=sys.stderr)
    sys.exit(1)

print(
    f"[verify-phase3] Verified POST /predict ({label}): prediction={pred} ({expected_class_label}), "
    f"probs={probs}, version={body['model_version']}, latency_ms={latency_ms} (rtt={client_ms:.1f}ms)."
)
PY
}

verify_batch_prediction() {
    local payload_file="$1"
    local expected_version="$2"
    local expected_run_id="$3"

    local resp_file="${TMP_DIR}/resp_batch.json"
    local meta
    meta="$(curl -sS -X POST "${SERVING_URL}/predict/batch" \
        -H "Content-Type: application/json" \
        --data-binary "@${payload_file}" \
        -o "${resp_file}" \
        -w '%{http_code} %{time_total}')"

    local http_code time_total
    read -r http_code time_total <<< "${meta}"

    if [[ "${http_code}" != "200" ]]; then
        echo "[verify-phase3] ERROR: POST /predict/batch returned HTTP ${http_code}: $(cat "${resp_file}")" >&2
        return 1
    fi

    RESP_FILE="${resp_file}" \
    EXPECTED_VERSION="${expected_version}" \
    EXPECTED_RUN_ID="${expected_run_id}" \
    CLIENT_TIME_SECS="${time_total}" \
    MAX_LATENCY_MS="${MAX_LATENCY_MS}" \
    python3 - <<'PY'
import json
import math
import os
import sys
from pathlib import Path

body = json.loads(Path(os.environ["RESP_FILE"]).read_text(encoding="utf-8"))
expected_version = os.environ["EXPECTED_VERSION"]
expected_run_id = os.environ["EXPECTED_RUN_ID"]
client_ms = float(os.environ["CLIENT_TIME_SECS"]) * 1000.0
max_ms = float(os.environ["MAX_LATENCY_MS"])

if body.get("count") != 2:
    print(f"[batch] Expected count==2, got {body.get('count')!r}", file=sys.stderr)
    sys.exit(1)

preds = body.get("predictions")
if not isinstance(preds, list) or len(preds) != 2:
    print(f"[batch] Expected 2 predictions, got {preds!r}", file=sys.stderr)
    sys.exit(1)

for idx, item in enumerate(preds):
    pred = item.get("prediction")
    if isinstance(pred, bool) or pred not in (0, 1):
        print(f"[batch[{idx}]] Invalid prediction: {pred!r}", file=sys.stderr)
        sys.exit(1)
    expected_label = "malignant" if pred == 0 else "benign"
    if item.get("predicted_label") != expected_label:
        print(
            f"[batch[{idx}]] predicted_label mismatch: {item.get('predicted_label')!r} != {expected_label!r}",
            file=sys.stderr,
        )
        sys.exit(1)
    probs = item.get("probabilities")
    if not isinstance(probs, dict) or set(probs.keys()) != {"malignant", "benign"}:
        print(f"[batch[{idx}]] Invalid probabilities: {probs!r}", file=sys.stderr)
        sys.exit(1)
    prob_sum = sum(float(v) for v in probs.values())
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in probs.values()):
        print(f"[batch[{idx}]] Out-of-range probability in {probs!r}", file=sys.stderr)
        sys.exit(1)
    if abs(prob_sum - 1.0) > 1e-4:
        print(f"[batch[{idx}]] Probabilities do not sum to ~1.0: sum={prob_sum}", file=sys.stderr)
        sys.exit(1)

if str(body.get("model_version")) != expected_version:
    print(
        f"[batch] model_version mismatch: {body.get('model_version')!r} != {expected_version!r}",
        file=sys.stderr,
    )
    sys.exit(1)

if expected_run_id and body.get("run_id") != expected_run_id:
    print(
        f"[batch] run_id mismatch: {body.get('run_id')!r} != {expected_run_id!r}",
        file=sys.stderr,
    )
    sys.exit(1)

latency_ms = body.get("latency_ms")
if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)) or latency_ms >= max_ms:
    print(f"[batch] Invalid or high server latency_ms={latency_ms!r} (limit < {max_ms})", file=sys.stderr)
    sys.exit(1)

if client_ms >= max_ms:
    print(f"[batch] High client round-trip latency {client_ms:.2f} ms (limit < {max_ms})", file=sys.stderr)
    sys.exit(1)

print(
    f"[verify-phase3] Verified POST /predict/batch: count=2, "
    f"labels={[p['predicted_label'] for p in preds]}, version={body['model_version']}, "
    f"latency_ms={latency_ms} (rtt={client_ms:.1f}ms)."
)
PY
}

verify_malformed_payloads() {
    local restarts_before
    restarts_before="$(get_serving_restart_count)"

    TMP_DIR="${TMP_DIR}" python3 - <<'PY'
import json
import os
from pathlib import Path

tmp_dir = Path(os.environ["TMP_DIR"])
base = json.loads((tmp_dir / "base_features.json").read_text(encoding="utf-8"))

missing_feature = dict(base)
missing_feature.pop("mean radius")

wrong_type = dict(base)
wrong_type["mean radius"] = "not-a-number"

bool_value = dict(base)
bool_value["mean radius"] = True

extra_feature = dict(base)
extra_feature["unexpected_feature"] = 1.23

cases = {
    "predict_missing_feature": ("/predict", json.dumps({"features": missing_feature})),
    "predict_wrong_type": ("/predict", json.dumps({"features": wrong_type})),
    "predict_boolean_value": ("/predict", json.dumps({"features": bool_value})),
    "predict_extra_feature": ("/predict", json.dumps({"features": extra_feature})),
    "predict_empty_body": ("/predict", "{}"),
    "predict_malformed_json": ("/predict", "{invalid"),
    "batch_empty_instances": ("/predict/batch", json.dumps({"instances": []})),
    "batch_missing_feature": ("/predict/batch", json.dumps({"instances": [missing_feature]})),
    "batch_wrong_type": ("/predict/batch", json.dumps({"instances": [wrong_type]})),
    "batch_boolean_value": ("/predict/batch", json.dumps({"instances": [bool_value]})),
    "batch_malformed_json": ("/predict/batch", "{invalid"),
}

manifest = []
for name, (endpoint, payload) in cases.items():
    pfile = tmp_dir / f"invalid_{name}.json"
    pfile.write_text(payload, encoding="utf-8")
    manifest.append({"name": name, "endpoint": endpoint, "file": str(pfile)})

(tmp_dir / "invalid_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
PY

    while IFS=$'\t' read -r case_name endpoint payload_file; do
        local resp_file="${TMP_DIR}/resp_${case_name}.json"
        local http_code
        http_code="$(curl -sS -X POST "${SERVING_URL}${endpoint}" \
            -H "Content-Type: application/json" \
            --data-binary "@${payload_file}" \
            -o "${resp_file}" \
            -w '%{http_code}')"

        if [[ "${http_code}" == "500" ]]; then
            echo "[verify-phase3] ERROR: Malformed case '${case_name}' (${endpoint}) triggered HTTP 500: $(cat "${resp_file}")" >&2
            return 1
        fi
        if [[ "${http_code}" != "422" ]]; then
            echo "[verify-phase3] ERROR: Malformed case '${case_name}' (${endpoint}) returned HTTP ${http_code} (expected 422): $(cat "${resp_file}")" >&2
            return 1
        fi
    done < <(TMP_DIR="${TMP_DIR}" python3 -c '
import json, os
from pathlib import Path
for item in json.loads((Path(os.environ["TMP_DIR"]) / "invalid_manifest.json").read_text(encoding="utf-8")):
    print(item["name"], item["endpoint"], item["file"], sep="\t")
')

    local serving_cid health_status restarts_after
    serving_cid="$(get_serving_container_id)"
    health_status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${serving_cid}")"
    restarts_after="$(get_serving_restart_count)"

    if [[ "${health_status}" != "healthy" ]]; then
        echo "[verify-phase3] ERROR: serving container is not healthy after malformed payload tests (state=${health_status})." >&2
        return 1
    fi
    if [[ "${restarts_after}" != "${restarts_before}" ]]; then
        echo "[verify-phase3] ERROR: serving container restarted during malformed payload tests (${restarts_before} -> ${restarts_after})." >&2
        return 1
    fi

    echo "[verify-phase3] Verified all 11 malformed/invalid payloads returned HTTP 422 (never 500) and serving stayed healthy with zero restarts."
}

verify_prometheus_metrics() {
    local expected_version="$1"
    local expected_run_id="$2"

    local headers_file="${TMP_DIR}/metrics.headers"
    local body_file="${TMP_DIR}/metrics.txt"
    local http_code
    http_code="$(curl -sS -D "${headers_file}" -o "${body_file}" -w '%{http_code}' "${SERVING_URL}/metrics")"

    if [[ "${http_code}" != "200" ]]; then
        echo "[verify-phase3] ERROR: GET /metrics returned HTTP ${http_code} (expected 200)." >&2
        return 1
    fi

    HEADERS_FILE="${headers_file}" \
    BODY_FILE="${body_file}" \
    MODEL_NAME="${MODEL_NAME}" \
    MODEL_ALIAS="${MODEL_ALIAS}" \
    EXPECTED_VERSION="${expected_version}" \
    EXPECTED_RUN_ID="${expected_run_id}" \
    python3 - <<'PY'
import os
import re
import sys
from pathlib import Path

headers = Path(os.environ["HEADERS_FILE"]).read_text(encoding="utf-8", errors="replace")
body = Path(os.environ["BODY_FILE"]).read_text(encoding="utf-8")

content_type = ""
for line in headers.splitlines():
    if line.lower().startswith("content-type:"):
        content_type = line.split(":", 1)[1].strip()
        break

if "text/plain" not in content_type.lower():
    print(f"Expected Content-Type containing 'text/plain', got {content_type!r}", file=sys.stderr)
    sys.exit(1)

required_tokens = (
    "http_requests_total",
    "http_request_duration_seconds",
    "inference_predictions_total",
    "inference_prediction_duration_seconds",
    "inference_errors_total",
    "model_info",
)
for token in required_tokens:
    if token not in body:
        print(f"Missing expected Prometheus metric '{token}' in /metrics output.", file=sys.stderr)
        sys.exit(1)

if not re.search(r"(?m)^model_loaded\s+1\.0\s*$", body):
    print("Expected 'model_loaded 1.0' gauge sample in /metrics output.", file=sys.stderr)
    sys.exit(1)

model_name = os.environ["MODEL_NAME"]
model_alias = os.environ["MODEL_ALIAS"]
expected_version = os.environ["EXPECTED_VERSION"]
expected_run_id = os.environ["EXPECTED_RUN_ID"]

model_info_lines = [line for line in body.splitlines() if line.startswith("model_info{")]
if not model_info_lines:
    print("Missing labeled 'model_info{...}' sample in /metrics output.", file=sys.stderr)
    sys.exit(1)

matched_info = any(
    f'model_name="{model_name}"' in line
    and f'model_alias="{model_alias}"' in line
    and f'model_version="{expected_version}"' in line
    and f'run_id="{expected_run_id}"' in line
    and line.rstrip().endswith("1.0")
    for line in model_info_lines
)
if not matched_info:
    print(
        f"model_info sample does not match champion metadata ({model_name}@{model_alias} v{expected_version} {expected_run_id}): "
        f"{model_info_lines}",
        file=sys.stderr,
    )
    sys.exit(1)

val_err_match = re.search(r'(?m)^inference_errors_total\{error_type="validation_error"\}\s+([0-9.eE+-]+)\s*$', body)
if not val_err_match or float(val_err_match.group(1)) < 1.0:
    print("Expected inference_errors_total{error_type=\"validation_error\"} >= 1.0 after Step 6.", file=sys.stderr)
    sys.exit(1)

print(
    f"[verify-phase3] Verified GET /metrics (200, Content-Type='{content_type}') with all required "
    f"Prometheus metrics, model_loaded=1.0, and champion model_info."
)
PY
}

verify_mlflow_outage_resilience_and_recovery() {
    local expected_version="$1"
    local expected_run_id="$2"

    echo "[verify-phase3] Stopping 'mlflow' to test in-memory inference resilience..."
    MLFLOW_STOPPED_FOR_TEST=1
    "${COMPOSE[@]}" stop mlflow

    local mlflow_cid mlflow_state
    mlflow_cid="$("${COMPOSE[@]}" ps -a -q mlflow)"
    mlflow_state="$(docker inspect --format '{{.State.Status}}' "${mlflow_cid}")"
    if [[ "${mlflow_state}" != "exited" ]]; then
        echo "[verify-phase3] ERROR: Expected 'mlflow' to be stopped (exited), got '${mlflow_state}'." >&2
        return 1
    fi

    # 8a: Already-loaded serving MUST still serve POST /predict with HTTP 200 from memory
    verify_single_prediction "mlflow_down_in_memory" "${TMP_DIR}/predict_canonical.json" "${expected_version}" "${expected_run_id}"

    # 8b: Recreate serving while MLflow is stopped (without restarting mlflow via --no-deps)
    echo "[verify-phase3] Recreating 'serving' while 'mlflow' is stopped to verify degraded mode without crash-loop..."
    "${COMPOSE[@]}" up -d --no-deps --force-recreate serving

    # Wait for startup retries to exhaust and /health/live to answer 200 with zero restarts
    wait_for_serving_live 180 0
    sleep 2

    local degraded_health_file="${TMP_DIR}/degraded_health.json"
    local degraded_health_code
    degraded_health_code="$(curl -sS -o "${degraded_health_file}" -w '%{http_code}' "${SERVING_URL}/health")"
    if [[ "${degraded_health_code}" != "503" ]]; then
        echo "[verify-phase3] ERROR: Expected GET /health HTTP 503 during MLflow outage cold-start, got ${degraded_health_code}: $(cat "${degraded_health_file}")" >&2
        return 1
    fi

    DEGRADED_HEALTH_FILE="${degraded_health_file}" python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

payload = json.loads(Path(os.environ["DEGRADED_HEALTH_FILE"]).read_text(encoding="utf-8"))
if payload.get("status") != "degraded":
    print(f"Expected status=='degraded', got {payload.get('status')!r}", file=sys.stderr)
    sys.exit(1)
if payload.get("model_loaded") is not False:
    print(f"Expected model_loaded==False, got {payload.get('model_loaded')!r}", file=sys.stderr)
    sys.exit(1)
print(f"[verify-phase3] Verified degraded GET /health (503): status=degraded, model_loaded=false.")
PY

    local degraded_pred_file="${TMP_DIR}/degraded_predict.json"
    local degraded_pred_code
    degraded_pred_code="$(curl -sS -X POST "${SERVING_URL}/predict" \
        -H "Content-Type: application/json" \
        --data-binary "@${TMP_DIR}/predict_canonical.json" \
        -o "${degraded_pred_file}" \
        -w '%{http_code}')"
    if [[ "${degraded_pred_code}" == "500" ]]; then
        echo "[verify-phase3] ERROR: POST /predict returned HTTP 500 during degraded mode: $(cat "${degraded_pred_file}")" >&2
        return 1
    fi
    if [[ "${degraded_pred_code}" != "503" ]]; then
        echo "[verify-phase3] ERROR: Expected POST /predict HTTP 503 during degraded mode, got ${degraded_pred_code}: $(cat "${degraded_pred_file}")" >&2
        return 1
    fi

    local restarts_during_outage
    restarts_during_outage="$(get_serving_restart_count)"
    if [[ "${restarts_during_outage}" != "0" ]]; then
        echo "[verify-phase3] ERROR: serving restarted during MLflow outage (RestartCount=${restarts_during_outage})." >&2
        return 1
    fi
    echo "[verify-phase3] Verified degraded POST /predict returned HTTP 503 (never 500) with RestartCount=0."

    # 8c: Bring MLflow back and confirm automatic background recovery
    echo "[verify-phase3] Starting 'mlflow' back and waiting for automatic serving recovery..."
    "${COMPOSE[@]}" start mlflow
    MLFLOW_STOPPED_FOR_TEST=0

    wait_for_healthy "mlflow" 180
    wait_for_healthy "serving" 180

    verify_health_matches_mlflow_champion "${expected_version}" "${expected_run_id}"
    verify_single_prediction "mlflow_recovered" "${TMP_DIR}/predict_canonical.json" "${expected_version}" "${expected_run_id}"
}

echo "[verify-phase3] Step 1/9: Building and starting full Phase 3 stack..."
"${COMPOSE[@]}" up -d --build

echo "[verify-phase3] Step 2/9: Waiting for core services, ensuring champion model exists, and waiting for 'serving'..."
wait_for_healthy "postgres" 180
wait_for_healthy "minio" 180
wait_for_exit_zero "minio-init" 120
wait_for_healthy "mlflow" 180
wait_for_healthy "prefect-server" 180
wait_for_healthy "prefect-worker" 180
ensure_champion_model_exists
wait_for_healthy "serving" 180

echo "[verify-phase3] Step 3/9: Auditing serving security, credential isolation, and multi-stage image size..."
audit_serving_security_and_image

echo "[verify-phase3] Step 4/9: Verifying GET /health matches live MLflow Registry champion..."
verify_health_matches_mlflow_champion
CHAMPION_JSON="$(get_mlflow_alias_json "${MODEL_ALIAS}")"
read -r CHAMPION_VERSION CHAMPION_RUN_ID < <(CHAMPION_JSON="${CHAMPION_JSON}" python3 -c '
import json, os
mv = json.loads(os.environ["CHAMPION_JSON"])["model_version"]
print(mv["version"], mv["run_id"])
')

echo "[verify-phase3] Step 5/9: Running real HTTP inference tests (canonical, snake_case, and batch)..."
generate_inference_payloads
verify_single_prediction "canonical" "${TMP_DIR}/predict_canonical.json" "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"
verify_single_prediction "snake_case" "${TMP_DIR}/predict_snake.json" "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"
verify_batch_prediction "${TMP_DIR}/predict_batch.json" "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"

echo "[verify-phase3] Step 6/9: Testing malformed/invalid payloads against POST /predict and POST /predict/batch..."
verify_malformed_payloads

echo "[verify-phase3] Step 7/9: Verifying Prometheus metrics at GET /metrics..."
verify_prometheus_metrics "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"

echo "[verify-phase3] Step 8/9: Verifying MLflow outage resilience, degraded cold-start, and automatic recovery..."
verify_mlflow_outage_resilience_and_recovery "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"

echo "[verify-phase3] Step 9/9: Verifying persistence across full 'docker compose down' and 'docker compose up -d'..."
"${COMPOSE[@]}" down
"${COMPOSE[@]}" up -d
wait_for_healthy "postgres" 180
wait_for_healthy "minio" 180
wait_for_exit_zero "minio-init" 120
wait_for_healthy "mlflow" 180
wait_for_healthy "serving" 180
verify_health_matches_mlflow_champion "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"
verify_single_prediction "post_restart" "${TMP_DIR}/predict_canonical.json" "${CHAMPION_VERSION}" "${CHAMPION_RUN_ID}"

echo "[verify-phase3] SUCCESS: All Phase 3 checks passed (security, inference, validation, metrics, outage resilience, and persistence after restart)."
