#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[verify-phase4] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
    echo "[verify-phase4] ERROR: Missing ${COMPOSE_FILE}." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

if [[ -z "${GRAFANA_ADMIN_USER:-}" || -z "${GRAFANA_ADMIN_PASSWORD:-}" ]]; then
    echo "[verify-phase4] ERROR: GRAFANA_ADMIN_USER and GRAFANA_ADMIN_PASSWORD must be set in ${ENV_FILE} (see infra/.env.example)." >&2
    exit 1
fi

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")

MLFLOW_PORT="${MLFLOW_PORT:-5000}"
PREFECT_PORT="${PREFECT_PORT:-4200}"
SERVING_PORT="${SERVING_PORT:-8000}"
PROMETHEUS_PORT="${PROMETHEUS_PORT:-9090}"
GRAFANA_PORT="${GRAFANA_PORT:-3000}"

MODEL_NAME="${SERVING_MODEL_NAME:-breast-cancer-classifier}"
MODEL_ALIAS="${SERVING_MODEL_ALIAS:-champion}"
TRAINING_DEPLOYMENT_FQN="training-pipeline/breast-cancer-training"
DRIFT_DEPLOYMENT_FQN="drift-monitoring-pipeline/breast-cancer-drift-monitoring"

INFERENCE_LOG_PATH="${INFERENCE_LOG_PATH:-/var/lib/mlops/inference_logs/predictions.jsonl}"
MONITORING_REPORTS_DIR="${MONITORING_REPORTS_DIR:-/var/lib/mlops/monitoring_reports}"
DRIFT_STATUS_PATH="${DRIFT_STATUS_PATH:-/var/lib/mlops/monitoring_reports/latest_drift_status.json}"
DRIFT_ALERTS_PATH="${MONITORING_REPORTS_DIR%/}/alerts.jsonl"

MLFLOW_URL="http://127.0.0.1:${MLFLOW_PORT}"
PREFECT_URL="http://127.0.0.1:${PREFECT_PORT}"
SERVING_URL="http://127.0.0.1:${SERVING_PORT}"
PROMETHEUS_URL="http://127.0.0.1:${PROMETHEUS_PORT}"
GRAFANA_URL="http://127.0.0.1:${GRAFANA_PORT}"

MAX_LATENCY_MS="${MAX_LATENCY_MS:-2000}"
DRIFT_REQUEST_COUNT="${DRIFT_REQUEST_COUNT:-30}"
INVALID_REQUEST_COUNT=3

TMP_DIR="$(mktemp -d)"
TMP_BACKUP_DIR="$(mktemp -d)"

cleanup() {
    local exit_code=$?
    rm -rf "${TMP_DIR}" "${TMP_BACKUP_DIR}"
    exit "${exit_code}"
}
trap cleanup EXIT

wait_for_healthy() {
    local service="$1"
    local timeout_secs="${2:-180}"
    local elapsed=0

    echo "[verify-phase4] Waiting for service '${service}' to become healthy..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local status
            status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${cid}")"
            if [[ "${status}" == "healthy" ]]; then
                echo "[verify-phase4] Service '${service}' is healthy."
                return 0
            fi
            if [[ "${status}" == "exited" || "${status}" == "dead" ]]; then
                echo "[verify-phase4] ERROR: Service '${service}' entered state '${status}'." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase4] ERROR: Timed out waiting for '${service}' to become healthy." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

wait_for_exit_zero() {
    local service="$1"
    local timeout_secs="${2:-120}"
    local elapsed=0

    echo "[verify-phase4] Waiting for one-shot service '${service}' to complete with exit code 0..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -a -q "${service}")"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}:{{.State.ExitCode}}' "${cid}")"
            if [[ "${state}" == "exited:0" ]]; then
                echo "[verify-phase4] Service '${service}' completed with exit code 0."
                return 0
            fi
            if [[ "${state}" == exited:* && "${state}" != "exited:0" ]]; then
                echo "[verify-phase4] ERROR: Service '${service}' failed (${state})." >&2
                "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
                return 1
            fi
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[verify-phase4] ERROR: Timed out waiting for '${service}' to exit 0." >&2
    "${COMPOSE[@]}" logs --tail=60 "${service}" >&2 || true
    return 1
}

wait_for_serving_live() {
    local timeout_secs="${1:-180}"
    local elapsed=0

    echo "[verify-phase4] Waiting for serving '/health/live' to return HTTP 200..."
    while (( elapsed < timeout_secs )); do
        local cid
        cid="$("${COMPOSE[@]}" ps -q serving)"
        if [[ -n "${cid}" ]]; then
            local state
            state="$(docker inspect --format '{{.State.Status}}' "${cid}")"
            if [[ "${state}" == "exited" || "${state}" == "dead" ]]; then
                echo "[verify-phase4] ERROR: Service 'serving' entered state '${state}' while waiting for /health/live." >&2
                "${COMPOSE[@]}" logs --tail=80 serving >&2 || true
                return 1
            fi
        fi

        local code
        code="$(curl -sS -o "${TMP_DIR}/live.json" -w '%{http_code}' "${SERVING_URL}/health/live" 2>/dev/null || true)"
        if [[ "${code}" == "200" ]]; then
            echo "[verify-phase4] Serving '/health/live' returned HTTP 200."
            return 0
        fi

        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "[verify-phase4] ERROR: Timed out waiting for serving '/health/live' to return HTTP 200." >&2
    "${COMPOSE[@]}" logs --tail=80 serving >&2 || true
    return 1
}

get_mlflow_alias_http_code() {
    local alias_name="${1:-${MODEL_ALIAS}}"
    local out_file="${2:-/dev/null}"
    curl -sS -o "${out_file}" -w '%{http_code}' \
        "${MLFLOW_URL}/api/2.0/mlflow/registered-models/alias?name=${MODEL_NAME}&alias=${alias_name}" || true
}

ensure_dvc_data_available() {
    if [[ -f "data/raw/breast_cancer.csv" ]]; then
        echo "[verify-phase4] Local raw dataset found; pushing to DVC remote to ensure MinIO availability..."
        "${COMPOSE[@]}" exec -T prefect-worker sh -c \
            'AWS_ACCESS_KEY_ID="$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$DVC_S3_SECRET_KEY" AWS_EC2_METADATA_DISABLED=true dvc push data/raw/breast_cancer.csv.dvc' \
            >/dev/null 2>&1 || true
    else
        echo "[verify-phase4] Local raw dataset missing; pulling from DVC remote..."
        "${COMPOSE[@]}" exec -T prefect-worker sh -c \
            'AWS_ACCESS_KEY_ID="$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$DVC_S3_SECRET_KEY" AWS_EC2_METADATA_DISABLED=true dvc pull data/raw/breast_cancer.csv.dvc' \
            >/dev/null 2>&1 || true
    fi
}

trigger_and_wait_prefect_run() {
    local deployment_fqn="$1"
    shift
    local extra_args=("$@")

    local run_output
    run_output="$("${COMPOSE[@]}" exec -T prefect-worker prefect deployment run "${deployment_fqn}" ${extra_args[@]+"${extra_args[@]}"})"
    printf '%s\n' "${run_output}" >&2

    local flow_run_id
    flow_run_id="$(printf '%s\n' "${run_output}" | sed -nE 's/.*UUID:[[:space:]]*([0-9a-fA-F-]{36}).*/\1/p' | head -n 1)"
    if [[ -z "${flow_run_id}" ]]; then
        echo "[verify-phase4] ERROR: Could not parse flow_run_id from prefect deployment run output for '${deployment_fqn}'." >&2
        return 1
    fi

    echo "[verify-phase4] Waiting for Prefect flow run '${flow_run_id}' (${deployment_fqn}) to reach COMPLETED..." >&2
    local elapsed=0
    local timeout_secs=240
    while (( elapsed < timeout_secs )); do
        local fr_json
        fr_json="$(curl -fsS "${PREFECT_URL}/api/flow_runs/${flow_run_id}")"
        local state_type
        state_type="$(FR_JSON="${fr_json}" python3 -c 'import json, os; print(json.loads(os.environ["FR_JSON"]).get("state_type", ""))')"
        if [[ "${state_type}" == "COMPLETED" ]]; then
            echo "[verify-phase4] Prefect flow run '${flow_run_id}' reached COMPLETED." >&2
            printf '%s\n' "${flow_run_id}"
            return 0
        fi
        if [[ "${state_type}" == "FAILED" || "${state_type}" == "CRASHED" || "${state_type}" == "CANCELLED" ]]; then
            echo "[verify-phase4] ERROR: Prefect flow run '${flow_run_id}' ended in state '${state_type}'." >&2
            "${COMPOSE[@]}" logs --tail=80 prefect-worker >&2 || true
            return 1
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done

    echo "[verify-phase4] ERROR: Timed out waiting for Prefect flow run '${flow_run_id}'." >&2
    "${COMPOSE[@]}" logs --tail=80 prefect-worker >&2 || true
    return 1
}

ensure_champion_model_exists() {
    local alias_file="${TMP_DIR}/mlflow_alias_check.json"
    local alias_code
    alias_code="$(get_mlflow_alias_http_code "${MODEL_ALIAS}" "${alias_file}")"

    if [[ "${alias_code}" == "200" ]]; then
        echo "[verify-phase4] MLflow already has '${MODEL_NAME}@${MODEL_ALIAS}' registered."
        return 0
    fi

    echo "[verify-phase4] No '${MODEL_NAME}@${MODEL_ALIAS}' found in MLflow (HTTP ${alias_code}); bootstrapping via Prefect..."
    ensure_dvc_data_available

    local flow_run_id
    flow_run_id="$(trigger_and_wait_prefect_run "${TRAINING_DEPLOYMENT_FQN}")"
    echo "[verify-phase4] Bootstrap Prefect training run '${flow_run_id}' completed."

    alias_code="$(get_mlflow_alias_http_code "${MODEL_ALIAS}" "${alias_file}")"
    if [[ "${alias_code}" != "200" ]]; then
        echo "[verify-phase4] ERROR: '${MODEL_NAME}@${MODEL_ALIAS}' still unavailable after training (HTTP ${alias_code})." >&2
        return 1
    fi

    # If serving booted before the first champion existed, trigger reload once live.
    wait_for_serving_live 180
    local health_code
    health_code="$(curl -sS -o /dev/null -w '%{http_code}' "${SERVING_URL}/health" || true)"
    if [[ "${health_code}" != "200" ]]; then
        echo "[verify-phase4] Triggering POST /model/reload on serving after champion bootstrap..."
        local reload_code
        reload_code="$(curl -sS -X POST -o "${TMP_DIR}/reload.json" -w '%{http_code}' "${SERVING_URL}/model/reload" || true)"
        if [[ "${reload_code}" != "200" ]]; then
            echo "[verify-phase4] ERROR: POST /model/reload returned HTTP ${reload_code}: $(cat "${TMP_DIR}/reload.json")" >&2
            return 1
        fi
    fi
}

verify_prometheus_targets_and_rules() {
    PROMETHEUS_URL="${PROMETHEUS_URL}" python3 - <<'PY'
import json
import os
import sys
import time
import urllib.error
import urllib.request

prom_url = os.environ["PROMETHEUS_URL"].rstrip("/")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

required_jobs = ("prometheus", "serving", "cadvisor", "node-exporter")
timeout_secs = 90
deadline = time.monotonic() + timeout_secs
last_status: dict[str, list[str]] = {}

while True:
    try:
        with opener.open(f"{prom_url}/api/v1/targets", timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("status") == "success":
            active = payload.get("data", {}).get("activeTargets", [])
            by_job: dict[str, list[str]] = {}
            for target in active:
                labels = target.get("labels") or {}
                job = str(labels.get("job") or target.get("scrapePool") or "")
                health = str(target.get("health") or "unknown")
                if job:
                    by_job.setdefault(job, []).append(health)
            last_status = by_job
            all_up = all(
                job in by_job and any(h == "up" for h in by_job[job])
                for job in required_jobs
            )
            if all_up:
                summary = ", ".join(f"{j}=up" for j in required_jobs)
                print(f"[verify-phase4] Verified all 4 Prometheus scrape targets UP: {summary}.")
                break
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        last_status = {"_error": [str(exc)]}

    if time.monotonic() >= deadline:
        print(
            f"[verify-phase4] ERROR: Timed out after {timeout_secs}s waiting for Prometheus targets "
            f"{list(required_jobs)} to be UP. Last observed: {last_status}",
            file=sys.stderr,
        )
        sys.exit(1)
    time.sleep(3)

with opener.open(f"{prom_url}/api/v1/rules", timeout=10) as resp:
    rules_payload = json.loads(resp.read().decode("utf-8"))

if rules_payload.get("status") != "success":
    print(f"[verify-phase4] ERROR: /api/v1/rules returned non-success: {rules_payload}", file=sys.stderr)
    sys.exit(1)

target_group = "mlops_serving_and_drift_alerts"
expected_alerts = {
    "HighInferenceLatencyP95",
    "HighInferenceErrorRate",
    "ServingModelUnloaded",
    "SignificantDataDriftDetected",
}

groups = rules_payload.get("data", {}).get("groups", [])
matched_group = next((g for g in groups if g.get("name") == target_group), None)
if matched_group is None:
    group_names = [g.get("name") for g in groups]
    print(
        f"[verify-phase4] ERROR: Prometheus rule group '{target_group}' not found. "
        f"Loaded groups: {group_names}",
        file=sys.stderr,
    )
    sys.exit(1)

loaded_alerts = {
    str(rule.get("name"))
    for rule in matched_group.get("rules", [])
    if rule.get("type") == "alerting"
}
missing_alerts = sorted(expected_alerts - loaded_alerts)
if missing_alerts:
    print(
        f"[verify-phase4] ERROR: Missing expected alert rules in group '{target_group}': {missing_alerts}. "
        f"Loaded: {sorted(loaded_alerts)}",
        file=sys.stderr,
    )
    sys.exit(1)

print(
    f"[verify-phase4] Verified all 4 alert rules loaded in group '{target_group}': "
    f"{', '.join(sorted(expected_alerts))}."
)
PY
}

verify_grafana_health_datasource_and_dashboard() {
    local check_mode="${1:-full}"

    GRAFANA_URL="${GRAFANA_URL}" \
    GRAFANA_ADMIN_USER="${GRAFANA_ADMIN_USER}" \
    GRAFANA_ADMIN_PASSWORD="${GRAFANA_ADMIN_PASSWORD}" \
    CHECK_MODE="${check_mode}" \
    python3 - <<'PY'
import base64
import json
import os
import sys
import urllib.error
import urllib.request

grafana_url = os.environ["GRAFANA_URL"].rstrip("/")
user = os.environ["GRAFANA_ADMIN_USER"]
password = os.environ["GRAFANA_ADMIN_PASSWORD"]
check_mode = os.environ["CHECK_MODE"]

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
auth_headers = {"Authorization": f"Basic {token}", "Accept": "application/json"}


def fetch_json(path: str, *, auth: bool = False) -> tuple[int, object]:
    headers = dict(auth_headers) if auth else {"Accept": "application/json"}
    req = urllib.request.Request(f"{grafana_url}{path}", headers=headers, method="GET")
    try:
        with opener.open(req, timeout=15) as resp:
            status_code = int(resp.status)
            body = json.loads(resp.read().decode("utf-8"))
            return status_code, body
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(
            f"[verify-phase4] ERROR: Grafana GET {path} returned HTTP {exc.code}: {detail}",
            file=sys.stderr,
        )
        sys.exit(1)


if check_mode == "full":
    health_code, health_body = fetch_json("/api/health", auth=False)
    if health_code != 200 or not isinstance(health_body, dict):
        print(f"[verify-phase4] ERROR: Grafana /api/health invalid response: {health_code} {health_body}", file=sys.stderr)
        sys.exit(1)
    print(
        f"[verify-phase4] Verified Grafana GET /api/health (HTTP 200, "
        f"database={health_body.get('database')}, version={health_body.get('version')})."
    )

    ds_code, ds_list = fetch_json("/api/datasources", auth=True)
    if ds_code != 200 or not isinstance(ds_list, list):
        print(f"[verify-phase4] ERROR: Grafana /api/datasources returned unexpected payload: {ds_code}", file=sys.stderr)
        sys.exit(1)

    prom_ds = next(
        (
            ds
            for ds in ds_list
            if isinstance(ds, dict)
            and ds.get("name") == "Prometheus"
            and ds.get("uid") == "prometheus"
            and ds.get("type") == "prometheus"
        ),
        None,
    )
    if prom_ds is None:
        summary = [
            {"name": d.get("name"), "uid": d.get("uid"), "type": d.get("type")}
            for d in ds_list
            if isinstance(d, dict)
        ]
        print(
            f"[verify-phase4] ERROR: Provisioned Prometheus datasource (name='Prometheus', uid='prometheus', "
            f"type='prometheus') not found. Found: {summary}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(
        f"[verify-phase4] Verified Grafana provisioned datasource 'Prometheus' "
        f"(uid={prom_ds['uid']}, type={prom_ds['type']}, url={prom_ds.get('url')})."
    )

dash_code, dash_payload = fetch_json("/api/dashboards/uid/mlops-observability", auth=True)
if dash_code != 200 or not isinstance(dash_payload, dict):
    print(f"[verify-phase4] ERROR: Grafana dashboard lookup failed: HTTP {dash_code}", file=sys.stderr)
    sys.exit(1)

dashboard = dash_payload.get("dashboard")
if not isinstance(dashboard, dict):
    print(f"[verify-phase4] ERROR: Grafana dashboard payload missing 'dashboard' object.", file=sys.stderr)
    sys.exit(1)

expected_title = "MLOps Platform Observability & Drift"
actual_title = dashboard.get("title")
panels = dashboard.get("panels")
if actual_title != expected_title:
    print(
        f"[verify-phase4] ERROR: Dashboard title mismatch: got {actual_title!r}, expected {expected_title!r}.",
        file=sys.stderr,
    )
    sys.exit(1)
if not isinstance(panels, list) or len(panels) == 0:
    print("[verify-phase4] ERROR: Dashboard 'mlops-observability' has no panels.", file=sys.stderr)
    sys.exit(1)

print(
    f"[verify-phase4] Verified Grafana dashboard 'mlops-observability' (HTTP 200, "
    f"title={actual_title!r}, panels={len(panels)})."
)
PY
}

count_inference_log_lines() {
    "${COMPOSE[@]}" exec -T serving python - "${INFERENCE_LOG_PATH}" <<'PY'
import json
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
if not log_path.is_file():
    print(0)
    sys.exit(0)

valid = 0
with log_path.open("r", encoding="utf-8") as handle:
    for raw in handle:
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            valid += 1
print(valid)
PY
}

simulate_drifted_traffic_and_verify_async_logs() {
    local baseline_lines
    baseline_lines="$(count_inference_log_lines)"
    echo "[verify-phase4] Inference log baseline line count at '${INFERENCE_LOG_PATH}': ${baseline_lines}."

    SERVING_URL="${SERVING_URL}" \
    DRIFT_REQUEST_COUNT="${DRIFT_REQUEST_COUNT}" \
    INVALID_REQUEST_COUNT="${INVALID_REQUEST_COUNT}" \
    MAX_LATENCY_MS="${MAX_LATENCY_MS}" \
    python3 - <<'PY'
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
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

# Realistic Wisconsin Breast Cancer baseline values (all strictly positive)
FALLBACK_BASELINE = {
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
}

# Heavily shifted clinical features (3x-5x) so KS / Wasserstein drift tests unambiguously fire
DRIFT_SCALE_FACTORS = {
    # All 10 KEY_DRIFT_FEATURES
    "mean radius": 4.2,
    "mean texture": 3.8,
    "mean perimeter": 4.4,
    "mean area": 4.8,
    "mean concavity": 4.5,
    "mean concave points": 4.6,
    "worst radius": 4.3,
    "worst perimeter": 4.5,
    "worst area": 5.0,
    "worst concave points": 4.7,
    # Additional features to ensure dataset-level drifted share is well above 30%
    "mean smoothness": 3.5,
    "mean compactness": 3.9,
    "worst texture": 3.6,
    "worst smoothness": 3.4,
    "worst compactness": 4.0,
    "worst concavity": 4.1,
}

csv_path = Path("data/raw/breast_cancer.csv")
baseline = dict(FALLBACK_BASELINE)
source_label = "fallback"

if csv_path.is_file():
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames and all(col in reader.fieldnames for col in FEATURE_COLUMNS):
            sums = {col: 0.0 for col in FEATURE_COLUMNS}
            count = 0
            for raw_row in reader:
                for col in FEATURE_COLUMNS:
                    sums[col] += float(raw_row[col])
                count += 1
            if count > 0:
                baseline = {
                    col: (sums[col] / count if (sums[col] / count) > 0.0 else FALLBACK_BASELINE[col])
                    for col in FEATURE_COLUMNS
                }
                source_label = f"{csv_path} (mean of {count} rows)"

serving_url = os.environ["SERVING_URL"].rstrip("/")
n_valid = int(os.environ["DRIFT_REQUEST_COUNT"])
n_invalid = int(os.environ["INVALID_REQUEST_COUNT"])
max_latency_ms = float(os.environ["MAX_LATENCY_MS"])

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
latencies_ms: list[float] = []


def post_json(raw_body: bytes) -> tuple[int, str, float]:
    req = urllib.request.Request(
        f"{serving_url}/predict",
        data=raw_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=15) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return int(resp.status), resp.read().decode("utf-8"), elapsed_ms
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return int(exc.code), exc.read().decode("utf-8", errors="replace"), elapsed_ms


for idx in range(n_valid):
    # Deterministic per-row variation keeps variance realistic while remaining heavily shifted
    variation = 1.0 + 0.025 * idx
    features: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        base_val = baseline[col]
        if col in DRIFT_SCALE_FACTORS:
            features[col] = round(base_val * DRIFT_SCALE_FACTORS[col] * variation, 6)
        else:
            features[col] = round(base_val * (0.95 + 0.004 * idx), 6)

    payload = json.dumps({"features": features}).encode("utf-8")
    code, body_text, rtt_ms = post_json(payload)
    if code != 200:
        print(
            f"[verify-phase4] ERROR: Drifted POST /predict #{idx + 1} returned HTTP {code} (expected 200): {body_text}",
            file=sys.stderr,
        )
        sys.exit(1)

    body = json.loads(body_text)
    pred = body.get("prediction")
    if isinstance(pred, bool) or pred not in (0, 1):
        print(f"[verify-phase4] ERROR: Drifted POST /predict #{idx + 1} returned invalid prediction: {pred!r}", file=sys.stderr)
        sys.exit(1)

    server_latency_ms = body.get("latency_ms")
    if (
        isinstance(server_latency_ms, bool)
        or not isinstance(server_latency_ms, (int, float))
        or float(server_latency_ms) >= max_latency_ms
    ):
        print(
            f"[verify-phase4] ERROR: Drifted POST /predict #{idx + 1} high/invalid server latency_ms="
            f"{server_latency_ms!r} (limit < {max_latency_ms})",
            file=sys.stderr,
        )
        sys.exit(1)

    if rtt_ms >= max_latency_ms:
        print(
            f"[verify-phase4] ERROR: Drifted POST /predict #{idx + 1} high client RTT {rtt_ms:.2f}ms "
            f"(limit < {max_latency_ms}ms)",
            file=sys.stderr,
        )
        sys.exit(1)
    latencies_ms.append(rtt_ms)

missing_feature = dict(baseline)
missing_feature.pop("mean radius")

wrong_type = dict(baseline)
wrong_type["mean radius"] = "invalid-number"

invalid_cases = [
    ("missing_feature", json.dumps({"features": missing_feature}).encode("utf-8")),
    ("wrong_type", json.dumps({"features": wrong_type}).encode("utf-8")),
    ("empty_body", b"{}"),
][:n_invalid]

for case_name, raw_payload in invalid_cases:
    code, body_text, _ = post_json(raw_payload)
    if code != 422:
        print(
            f"[verify-phase4] ERROR: Invalid payload '{case_name}' returned HTTP {code} (expected 422): {body_text}",
            file=sys.stderr,
        )
        sys.exit(1)

avg_ms = sum(latencies_ms) / len(latencies_ms)
max_seen_ms = max(latencies_ms)
print(
    f"[verify-phase4] Sent {n_valid} heavily drifted POST /predict requests (baseline={source_label}, "
    f"all HTTP 200, avg RTT={avg_ms:.1f}ms, max RTT={max_seen_ms:.1f}ms < {max_latency_ms:.0f}ms) "
    f"+ {len(invalid_cases)} invalid payloads (all HTTP 422)."
)
PY

    local expected_min_lines=$((baseline_lines + DRIFT_REQUEST_COUNT))
    local elapsed=0
    local timeout_secs=15
    echo "[verify-phase4] Polling async inference log '${INFERENCE_LOG_PATH}' for >= ${expected_min_lines} valid JSONL lines..."

    while (( elapsed < timeout_secs )); do
        local rc=0
        "${COMPOSE[@]}" exec -T serving python - "${INFERENCE_LOG_PATH}" "${expected_min_lines}" "${DRIFT_REQUEST_COUNT}" <<'PY' || rc=$?
import json
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
expected_min_total = int(sys.argv[2])
recent_check_count = int(sys.argv[3])

if not log_path.is_file():
    sys.exit(2)

records = []
with log_path.open("r", encoding="utf-8") as handle:
    for raw in handle:
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)

if len(records) < expected_min_total:
    sys.exit(2)

recent = records[-recent_check_count:]
for idx, rec in enumerate(recent):
    features = rec.get("features")
    prediction = rec.get("prediction")
    model_version = rec.get("model_version")
    if not isinstance(features, dict) or len(features) < 30:
        print(f"Recent audit record #{idx} missing complete 'features' dict.", file=sys.stderr)
        sys.exit(1)
    if isinstance(prediction, bool) or prediction not in (0, 1):
        print(f"Recent audit record #{idx} has invalid 'prediction': {prediction!r}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(model_version, str) or not model_version.strip():
        print(f"Recent audit record #{idx} missing non-empty 'model_version': {model_version!r}", file=sys.stderr)
        sys.exit(1)

print(
    f"[verify-phase4] Verified async inference log '{log_path}': {len(records)} total valid JSONL lines "
    f"(>= {expected_min_total}); last {recent_check_count} records contain features, prediction, and model_version."
)
PY
        if [[ "${rc}" -eq 0 ]]; then
            POST_STEP4_LOG_LINES="$(count_inference_log_lines)"
            return 0
        fi
        if [[ "${rc}" -eq 1 ]]; then
            echo "[verify-phase4] ERROR: Async inference log schema validation failed." >&2
            return 1
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done

    echo "[verify-phase4] ERROR: Timed out waiting for >= ${expected_min_lines} valid JSONL lines in '${INFERENCE_LOG_PATH}'." >&2
    return 1
}

verify_live_prometheus_metrics() {
    PROMETHEUS_URL="${PROMETHEUS_URL}" \
    DRIFT_REQUEST_COUNT="${DRIFT_REQUEST_COUNT}" \
    INVALID_REQUEST_COUNT="${INVALID_REQUEST_COUNT}" \
    python3 - <<'PY'
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

prom_url = os.environ["PROMETHEUS_URL"].rstrip("/")
min_valid = float(os.environ["DRIFT_REQUEST_COUNT"])
min_invalid = float(os.environ["INVALID_REQUEST_COUNT"])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

checks = [
    ('sum(http_requests_total{endpoint="/predict",status_code="200"})', min_valid),
    ('sum(http_requests_total{endpoint="/predict",status_code="422"})', min_invalid),
    ("sum(inference_predictions_total)", min_valid),
    ("inference_audit_logged_total", min_valid),
    ("count(container_memory_working_set_bytes)", 1.0),
    ("count(node_memory_MemTotal_bytes)", 1.0),
]


def query_instant(expr: str) -> float | None:
    qs = urllib.parse.urlencode({"query": expr})
    with opener.open(f"{prom_url}/api/v1/query?{qs}", timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("status") != "success":
        return None
    results = payload.get("data", {}).get("result", [])
    if not results:
        return None
    values: list[float] = []
    for sample in results:
        raw_val = sample.get("value", [None, None])[1]
        if raw_val is None:
            continue
        num = float(raw_val)
        if math.isfinite(num):
            values.append(num)
    return max(values) if values else None


timeout_secs = 45
deadline = time.monotonic() + timeout_secs
last_values: dict[str, float | None] = {}

while True:
    all_ok = True
    current_values: dict[str, float | None] = {}
    for expr, min_val in checks:
        try:
            val = query_instant(expr)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError):
            val = None
        current_values[expr] = val
        if val is None or val < min_val:
            all_ok = False
    last_values = current_values

    if all_ok:
        for expr, min_val in checks:
            print(f"[verify-phase4]   Prometheus OK: {expr} = {current_values[expr]:.2f} (>= {min_val:.0f})")
        break

    if time.monotonic() >= deadline:
        print(
            f"[verify-phase4] ERROR: Timed out after {timeout_secs}s waiting for live Prometheus metrics:",
            file=sys.stderr,
        )
        for expr, min_val in checks:
            print(f"  {expr}: got={last_values.get(expr)} (expected >= {min_val})", file=sys.stderr)
        sys.exit(1)

    time.sleep(3)
PY
}

verify_scheduled_drift_deployment() {
    local resp_file="${TMP_DIR}/drift_deployment.json"
    local http_code
    http_code="$(curl -sS -o "${resp_file}" -w '%{http_code}' \
        "${PREFECT_URL}/api/deployments/name/${DRIFT_DEPLOYMENT_FQN}")"

    if [[ "${http_code}" != "200" ]]; then
        echo "[verify-phase4] ERROR: GET /api/deployments/name/${DRIFT_DEPLOYMENT_FQN} returned HTTP ${http_code}: $(cat "${resp_file}")" >&2
        return 1
    fi

    RESP_FILE="${resp_file}" DRIFT_DEPLOYMENT_FQN="${DRIFT_DEPLOYMENT_FQN}" python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

payload = json.loads(Path(os.environ["RESP_FILE"]).read_text(encoding="utf-8"))
fqn = os.environ["DRIFT_DEPLOYMENT_FQN"]
schedules = payload.get("schedules")

if not isinstance(schedules, list) or len(schedules) == 0:
    print(
        f"[verify-phase4] ERROR: Prefect deployment '{fqn}' has empty or missing 'schedules': {schedules!r}",
        file=sys.stderr,
    )
    sys.exit(1)

active_schedules = [s for s in schedules if isinstance(s, dict) and s.get("active", True)]
crons = [
    (s.get("schedule") or {}).get("cron")
    for s in schedules
    if isinstance(s, dict) and isinstance(s.get("schedule"), dict)
]
print(
    f"[verify-phase4] Verified scheduled Prefect deployment '{fqn}' "
    f"(id={payload.get('id')}, schedules={len(schedules)}, active={len(active_schedules)}, cron={crons})."
)
PY
}

verify_drift_artifacts_and_prometheus_alert() {
    local pre_drift_epoch="$1"

    "${COMPOSE[@]}" exec -T prefect-worker python - \
        "${DRIFT_STATUS_PATH}" "${DRIFT_ALERTS_PATH}" "${pre_drift_epoch}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

status_path = Path(sys.argv[1])
alerts_path = Path(sys.argv[2])
pre_drift_epoch = int(sys.argv[3])

if not status_path.is_file():
    print(f"[verify-phase4] ERROR: Missing drift status file at {status_path}", file=sys.stderr)
    sys.exit(1)

status = json.loads(status_path.read_text(encoding="utf-8"))

if status.get("dataset_drift_detected") is not True:
    print(
        f"[verify-phase4] ERROR: Expected dataset_drift_detected==True, got {status.get('dataset_drift_detected')!r}. "
        f"Full status: {status}",
        file=sys.stderr,
    )
    sys.exit(1)

if status.get("alert_triggered") is not True:
    print(
        f"[verify-phase4] ERROR: Expected alert_triggered==True, got {status.get('alert_triggered')!r}.",
        file=sys.stderr,
    )
    sys.exit(1)

drifted_count = int(status.get("drifted_features_count", 0))
key_drifted_count = int(status.get("key_features_drifted_count", 0))
ts_epoch = int(status.get("timestamp_epoch", 0))

if drifted_count < 5:
    print(
        f"[verify-phase4] ERROR: Expected drifted_features_count >= 5, got {drifted_count}.",
        file=sys.stderr,
    )
    sys.exit(1)

if key_drifted_count < 3:
    print(
        f"[verify-phase4] ERROR: Expected key_features_drifted_count >= 3, got {key_drifted_count}.",
        file=sys.stderr,
    )
    sys.exit(1)

if ts_epoch < (pre_drift_epoch - 10):
    print(
        f"[verify-phase4] ERROR: Drift status timestamp_epoch ({ts_epoch}) predates this run ({pre_drift_epoch}).",
        file=sys.stderr,
    )
    sys.exit(1)

html_raw = status.get("report_html_path")
json_raw = status.get("report_json_path")
if not isinstance(html_raw, str) or not html_raw.strip():
    print(f"[verify-phase4] ERROR: Missing report_html_path in {status_path}", file=sys.stderr)
    sys.exit(1)
if not isinstance(json_raw, str) or not json_raw.strip():
    print(f"[verify-phase4] ERROR: Missing report_json_path in {status_path}", file=sys.stderr)
    sys.exit(1)

html_path = Path(html_raw)
json_path = Path(json_raw)
if not html_path.is_file() or html_path.stat().st_size == 0:
    print(f"[verify-phase4] ERROR: Evidently HTML report missing or empty: {html_path}", file=sys.stderr)
    sys.exit(1)
if not json_path.is_file() or json_path.stat().st_size == 0:
    print(f"[verify-phase4] ERROR: Evidently JSON report missing or empty: {json_path}", file=sys.stderr)
    sys.exit(1)

if not alerts_path.is_file() or alerts_path.stat().st_size == 0:
    print(f"[verify-phase4] ERROR: Drift alerts file missing or empty: {alerts_path}", file=sys.stderr)
    sys.exit(1)

alert_records = []
with alerts_path.open("r", encoding="utf-8") as handle:
    for raw in handle:
        line = raw.strip()
        if not line:
            continue
        alert_records.append(json.loads(line))

if not alert_records:
    print(f"[verify-phase4] ERROR: No JSONL records found in {alerts_path}", file=sys.stderr)
    sys.exit(1)

latest_alert = alert_records[-1]
if latest_alert.get("event") != "model_data_drift_detected":
    print(
        f"[verify-phase4] ERROR: Unexpected latest alert event: {latest_alert.get('event')!r}",
        file=sys.stderr,
    )
    sys.exit(1)

alert_ts_raw = latest_alert.get("timestamp")
if not isinstance(alert_ts_raw, str):
    print(f"[verify-phase4] ERROR: Latest alert missing ISO timestamp: {latest_alert}", file=sys.stderr)
    sys.exit(1)
alert_epoch = datetime.fromisoformat(alert_ts_raw).astimezone(timezone.utc).timestamp()
if alert_epoch < (pre_drift_epoch - 10):
    print(
        f"[verify-phase4] ERROR: Latest alert timestamp ({alert_ts_raw}) predates this run ({pre_drift_epoch}).",
        file=sys.stderr,
    )
    sys.exit(1)

print(
    f"[verify-phase4] Verified Evidently drift status & reports: "
    f"dataset_drift_detected=true, alert_triggered=true, "
    f"drifted_features_count={drifted_count}/{status.get('total_features_count')}, "
    f"key_features_drifted_count={key_drifted_count}, "
    f"html={html_path.name} ({html_path.stat().st_size}B), "
    f"json={json_path.name} ({json_path.stat().st_size}B), "
    f"alerts_entries={len(alert_records)} (latest severity={latest_alert.get('severity')})."
)
PY

    local metrics_file="${TMP_DIR}/serving_drift_metrics.txt"
    local metrics_code
    metrics_code="$(curl -sS -o "${metrics_file}" -w '%{http_code}' "${SERVING_URL}/metrics")"
    if [[ "${metrics_code}" != "200" ]]; then
        echo "[verify-phase4] ERROR: GET /metrics returned HTTP ${metrics_code} (expected 200)." >&2
        return 1
    fi

    METRICS_FILE="${metrics_file}" python3 - <<'PY'
import os
import re
import sys
from pathlib import Path

body = Path(os.environ["METRICS_FILE"]).read_text(encoding="utf-8")
if not re.search(r"(?m)^mlops_data_drift_detected\s+1(?:\.0+)?\s*$", body):
    matches = [line for line in body.splitlines() if line.startswith("mlops_data_drift")]
    print(
        f"[verify-phase4] ERROR: Expected 'mlops_data_drift_detected 1.0' in /metrics. "
        f"Observed drift lines: {matches}",
        file=sys.stderr,
    )
    sys.exit(1)

print("[verify-phase4] Verified serving GET /metrics exposes 'mlops_data_drift_detected 1.0'.")
PY

    poll_prometheus_drift_metric_and_alert "true"
}

poll_prometheus_drift_metric_and_alert() {
    local check_alert="${1:-true}"

    PROMETHEUS_URL="${PROMETHEUS_URL}" CHECK_ALERT="${check_alert}" python3 - <<'PY'
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

prom_url = os.environ["PROMETHEUS_URL"].rstrip("/")
check_alert = os.environ["CHECK_ALERT"].lower() == "true"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

timeout_secs = 45
deadline = time.monotonic() + timeout_secs
last_metric_val = None

while True:
    try:
        qs = urllib.parse.urlencode({"query": "mlops_data_drift_detected"})
        with opener.open(f"{prom_url}/api/v1/query?{qs}", timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("status") == "success":
            results = payload.get("data", {}).get("result", [])
            if results:
                last_metric_val = float(results[0]["value"][1])
                if abs(last_metric_val - 1.0) < 1e-6:
                    print("[verify-phase4] Verified Prometheus query 'mlops_data_drift_detected' == 1.")
                    break
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError, OSError) as exc:
        last_metric_val = f"error: {exc}"

    if time.monotonic() >= deadline:
        print(
            f"[verify-phase4] ERROR: Timed out after {timeout_secs}s waiting for Prometheus "
            f"mlops_data_drift_detected == 1 (last={last_metric_val!r}).",
            file=sys.stderr,
        )
        sys.exit(1)
    time.sleep(3)

if not check_alert:
    sys.exit(0)

alert_deadline = time.monotonic() + timeout_secs
last_alerts = []

while True:
    try:
        with opener.open(f"{prom_url}/api/v1/alerts", timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("status") == "success":
            alerts = payload.get("data", {}).get("alerts", [])
            last_alerts = [
                {
                    "alertname": (a.get("labels") or {}).get("alertname"),
                    "state": a.get("state"),
                }
                for a in alerts
                if isinstance(a, dict)
            ]
            matched = next(
                (
                    a
                    for a in alerts
                    if isinstance(a, dict)
                    and (a.get("labels") or {}).get("alertname") == "SignificantDataDriftDetected"
                    and a.get("state") in ("pending", "firing")
                ),
                None,
            )
            if matched is not None:
                print(
                    f"[verify-phase4] Verified Prometheus alert 'SignificantDataDriftDetected' is active "
                    f"(state={matched.get('state')})."
                )
                sys.exit(0)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        last_alerts = [{"error": str(exc)}]

    if time.monotonic() >= alert_deadline:
        print(
            f"[verify-phase4] ERROR: Timed out after {timeout_secs}s waiting for Prometheus alert "
            f"'SignificantDataDriftDetected' to become pending/firing. Last alerts: {last_alerts}",
            file=sys.stderr,
        )
        sys.exit(1)
    time.sleep(3)
PY
}

verify_serving_health_ok() {
    local health_file="${TMP_DIR}/serving_health_post_restart.json"
    local health_code
    health_code="$(curl -sS -o "${health_file}" -w '%{http_code}' "${SERVING_URL}/health")"
    if [[ "${health_code}" != "200" ]]; then
        echo "[verify-phase4] ERROR: GET /health returned HTTP ${health_code} (expected 200): $(cat "${health_file}")" >&2
        return 1
    fi

    HEALTH_FILE="${health_file}" python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

health = json.loads(Path(os.environ["HEALTH_FILE"]).read_text(encoding="utf-8"))
if health.get("status") != "ok" or health.get("model_loaded") is not True:
    print(f"[verify-phase4] ERROR: Unexpected /health payload: {health}", file=sys.stderr)
    sys.exit(1)

print(
    f"[verify-phase4] Verified serving GET /health (HTTP 200): status=ok, "
    f"model={health.get('model_name')}@{health.get('model_alias')}, version={health.get('model_version')}."
)
PY
}

POST_STEP4_LOG_LINES=0

echo "[verify-phase4] Step 1/8: Checking prerequisites, building, and starting full Phase 4 stack..."
"${COMPOSE[@]}" up -d --build
wait_for_healthy "postgres" 180
wait_for_healthy "minio" 180
wait_for_exit_zero "minio-init" 120
wait_for_healthy "mlflow" 180
wait_for_healthy "prefect-server" 180
wait_for_healthy "prefect-worker" 180
wait_for_healthy "cadvisor" 180
wait_for_healthy "node-exporter" 180
wait_for_healthy "prometheus" 180
wait_for_healthy "grafana" 180
ensure_champion_model_exists
wait_for_healthy "serving" 180

echo "[verify-phase4] Step 2/8: Verifying Prometheus scrape targets (4 jobs UP) and alert rules..."
verify_prometheus_targets_and_rules

echo "[verify-phase4] Step 3/8: Verifying Grafana health, Prometheus datasource, and provisioned dashboard..."
verify_grafana_health_datasource_and_dashboard "full"

echo "[verify-phase4] Step 4/8: Simulating altered (drifted) traffic + 422 errors and verifying async inference logging..."
simulate_drifted_traffic_and_verify_async_logs

echo "[verify-phase4] Step 5/8: Verifying live Prometheus metrics (Serving, cAdvisor, Node Exporter)..."
verify_live_prometheus_metrics

echo "[verify-phase4] Step 6/8: Verifying scheduled Prefect drift deployment and running Evidently AI drift detection..."
verify_scheduled_drift_deployment
ensure_dvc_data_available
PRE_DRIFT_EPOCH="$(date -u +%s)"
DRIFT_FLOW_RUN_ID="$(trigger_and_wait_prefect_run "${DRIFT_DEPLOYMENT_FQN}")"
echo "[verify-phase4] Drift monitoring flow run '${DRIFT_FLOW_RUN_ID}' completed."
verify_drift_artifacts_and_prometheus_alert "${PRE_DRIFT_EPOCH}"

echo "[verify-phase4] Step 7/8: Executing real backup and non-destructive restore verification drill..."
bash infra/scripts/backup.sh --output-dir "${TMP_BACKUP_DIR}"
bash infra/scripts/restore.sh --backup-dir "${TMP_BACKUP_DIR}" --verify-drill

echo "[verify-phase4] Step 8/8: Verifying full stack persistence across 'docker compose down' and 'docker compose up -d'..."
"${COMPOSE[@]}" down
"${COMPOSE[@]}" up -d
wait_for_healthy "postgres" 180
wait_for_healthy "minio" 180
wait_for_exit_zero "minio-init" 120
wait_for_healthy "mlflow" 180
wait_for_healthy "serving" 180
wait_for_healthy "prometheus" 180
wait_for_healthy "grafana" 180

verify_grafana_health_datasource_and_dashboard "dashboard_only"
verify_serving_health_ok

PERSISTED_LOG_LINES="$(count_inference_log_lines)"
if (( PERSISTED_LOG_LINES < POST_STEP4_LOG_LINES || PERSISTED_LOG_LINES < DRIFT_REQUEST_COUNT )); then
    echo "[verify-phase4] ERROR: Inference log persistence check failed (${PERSISTED_LOG_LINES} lines < expected ${POST_STEP4_LOG_LINES})." >&2
    exit 1
fi
echo "[verify-phase4] Verified inference log persistence at '${INFERENCE_LOG_PATH}': ${PERSISTED_LOG_LINES} valid JSONL lines."

# Refresh serving drift gauges from persisted monitoring_reports volume before checking Prometheus
curl -fsS "${SERVING_URL}/metrics" >/dev/null
poll_prometheus_drift_metric_and_alert "false"

echo "[verify-phase4] SUCCESS: All Phase 4 checks passed (Prometheus, Grafana, async logging, Evidently drift & alert, backup/restore drill, and persistence after restart)."
