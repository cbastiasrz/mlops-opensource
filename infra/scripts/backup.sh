#!/usr/bin/env bash
set -euo pipefail

ORIG_PWD="$(pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage: infra/scripts/backup.sh [OPTIONS]

Create a consistent backup of PostgreSQL databases (MLflow and Airflow) and
MinIO object storage buckets (mlflow-artifacts, dvc-storage, and inference-logs)
with a SHA-256 manifest.

Options:
  --output-dir <dir>   Write backup directly into <dir> instead of
                       ${BACKUP_DIR:-backups}/<YYYYMMDD_HHMMSS>.
  -h, --help           Show this help message.

Environment:
  BACKUP_DIR           Base directory for timestamped backups (default: backups).
EOF
}

OUTPUT_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-dir)
            if [[ $# -lt 2 || -z "${2}" ]]; then
                echo "[backup] ERROR: --output-dir requires a non-empty path." >&2
                exit 1
            fi
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[backup] ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[backup] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
    echo "[backup] ERROR: Missing ${COMPOSE_FILE}." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

: "${POSTGRES_USER:?POSTGRES_USER must be set in infra/.env}"
: "${MINIO_ROOT_USER:?MINIO_ROOT_USER must be set in infra/.env}"
: "${MINIO_ROOT_PASSWORD:?MINIO_ROOT_PASSWORD must be set in infra/.env}"

MLFLOW_DB="${MLFLOW_DB:-mlflow_db}"
AIRFLOW_DB="${AIRFLOW_DB:-airflow_db}"
MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET:-mlflow-artifacts}"
MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET:-dvc-storage}"
MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET:-inference-logs}"

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")

TIMESTAMP="$(date -u +%Y%m%d_%H%M%S)"
if [[ -n "${OUTPUT_DIR}" ]]; then
    if [[ "${OUTPUT_DIR}" = /* ]]; then
        BACKUP_PATH="${OUTPUT_DIR}"
    else
        BACKUP_PATH="${ORIG_PWD}/${OUTPUT_DIR}"
    fi
else
    BACKUP_BASE="${BACKUP_DIR:-backups}"
    if [[ "${BACKUP_BASE}" = /* ]]; then
        BACKUP_PATH="${BACKUP_BASE}/${TIMESTAMP}"
    else
        BACKUP_PATH="${REPO_ROOT}/${BACKUP_BASE}/${TIMESTAMP}"
    fi
fi

mkdir -p \
    "${BACKUP_PATH}/postgres" \
    "${BACKUP_PATH}/minio/${MINIO_MLFLOW_BUCKET}" \
    "${BACKUP_PATH}/minio/${MINIO_DVC_BUCKET}" \
    "${BACKUP_PATH}/minio/${MINIO_AUDIT_BUCKET}"

BACKUP_PATH="$(cd -- "${BACKUP_PATH}" && pwd)"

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
        echo "[backup] ERROR: Could not resolve pinned minio-init image from ${COMPOSE_FILE}." >&2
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

ensure_service_running() {
    local service="$1"
    local cid
    cid="$("${COMPOSE[@]}" ps -q "${service}")"
    if [[ -z "${cid}" ]]; then
        echo "[backup] ERROR: Service '${service}' is not running. Start the stack with 'make up' first." >&2
        exit 1
    fi
    local state
    state="$(docker inspect --format '{{.State.Status}}' "${cid}")"
    if [[ "${state}" != "running" ]]; then
        echo "[backup] ERROR: Service '${service}' is in state '${state}' (expected 'running')." >&2
        exit 1
    fi
}

dump_postgres_db() {
    local db_name="$1"
    local out_file="${BACKUP_PATH}/postgres/${db_name}.sql.gz"
    echo "[backup] Dumping PostgreSQL database '${db_name}' -> ${out_file}..."
    "${COMPOSE[@]}" exec -T postgres pg_dump \
        -U "${POSTGRES_USER}" \
        --no-owner \
        --no-acl \
        --format=plain \
        "${db_name}" | gzip -9 > "${out_file}"

    if [[ ! -s "${out_file}" ]]; then
        echo "[backup] ERROR: Dump file '${out_file}' is empty." >&2
        exit 1
    fi
    gzip -t "${out_file}"
}

ensure_service_running "postgres"
ensure_service_running "minio"

echo "[backup] Starting backup into: ${BACKUP_PATH}"

dump_postgres_db "${MLFLOW_DB}"
dump_postgres_db "${AIRFLOW_DB}"

MC_IMAGE="$(resolve_mc_image)"
NETWORK_NAME="$(resolve_network_name)"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

echo "[backup] Mirroring MinIO buckets ('${MINIO_MLFLOW_BUCKET}', '${MINIO_DVC_BUCKET}', '${MINIO_AUDIT_BUCKET}') using pinned image '${MC_IMAGE}'..."
docker run --rm \
    --user "${HOST_UID}:${HOST_GID}" \
    --entrypoint /bin/sh \
    --network "${NETWORK_NAME}" \
    -v "${BACKUP_PATH}:/backup" \
    -e HOME=/tmp \
    -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
    -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
    -e MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
    -e MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET}" \
    -e MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET}" \
    "${MC_IMAGE}" \
    -ec '
        mc alias set backup-src http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null
        mc mirror --overwrite "backup-src/${MINIO_MLFLOW_BUCKET}" "/backup/minio/${MINIO_MLFLOW_BUCKET}"
        mc mirror --overwrite "backup-src/${MINIO_DVC_BUCKET}" "/backup/minio/${MINIO_DVC_BUCKET}"
        mc mirror --overwrite "backup-src/${MINIO_AUDIT_BUCKET}" "/backup/minio/${MINIO_AUDIT_BUCKET}"
    '

echo "[backup] Generating SHA-256 manifest (${BACKUP_PATH}/manifest.sha256)..."
(
    cd "${BACKUP_PATH}"
    : > manifest.sha256
    find postgres minio -type f | LC_ALL=C sort | while IFS= read -r rel_file; do
        sha256sum "${rel_file}" >> manifest.sha256
    done
)

FILE_COUNT="$(wc -l < "${BACKUP_PATH}/manifest.sha256" | tr -d '[:space:]')"
TOTAL_SIZE="$(du -sh "${BACKUP_PATH}" | awk '{print $1}')"
MLFLOW_DUMP_SIZE="$(du -h "${BACKUP_PATH}/postgres/${MLFLOW_DB}.sql.gz" | awk '{print $1}')"
AIRFLOW_DUMP_SIZE="$(du -h "${BACKUP_PATH}/postgres/${AIRFLOW_DB}.sql.gz" | awk '{print $1}')"
MLFLOW_OBJ_COUNT="$(find "${BACKUP_PATH}/minio/${MINIO_MLFLOW_BUCKET}" -type f | wc -l | tr -d '[:space:]')"
DVC_OBJ_COUNT="$(find "${BACKUP_PATH}/minio/${MINIO_DVC_BUCKET}" -type f | wc -l | tr -d '[:space:]')"
AUDIT_OBJ_COUNT="$(find "${BACKUP_PATH}/minio/${MINIO_AUDIT_BUCKET}" -type f | wc -l | tr -d '[:space:]')"

echo "[backup] SUCCESS: Backup completed."
echo "[backup]   Backup directory : ${BACKUP_PATH}"
echo "[backup]   Total size       : ${TOTAL_SIZE}"
echo "[backup]   Manifest entries : ${FILE_COUNT} (${BACKUP_PATH}/manifest.sha256)"
echo "[backup]   PostgreSQL dumps : ${MLFLOW_DB} (${MLFLOW_DUMP_SIZE}), ${AIRFLOW_DB} (${AIRFLOW_DUMP_SIZE})"
echo "[backup]   MinIO objects    : ${MINIO_MLFLOW_BUCKET}=${MLFLOW_OBJ_COUNT}, ${MINIO_DVC_BUCKET}=${DVC_OBJ_COUNT}, ${MINIO_AUDIT_BUCKET}=${AUDIT_OBJ_COUNT}"
