#!/usr/bin/env bash
set -euo pipefail

ORIG_PWD="$(pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage: infra/scripts/restore.sh --backup-dir <path> [MODE OPTIONS]

Verify and restore PostgreSQL databases (MLflow and Airflow) and MinIO object
storage buckets (mlflow-artifacts, dvc-storage, inference-logs) from a backup
created by infra/scripts/backup.sh.

Required:
  --backup-dir <path>      Path to the backup directory containing manifest.sha256.

Modes (choose --verify-drill OR one/both of the restore modes):
  --verify-drill           Safe, non-destructive restore drill:
                           1. Verifies manifest.sha256 checksums.
                           2. Restores MLflow and Airflow dumps into temporary DBs
                              ('mlflow_db_restore_drill' and 'airflow_db_restore_drill',
                              both automatically dropped via trap on exit).
                           3. Compares row counts on MLflow tables (experiments, runs,
                              registered_models, model_versions) and stable Airflow tables
                              (dag, slot_pool, alembic_version) against live DBs.
                           4. Compares backed-up MinIO objects (MLmodel, DVC, Parquet)
                              against all 3 live MinIO buckets.

  --target-db <db_name>    Restore a SQL dump into the specified PostgreSQL database.
  --dump-file <file>       Path to the .sql or .sql.gz dump file (required with --target-db;
                           may be absolute or relative to --backup-dir / current directory).

  --restore-minio          Mirror backed-up MinIO directories back into MinIO buckets.

  -h, --help               Show this help message.
EOF
}

BACKUP_DIR_ARG=""
VERIFY_DRILL=false
TARGET_DB=""
DUMP_FILE=""
RESTORE_MINIO=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backup-dir)
            if [[ $# -lt 2 || -z "${2}" ]]; then
                echo "[restore] ERROR: --backup-dir requires a non-empty path." >&2
                exit 1
            fi
            BACKUP_DIR_ARG="$2"
            shift 2
            ;;
        --verify-drill)
            VERIFY_DRILL=true
            shift
            ;;
        --target-db)
            if [[ $# -lt 2 || -z "${2}" ]]; then
                echo "[restore] ERROR: --target-db requires a database name." >&2
                exit 1
            fi
            TARGET_DB="$2"
            shift 2
            ;;
        --dump-file)
            if [[ $# -lt 2 || -z "${2}" ]]; then
                echo "[restore] ERROR: --dump-file requires a file path." >&2
                exit 1
            fi
            DUMP_FILE="$2"
            shift 2
            ;;
        --restore-minio)
            RESTORE_MINIO=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[restore] ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "${BACKUP_DIR_ARG}" ]]; then
    echo "[restore] ERROR: --backup-dir <path> is required." >&2
    usage >&2
    exit 1
fi

if [[ -n "${TARGET_DB}" && -z "${DUMP_FILE}" ]] || [[ -z "${TARGET_DB}" && -n "${DUMP_FILE}" ]]; then
    echo "[restore] ERROR: --target-db and --dump-file must be provided together." >&2
    exit 1
fi

if [[ "${VERIFY_DRILL}" == "false" && -z "${TARGET_DB}" && "${RESTORE_MINIO}" == "false" ]]; then
    echo "[restore] ERROR: Specify --verify-drill, --target-db + --dump-file, and/or --restore-minio." >&2
    usage >&2
    exit 1
fi

if [[ "${VERIFY_DRILL}" == "true" && ( -n "${TARGET_DB}" || "${RESTORE_MINIO}" == "true" ) ]]; then
    echo "[restore] ERROR: --verify-drill cannot be combined with destructive restore flags (--target-db / --restore-minio)." >&2
    exit 1
fi

if [[ "${BACKUP_DIR_ARG}" = /* ]]; then
    BACKUP_PATH="${BACKUP_DIR_ARG}"
else
    BACKUP_PATH="${ORIG_PWD}/${BACKUP_DIR_ARG}"
fi

if [[ ! -d "${BACKUP_PATH}" ]]; then
    echo "[restore] ERROR: Backup directory does not exist: ${BACKUP_PATH}" >&2
    exit 1
fi
BACKUP_PATH="$(cd -- "${BACKUP_PATH}" && pwd)"

cd "${REPO_ROOT}"

ENV_FILE="infra/.env"
COMPOSE_FILE="infra/docker-compose.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "[restore] ERROR: Missing ${ENV_FILE}. Run 'make env-init' first." >&2
    exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
    echo "[restore] ERROR: Missing ${COMPOSE_FILE}." >&2
    exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

: "${POSTGRES_USER:?POSTGRES_USER must be set in infra/.env}"
: "${MINIO_ROOT_USER:?MINIO_ROOT_USER must be set in infra/.env}"
: "${MINIO_ROOT_PASSWORD:?MINIO_ROOT_PASSWORD must be set in infra/.env}"

POSTGRES_ADMIN_DB="${POSTGRES_DB:-postgres}"
MLFLOW_DB="${MLFLOW_DB:-mlflow_db}"
AIRFLOW_DB="${AIRFLOW_DB:-airflow_db}"
MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET:-mlflow-artifacts}"
MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET:-dvc-storage}"
MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET:-inference-logs}"

COMPOSE=(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")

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
        echo "[restore] ERROR: Could not resolve pinned minio-init image from ${COMPOSE_FILE}." >&2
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
        echo "[restore] ERROR: Service '${service}' is not running." >&2
        exit 1
    fi
    local state
    state="$(docker inspect --format '{{.State.Status}}' "${cid}")"
    if [[ "${state}" != "running" ]]; then
        echo "[restore] ERROR: Service '${service}' is in state '${state}' (expected 'running')." >&2
        exit 1
    fi
}

verify_manifest() {
    local manifest_file="${BACKUP_PATH}/manifest.sha256"
    if [[ ! -f "${manifest_file}" ]]; then
        echo "[restore] ERROR: Missing checksum manifest: ${manifest_file}" >&2
        exit 1
    fi
    echo "[restore] Verifying SHA-256 checksums from ${manifest_file}..."
    (
        cd "${BACKUP_PATH}"
        sha256sum -c manifest.sha256 >/dev/null
    )
    local count
    count="$(wc -l < "${manifest_file}" | tr -d '[:space:]')"
    echo "[restore] Verified ${count} file checksums successfully."
}

validate_db_name() {
    local db_name="$1"
    if [[ ! "${db_name}" =~ ^[a-zA-Z0-9_]+$ ]]; then
        echo "[restore] ERROR: Invalid PostgreSQL database identifier: '${db_name}'." >&2
        exit 1
    fi
}

restore_sql_dump_to_db() {
    local db_name="$1"
    local dump_path="$2"
    validate_db_name "${db_name}"

    if [[ ! -f "${dump_path}" ]]; then
        echo "[restore] ERROR: Dump file not found: ${dump_path}" >&2
        exit 1
    fi

    echo "[restore] Restoring '${dump_path}' into PostgreSQL database '${db_name}'..."
    if [[ "${dump_path}" == *.gz ]]; then
        gzip -t "${dump_path}"
        gunzip -c "${dump_path}" | "${COMPOSE[@]}" exec -T postgres psql \
            -v ON_ERROR_STOP=1 \
            -U "${POSTGRES_USER}" \
            -d "${db_name}" >/dev/null
    else
        "${COMPOSE[@]}" exec -T postgres psql \
            -v ON_ERROR_STOP=1 \
            -U "${POSTGRES_USER}" \
            -d "${db_name}" < "${dump_path}" >/dev/null
    fi
}

compare_db_tables() {
    local live_db="$1"
    local drill_db="$2"
    shift 2
    local tables=("$@")

    echo "[restore] Comparing table row counts between live '${live_db}' and restored '${drill_db}'..."
    for tbl in "${tables[@]}"; do
        local live_count
        local restored_count
        live_count="$("${COMPOSE[@]}" exec -T postgres psql -tA -v ON_ERROR_STOP=1 -U "${POSTGRES_USER}" -d "${live_db}" -c "SELECT COUNT(*) FROM ${tbl};" | tr -d '[:space:]')"
        restored_count="$("${COMPOSE[@]}" exec -T postgres psql -tA -v ON_ERROR_STOP=1 -U "${POSTGRES_USER}" -d "${drill_db}" -c "SELECT COUNT(*) FROM ${tbl};" | tr -d '[:space:]')"

        if [[ -z "${live_count}" || -z "${restored_count}" || "${live_count}" != "${restored_count}" ]]; then
            echo "[restore] ERROR: Row count mismatch for '${live_db}.${tbl}': live=${live_count}, restored=${restored_count}." >&2
            exit 1
        fi
        echo "[restore]   ${live_db}.${tbl}: live=${live_count}, restored=${restored_count} (OK)"
    done
}

run_verify_drill() {
    ensure_service_running "postgres"
    ensure_service_running "minio"

    verify_manifest

    local mlflow_dump="${BACKUP_PATH}/postgres/${MLFLOW_DB}.sql.gz"
    local airflow_dump="${BACKUP_PATH}/postgres/${AIRFLOW_DB}.sql.gz"

    if [[ ! -f "${mlflow_dump}" ]]; then
        echo "[restore] ERROR: Missing MLflow dump: ${mlflow_dump}" >&2
        exit 1
    fi
    if [[ ! -f "${airflow_dump}" ]]; then
        echo "[restore] ERROR: Missing Airflow dump: ${airflow_dump}" >&2
        exit 1
    fi
    gzip -t "${mlflow_dump}"
    gzip -t "${airflow_dump}"

    MLFLOW_DRILL_DB="mlflow_db_restore_drill"
    AIRFLOW_DRILL_DB="airflow_db_restore_drill"
    cleanup_drill_dbs() {
        for tmp_db in "${MLFLOW_DRILL_DB}" "${AIRFLOW_DRILL_DB}"; do
            echo "[restore] Cleaning up temporary drill database '${tmp_db}'..."
            "${COMPOSE[@]}" exec -T postgres psql \
                -v ON_ERROR_STOP=1 \
                -U "${POSTGRES_USER}" \
                -d "${POSTGRES_ADMIN_DB}" \
                -c "DROP DATABASE IF EXISTS ${tmp_db} WITH (FORCE);" >/dev/null 2>&1 || true
        done
    }
    trap cleanup_drill_dbs EXIT

    for tmp_db in "${MLFLOW_DRILL_DB}" "${AIRFLOW_DRILL_DB}"; do
        echo "[restore] Creating temporary drill database '${tmp_db}'..."
        "${COMPOSE[@]}" exec -T postgres psql \
            -v ON_ERROR_STOP=1 \
            -U "${POSTGRES_USER}" \
            -d "${POSTGRES_ADMIN_DB}" \
            -c "DROP DATABASE IF EXISTS ${tmp_db} WITH (FORCE);" >/dev/null
        "${COMPOSE[@]}" exec -T postgres psql \
            -v ON_ERROR_STOP=1 \
            -U "${POSTGRES_USER}" \
            -d "${POSTGRES_ADMIN_DB}" \
            -c "CREATE DATABASE ${tmp_db};" >/dev/null
    done

    restore_sql_dump_to_db "${MLFLOW_DRILL_DB}" "${mlflow_dump}"
    compare_db_tables "${MLFLOW_DB}" "${MLFLOW_DRILL_DB}" experiments runs registered_models model_versions

    restore_sql_dump_to_db "${AIRFLOW_DRILL_DB}" "${airflow_dump}"
    compare_db_tables "${AIRFLOW_DB}" "${AIRFLOW_DRILL_DB}" dag slot_pool alembic_version

    local mc_image
    local network_name
    mc_image="$(resolve_mc_image)"
    network_name="$(resolve_network_name)"

    echo "[restore] Verifying backed-up MinIO objects against live buckets using pinned image '${mc_image}'..."
    local mlflow_live_json
    local dvc_live_json
    local audit_live_json

    mlflow_live_json="$(docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
        -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
        -e MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
        "${mc_image}" \
        -ec 'mc alias set verify http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null && mc ls --recursive --json "verify/${MINIO_MLFLOW_BUCKET}"')"

    dvc_live_json="$(docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
        -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
        -e MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET}" \
        "${mc_image}" \
        -ec 'mc alias set verify http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null && mc ls --recursive --json "verify/${MINIO_DVC_BUCKET}"')"

    audit_live_json="$(docker run --rm --entrypoint /bin/sh --network "${network_name}" \
        -e HOME=/tmp \
        -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
        -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
        -e MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET}" \
        "${mc_image}" \
        -ec 'mc alias set verify http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null && mc ls --recursive --json "verify/${MINIO_AUDIT_BUCKET}"')"

    BACKUP_PATH="${BACKUP_PATH}" \
    MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
    MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET}" \
    MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET}" \
    MLFLOW_LIVE_JSON="${mlflow_live_json}" \
    DVC_LIVE_JSON="${dvc_live_json}" \
    AUDIT_LIVE_JSON="${audit_live_json}" \
    python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

backup_root = Path(os.environ["BACKUP_PATH"]) / "minio"


def parse_mc_json(raw: str) -> dict[str, int]:
    objs: dict[str, int] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if item.get("type") != "file":
            continue
        key = str(item.get("key", "")).lstrip("/")
        if key:
            objs[key] = int(item.get("size", 0))
    return objs


def scan_local_bucket(bucket_dir: Path) -> dict[str, int]:
    if not bucket_dir.is_dir():
        print(f"[restore] ERROR: Missing backed-up MinIO bucket directory: {bucket_dir}", file=sys.stderr)
        sys.exit(1)
    objs: dict[str, int] = {}
    for path in bucket_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(bucket_dir).as_posix()
            objs[rel] = path.stat().st_size
    return objs


def compare_bucket(bucket_name: str, live_raw: str, require_substring: str) -> None:
    live_objs = parse_mc_json(live_raw)
    backup_objs = scan_local_bucket(backup_root / bucket_name)

    missing = sorted(set(live_objs) - set(backup_objs))
    extra = sorted(set(backup_objs) - set(live_objs))
    size_mismatches = sorted(
        k for k in (set(live_objs) & set(backup_objs)) if live_objs[k] != backup_objs[k]
    )

    if missing or extra or size_mismatches:
        print(
            f"[restore] ERROR: MinIO bucket '{bucket_name}' mismatch "
            f"(missing={len(missing)}, extra={len(extra)}, size_mismatches={len(size_mismatches)})",
            file=sys.stderr,
        )
        if missing:
            print(f"  Missing sample: {missing[:5]}", file=sys.stderr)
        if extra:
            print(f"  Extra sample: {extra[:5]}", file=sys.stderr)
        if size_mismatches:
            print(f"  Size mismatch sample: {size_mismatches[:5]}", file=sys.stderr)
        sys.exit(1)

    matching_markers = [k for k in backup_objs if require_substring in k]
    if live_objs and not matching_markers:
        print(
            f"[restore] ERROR: Expected objects matching '{require_substring}' in bucket '{bucket_name}', found none.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"[restore]   MinIO bucket '{bucket_name}': {len(backup_objs)} objects match live bucket "
        f"({len(matching_markers)} matching '{require_substring}') (OK)"
    )


compare_bucket(os.environ["MINIO_MLFLOW_BUCKET"], os.environ["MLFLOW_LIVE_JSON"], "MLmodel")
compare_bucket(os.environ["MINIO_DVC_BUCKET"], os.environ["DVC_LIVE_JSON"], "files/md5/")
compare_bucket(os.environ["MINIO_AUDIT_BUCKET"], os.environ["AUDIT_LIVE_JSON"], ".parquet")
PY

    echo "[restore] SUCCESS: Non-destructive restore verification drill passed."
}

run_target_db_restore() {
    ensure_service_running "postgres"
    validate_db_name "${TARGET_DB}"

    local resolved_dump=""
    if [[ -f "${DUMP_FILE}" ]]; then
        resolved_dump="${DUMP_FILE}"
    elif [[ -f "${ORIG_PWD}/${DUMP_FILE}" ]]; then
        resolved_dump="${ORIG_PWD}/${DUMP_FILE}"
    elif [[ -f "${BACKUP_PATH}/${DUMP_FILE}" ]]; then
        resolved_dump="${BACKUP_PATH}/${DUMP_FILE}"
    else
        echo "[restore] ERROR: Could not locate dump file '${DUMP_FILE}'." >&2
        exit 1
    fi

    local db_exists
    db_exists="$("${COMPOSE[@]}" exec -T postgres psql -tA -U "${POSTGRES_USER}" -d "${POSTGRES_ADMIN_DB}" \
        -c "SELECT 1 FROM pg_database WHERE datname = '${TARGET_DB}';" | tr -d '[:space:]')"

    if [[ "${db_exists}" != "1" ]]; then
        echo "[restore] Target database '${TARGET_DB}' does not exist; creating it..."
        "${COMPOSE[@]}" exec -T postgres psql -v ON_ERROR_STOP=1 -U "${POSTGRES_USER}" -d "${POSTGRES_ADMIN_DB}" \
            -c "CREATE DATABASE ${TARGET_DB};" >/dev/null
    fi

    restore_sql_dump_to_db "${TARGET_DB}" "${resolved_dump}"
    echo "[restore] SUCCESS: Restored '${resolved_dump}' into PostgreSQL database '${TARGET_DB}'."
}

run_minio_restore() {
    ensure_service_running "minio"

    local mlflow_dir="${BACKUP_PATH}/minio/${MINIO_MLFLOW_BUCKET}"
    local dvc_dir="${BACKUP_PATH}/minio/${MINIO_DVC_BUCKET}"
    local audit_dir="${BACKUP_PATH}/minio/${MINIO_AUDIT_BUCKET}"
    if [[ ! -d "${mlflow_dir}" || ! -d "${dvc_dir}" || ! -d "${audit_dir}" ]]; then
        echo "[restore] ERROR: Missing backed-up MinIO directories under '${BACKUP_PATH}/minio/'." >&2
        exit 1
    fi

    local mc_image
    local network_name
    local host_uid
    local host_gid
    mc_image="$(resolve_mc_image)"
    network_name="$(resolve_network_name)"
    host_uid="$(id -u)"
    host_gid="$(id -g)"

    echo "[restore] Restoring MinIO buckets ('${MINIO_MLFLOW_BUCKET}', '${MINIO_DVC_BUCKET}', '${MINIO_AUDIT_BUCKET}') using pinned image '${mc_image}'..."
    docker run --rm \
        --user "${host_uid}:${host_gid}" \
        --entrypoint /bin/sh \
        --network "${network_name}" \
        -v "${BACKUP_PATH}:/backup:ro" \
        -e HOME=/tmp \
        -e MINIO_ROOT_USER="${MINIO_ROOT_USER}" \
        -e MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD}" \
        -e MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET}" \
        -e MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET}" \
        -e MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET}" \
        "${mc_image}" \
        -ec '
            mc alias set restore-dst http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null
            mc mb --ignore-existing "restore-dst/${MINIO_MLFLOW_BUCKET}" >/dev/null
            mc mb --ignore-existing "restore-dst/${MINIO_DVC_BUCKET}" >/dev/null
            mc mb --ignore-existing "restore-dst/${MINIO_AUDIT_BUCKET}" >/dev/null
            mc mirror --overwrite "/backup/minio/${MINIO_MLFLOW_BUCKET}" "restore-dst/${MINIO_MLFLOW_BUCKET}"
            mc mirror --overwrite "/backup/minio/${MINIO_DVC_BUCKET}" "restore-dst/${MINIO_DVC_BUCKET}"
            mc mirror --overwrite "/backup/minio/${MINIO_AUDIT_BUCKET}" "restore-dst/${MINIO_AUDIT_BUCKET}"
        '

    echo "[restore] SUCCESS: Restored MinIO buckets '${MINIO_MLFLOW_BUCKET}', '${MINIO_DVC_BUCKET}', and '${MINIO_AUDIT_BUCKET}'."
}

if [[ "${VERIFY_DRILL}" == "true" ]]; then
    run_verify_drill
    exit 0
fi

verify_manifest

if [[ -n "${TARGET_DB}" ]]; then
    run_target_db_restore
fi

if [[ "${RESTORE_MINIO}" == "true" ]]; then
    run_minio_restore
fi
