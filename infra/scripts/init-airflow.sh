#!/usr/bin/env bash
set -euo pipefail

: "${POSTGRES_USER:?POSTGRES_USER must be set}"
: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set}"
: "${AIRFLOW_ADMIN_USER:?AIRFLOW_ADMIN_USER must be set}"
: "${AIRFLOW_ADMIN_PASSWORD:?AIRFLOW_ADMIN_PASSWORD must be set}"

POSTGRES_HOST="${POSTGRES_HOST:-postgres}"
POSTGRES_PORT="${POSTGRES_PORT:-5432}"
POSTGRES_ADMIN_DB="${POSTGRES_DB:-postgres}"
AIRFLOW_DB="${AIRFLOW_DB:-airflow_db}"

echo "[init-airflow] Ensuring PostgreSQL database '${AIRFLOW_DB}' exists (compatible with existing pg_data)..."
python - <<'PY'
import os
import psycopg2
from psycopg2 import sql

conn = psycopg2.connect(
    host=os.environ.get("POSTGRES_HOST", "postgres"),
    port=int(os.environ.get("POSTGRES_PORT", "5432")),
    dbname=os.environ.get("POSTGRES_DB", "postgres"),
    user=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
)
conn.autocommit = True
db_name = os.environ.get("AIRFLOW_DB", "airflow_db")
with conn.cursor() as cur:
    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
    if cur.fetchone() is None:
        cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
        print(f"[init-airflow] Created database '{db_name}'.")
    else:
        print(f"[init-airflow] Database '{db_name}' already exists.")
conn.close()
PY

echo "[init-airflow] Running Airflow database migrations..."
airflow db migrate

echo "[init-airflow] Ensuring Airflow admin user '${AIRFLOW_ADMIN_USER}' exists..."
if ! airflow users list 2>/dev/null | awk '{print $1}' | grep -qx "${AIRFLOW_ADMIN_USER}"; then
    airflow users create \
        --username "${AIRFLOW_ADMIN_USER}" \
        --password "${AIRFLOW_ADMIN_PASSWORD}" \
        --firstname "MLOps" \
        --lastname "Admin" \
        --role "Admin" \
        --email "${AIRFLOW_ADMIN_EMAIL:-admin@mlops.local}"
fi

upsert_connection() {
    local conn_id="$1"
    local login="$2"
    local secret="$3"
    local endpoint="$4"
    local bucket="$5"

    if [[ -z "${login}" || -z "${secret}" ]]; then
        echo "[init-airflow] Skipping connection '${conn_id}' (credentials not provided)."
        return 0
    fi

    echo "[init-airflow] Upserting encrypted Airflow connection '${conn_id}'..."
    airflow connections delete "${conn_id}" >/dev/null 2>&1 || true
    airflow connections add "${conn_id}" \
        --conn-type "aws" \
        --conn-login "${login}" \
        --conn-password "${secret}" \
        --conn-extra "{\"endpoint_url\": \"${endpoint}\", \"bucket\": \"${bucket}\"}"
}

upsert_connection \
    "dvc_s3" \
    "${DVC_S3_ACCESS_KEY:-}" \
    "${DVC_S3_SECRET_KEY:-}" \
    "${DVC_S3_ENDPOINT_URL:-http://minio:9000}" \
    "${MINIO_DVC_BUCKET:-dvc-storage}"

upsert_connection \
    "audit_s3" \
    "${AUDIT_S3_ACCESS_KEY:-}" \
    "${AUDIT_S3_SECRET_KEY:-}" \
    "${AUDIT_S3_ENDPOINT_URL:-http://minio:9000}" \
    "${MINIO_AUDIT_BUCKET:-inference-logs}"

echo "[init-airflow] Configuring resource pools (cpu_training_pool=2, gpu_training_pool=1)..."
airflow pools set cpu_training_pool 2 "Bounded CPU training pool for local/cluster execution"
airflow pools set gpu_training_pool 1 "Exclusive GPU training pool"

echo "[init-airflow] Apache Airflow initialization completed."
