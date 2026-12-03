#!/usr/bin/env bash
set -euo pipefail

POSTGRES_ADMIN_USER="${POSTGRES_USER:-postgres}"
POSTGRES_ADMIN_DB="${POSTGRES_DB:-postgres}"
MLFLOW_DB="${MLFLOW_DB:-mlflow_db}"
AIRFLOW_DB="${AIRFLOW_DB:-airflow_db}"

create_db_if_not_exists() {
    local db_name="$1"
    echo "[init-postgres] Ensuring database '${db_name}' exists..."
    psql -v ON_ERROR_STOP=1 \
        --username "${POSTGRES_ADMIN_USER}" \
        --dbname "${POSTGRES_ADMIN_DB}" \
        --set=db_name="${db_name}" <<'EOSQL'
SELECT format('CREATE DATABASE %I', :'db_name')
WHERE NOT EXISTS (
    SELECT 1 FROM pg_database WHERE datname = :'db_name'
)\gexec
EOSQL
}

create_db_if_not_exists "${MLFLOW_DB}"
create_db_if_not_exists "${AIRFLOW_DB}"

echo "[init-postgres] Database initialization completed."
