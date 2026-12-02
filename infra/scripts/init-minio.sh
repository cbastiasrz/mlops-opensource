#!/bin/sh
set -eu

if [ "${HOME:-/}" = "/" ] || [ ! -w "${HOME:-/}" ]; then
    export HOME=/tmp
fi

MINIO_ENDPOINT="${MINIO_ENDPOINT:-http://minio:9000}"
MINIO_ALIAS="${MINIO_ALIAS:-local}"
MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET:-mlflow-artifacts}"
MINIO_POLICY_NAME="${MINIO_POLICY_NAME:-mlflow-artifacts-rw}"

: "${MINIO_ROOT_USER:?MINIO_ROOT_USER must be set}"
: "${MINIO_ROOT_PASSWORD:?MINIO_ROOT_PASSWORD must be set}"
: "${MLFLOW_S3_ACCESS_KEY:?MLFLOW_S3_ACCESS_KEY must be set}"
: "${MLFLOW_S3_SECRET_KEY:?MLFLOW_S3_SECRET_KEY must be set}"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
POLICY_FILE="${MLFLOW_S3_POLICY_FILE:-${SCRIPT_DIR}/mlflow-s3-policy.json}"

if [ ! -f "${POLICY_FILE}" ]; then
    echo "[init-minio] Policy file not found: ${POLICY_FILE}" >&2
    exit 1
fi

echo "[init-minio] Configuring MinIO alias '${MINIO_ALIAS}' at ${MINIO_ENDPOINT}..."
mc alias set "${MINIO_ALIAS}" "${MINIO_ENDPOINT}" "${MINIO_ROOT_USER}" "${MINIO_ROOT_PASSWORD}"

echo "[init-minio] Ensuring bucket '${MINIO_MLFLOW_BUCKET}' exists..."
mc mb --ignore-existing "${MINIO_ALIAS}/${MINIO_MLFLOW_BUCKET}"

echo "[init-minio] Creating/updating dedicated service user '${MLFLOW_S3_ACCESS_KEY}'..."
mc admin user add "${MINIO_ALIAS}" "${MLFLOW_S3_ACCESS_KEY}" "${MLFLOW_S3_SECRET_KEY}"

echo "[init-minio] Creating/updating least-privilege policy '${MINIO_POLICY_NAME}'..."
mc admin policy create "${MINIO_ALIAS}" "${MINIO_POLICY_NAME}" "${POLICY_FILE}"

echo "[init-minio] Attaching policy '${MINIO_POLICY_NAME}' to '${MLFLOW_S3_ACCESS_KEY}'..."
if ! attach_output="$(mc admin policy attach "${MINIO_ALIAS}" "${MINIO_POLICY_NAME}" --user "${MLFLOW_S3_ACCESS_KEY}" 2>&1)"; then
    case "${attach_output}" in
        *"already"*|*"Already"*)
            echo "[init-minio] Policy '${MINIO_POLICY_NAME}' already attached to '${MLFLOW_S3_ACCESS_KEY}'."
            ;;
        *)
            echo "${attach_output}" >&2
            exit 1
            ;;
    esac
fi

echo "[init-minio] MinIO initialization completed."
