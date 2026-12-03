#!/bin/sh
set -eu

if [ "${HOME:-/}" = "/" ] || [ ! -w "${HOME:-/}" ]; then
    export HOME=/tmp
fi

MINIO_ENDPOINT="${MINIO_ENDPOINT:-http://minio:9000}"
MINIO_ALIAS="${MINIO_ALIAS:-local}"

MINIO_MLFLOW_BUCKET="${MINIO_MLFLOW_BUCKET:-mlflow-artifacts}"
MINIO_POLICY_NAME="${MINIO_POLICY_NAME:-mlflow-artifacts-rw}"

MINIO_DVC_BUCKET="${MINIO_DVC_BUCKET:-dvc-storage}"
MINIO_DVC_POLICY_NAME="${MINIO_DVC_POLICY_NAME:-dvc-storage-rw}"

MINIO_AUDIT_BUCKET="${MINIO_AUDIT_BUCKET:-inference-logs}"
MINIO_AUDIT_POLICY_NAME="${MINIO_AUDIT_POLICY_NAME:-inference-logs-rw}"

: "${MINIO_ROOT_USER:?MINIO_ROOT_USER must be set}"
: "${MINIO_ROOT_PASSWORD:?MINIO_ROOT_PASSWORD must be set}"
: "${MLFLOW_S3_ACCESS_KEY:?MLFLOW_S3_ACCESS_KEY must be set}"
: "${MLFLOW_S3_SECRET_KEY:?MLFLOW_S3_SECRET_KEY must be set}"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
MLFLOW_POLICY_FILE="${MLFLOW_S3_POLICY_FILE:-${SCRIPT_DIR}/mlflow-s3-policy.json}"
DVC_POLICY_FILE="${DVC_S3_POLICY_FILE:-${SCRIPT_DIR}/dvc-s3-policy.json}"
AUDIT_POLICY_FILE="${AUDIT_S3_POLICY_FILE:-${SCRIPT_DIR}/audit-s3-policy.json}"

if [ ! -f "${MLFLOW_POLICY_FILE}" ]; then
    echo "[init-minio] Policy file not found: ${MLFLOW_POLICY_FILE}" >&2
    exit 1
fi

setup_bucket_and_user() {
    bucket="$1"
    access_key="$2"
    secret_key="$3"
    policy_name="$4"
    policy_file="$5"

    echo "[init-minio] Ensuring bucket '${bucket}' exists..."
    mc mb --ignore-existing "${MINIO_ALIAS}/${bucket}"

    echo "[init-minio] Creating/updating dedicated service user '${access_key}'..."
    mc admin user add "${MINIO_ALIAS}" "${access_key}" "${secret_key}"

    echo "[init-minio] Creating/updating least-privilege policy '${policy_name}'..."
    mc admin policy create "${MINIO_ALIAS}" "${policy_name}" "${policy_file}"

    echo "[init-minio] Attaching policy '${policy_name}' to '${access_key}'..."
    if ! attach_output="$(mc admin policy attach "${MINIO_ALIAS}" "${policy_name}" --user "${access_key}" 2>&1)"; then
        case "${attach_output}" in
            *"already"*|*"Already"*)
                echo "[init-minio] Policy '${policy_name}' already attached to '${access_key}'."
                ;;
            *)
                echo "${attach_output}" >&2
                exit 1
                ;;
        esac
    fi
}

echo "[init-minio] Configuring MinIO alias '${MINIO_ALIAS}' at ${MINIO_ENDPOINT}..."
attempt=1
max_attempts=15
until mc alias set "${MINIO_ALIAS}" "${MINIO_ENDPOINT}" "${MINIO_ROOT_USER}" "${MINIO_ROOT_PASSWORD}"; do
    if [ "${attempt}" -ge "${max_attempts}" ]; then
        echo "[init-minio] ERROR: Failed to connect to MinIO at ${MINIO_ENDPOINT} after ${max_attempts} attempts." >&2
        exit 1
    fi
    echo "[init-minio] MinIO not ready yet (attempt ${attempt}/${max_attempts}); retrying in 1s..." >&2
    attempt=$((attempt + 1))
    sleep 1
done

setup_bucket_and_user \
    "${MINIO_MLFLOW_BUCKET}" \
    "${MLFLOW_S3_ACCESS_KEY}" \
    "${MLFLOW_S3_SECRET_KEY}" \
    "${MINIO_POLICY_NAME}" \
    "${MLFLOW_POLICY_FILE}"

echo "[init-minio] Ensuring DVC bucket '${MINIO_DVC_BUCKET}' exists..."
mc mb --ignore-existing "${MINIO_ALIAS}/${MINIO_DVC_BUCKET}"

if [ -n "${DVC_S3_ACCESS_KEY:-}" ] && [ -n "${DVC_S3_SECRET_KEY:-}" ]; then
    if [ ! -f "${DVC_POLICY_FILE}" ]; then
        echo "[init-minio] Policy file not found: ${DVC_POLICY_FILE}" >&2
        exit 1
    fi
    setup_bucket_and_user \
        "${MINIO_DVC_BUCKET}" \
        "${DVC_S3_ACCESS_KEY}" \
        "${DVC_S3_SECRET_KEY}" \
        "${MINIO_DVC_POLICY_NAME}" \
        "${DVC_POLICY_FILE}"
fi

echo "[init-minio] Ensuring Audit bucket '${MINIO_AUDIT_BUCKET}' exists..."
mc mb --ignore-existing "${MINIO_ALIAS}/${MINIO_AUDIT_BUCKET}"

if [ -n "${AUDIT_S3_ACCESS_KEY:-}" ] && [ -n "${AUDIT_S3_SECRET_KEY:-}" ]; then
    if [ ! -f "${AUDIT_POLICY_FILE}" ]; then
        echo "[init-minio] Policy file not found: ${AUDIT_POLICY_FILE}" >&2
        exit 1
    fi
    setup_bucket_and_user \
        "${MINIO_AUDIT_BUCKET}" \
        "${AUDIT_S3_ACCESS_KEY}" \
        "${AUDIT_S3_SECRET_KEY}" \
        "${MINIO_AUDIT_POLICY_NAME}" \
        "${AUDIT_POLICY_FILE}"
fi

echo "[init-minio] MinIO initialization completed."
