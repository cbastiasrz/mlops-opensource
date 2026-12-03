# ==============================================================================
# Decoupled HTTP Audit Collector -> Partitioned Parquet in MinIO/S3 (non-root)
# ==============================================================================
FROM python:3.11.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY docker/requirements-audit-collector.txt /tmp/requirements-audit-collector.txt

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements-audit-collector.txt && \
    rm -f /tmp/requirements-audit-collector.txt && \
    find /opt/venv -type d -name '__pycache__' -exec rm -rf {} + && \
    find /opt/venv -type f -name '*.pyc' -delete

FROM python:3.11.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    HOME=/home/appuser

ARG APP_UID=1000
ARG APP_GID=1000

RUN groupadd --gid "${APP_GID}" appuser && \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

RUN mkdir -p /app/src /home/appuser && \
    chown -R appuser:appuser /app /home/appuser

COPY --chown=appuser:appuser src/__init__.py /app/src/__init__.py
COPY --chown=appuser:appuser src/common/__init__.py /app/src/common/__init__.py
COPY --chown=appuser:appuser src/common/contracts.py /app/src/common/contracts.py
COPY --chown=appuser:appuser src/audit_collector /app/src/audit_collector

USER appuser

EXPOSE 8090

CMD ["uvicorn", "src.audit_collector.main:app", "--host", "0.0.0.0", "--port", "8090"]
