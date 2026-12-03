# ==============================================================================
# Isolated Drift Monitoring Container: monitoring-evidently (numpy 2.0.x pinned)
# ==============================================================================
FROM python:3.11.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY docker/runtimes/requirements-monitoring-evidently.txt /tmp/requirements-evidently.txt

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements-evidently.txt && \
    rm -f /tmp/requirements-evidently.txt && \
    find /opt/venv -type d -name '__pycache__' -exec rm -rf {} + && \
    find /opt/venv -type f -name '*.pyc' -delete

FROM python:3.11.11-slim-bookworm AS runtime

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    HOME=/home/appuser

RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid "${APP_GID}" appuser && \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

RUN mkdir -p /app/src /app/monitoring /app/models /app/.dvc /app/data/raw /app/data/processed /tmp/monitoring_reports /home/appuser && \
    chown -R appuser:appuser /app /tmp/monitoring_reports /home/appuser

COPY --chown=appuser:appuser src/__init__.py /app/src/__init__.py
COPY --chown=appuser:appuser src/common /app/src/common
COPY --chown=appuser:appuser src/data /app/src/data
COPY --chown=appuser:appuser monitoring /app/monitoring
COPY --chown=appuser:appuser models/catalog.yaml /app/models/catalog.yaml
COPY --chown=appuser:appuser .dvc/config /app/.dvc/config
COPY --chown=appuser:appuser dvc.yaml /app/dvc.yaml
COPY --chown=appuser:appuser dvc.lock /app/dvc.lock
COPY --chown=appuser:appuser data/raw/breast_cancer.csv.dvc /app/data/raw/breast_cancer.csv.dvc

USER appuser

RUN git init -q /app

CMD ["python", "-m", "monitoring.evidently.drift", "--help"]
