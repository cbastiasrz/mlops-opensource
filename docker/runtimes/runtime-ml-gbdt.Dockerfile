# ==============================================================================
# Golden Runtime: runtime-ml-gbdt / XGBoost (targets: worker | trainer)
# ==============================================================================
FROM python:3.11.11-slim-bookworm AS worker-builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY docker/runtimes/requirements-runtime-gbdt-worker.txt /tmp/requirements-worker.txt

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements-worker.txt && \
    rm -f /tmp/requirements-worker.txt && \
    find /opt/venv -type d -name '__pycache__' -exec rm -rf {} + && \
    find /opt/venv -type f -name '*.pyc' -delete

# --- Target: worker (minimal HTTP inference runtime with OpenMP) --------------
FROM python:3.11.11-slim-bookworm AS worker

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    HOME=/home/appuser \
    RUNTIME_GROUP=runtime-ml-gbdt

ARG APP_UID=1000
ARG APP_GID=1000

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid "${APP_GID}" appuser && \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/bash appuser

COPY --from=worker-builder /opt/venv /opt/venv

WORKDIR /app

RUN mkdir -p /app/src /app/models /home/appuser /var/lib/mlops/model_cache && \
    chown -R appuser:appuser /app /home/appuser /var/lib/mlops

COPY --chown=appuser:appuser src/__init__.py /app/src/__init__.py
COPY --chown=appuser:appuser src/common /app/src/common
COPY --chown=appuser:appuser src/runtime /app/src/runtime
COPY --chown=appuser:appuser models/catalog.yaml /app/models/catalog.yaml

USER appuser

EXPOSE 8001

CMD ["uvicorn", "src.runtime.app:app", "--host", "0.0.0.0", "--port", "8001"]

# --- Target: trainer (isolated XGBoost training + DVC + MLflow registration) --
FROM worker-builder AS trainer-builder

COPY docker/runtimes/requirements-runtime-gbdt-trainer.txt /tmp/requirements-trainer.txt

RUN /opt/venv/bin/pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements-trainer.txt && \
    rm -f /tmp/requirements-trainer.txt && \
    find /opt/venv -type d -name '__pycache__' -exec rm -rf {} + && \
    find /opt/venv -type f -name '*.pyc' -delete

FROM python:3.11.11-slim-bookworm AS trainer

ARG APP_UID=1000
ARG APP_GID=1000
ARG GIT_COMMIT=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    HOME=/home/appuser \
    GIT_COMMIT="${GIT_COMMIT}"

RUN apt-get update && \
    apt-get install -y --no-install-recommends git libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid "${APP_GID}" appuser && \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/bash appuser

COPY --from=trainer-builder /opt/venv /opt/venv

WORKDIR /app

RUN mkdir -p /app/src /app/models /app/.dvc /app/data/raw /app/data/processed /home/appuser && \
    chown -R appuser:appuser /app /home/appuser

COPY --chown=appuser:appuser src /app/src
COPY --chown=appuser:appuser models/catalog.yaml /app/models/catalog.yaml
COPY --chown=appuser:appuser .dvc/config /app/.dvc/config
COPY --chown=appuser:appuser dvc.yaml /app/dvc.yaml
COPY --chown=appuser:appuser dvc.lock /app/dvc.lock
COPY --chown=appuser:appuser data/raw/breast_cancer.csv.dvc /app/data/raw/breast_cancer.csv.dvc

USER appuser

RUN git init -q /app

CMD ["python", "-m", "src.models.train_xgb", "--help"]
