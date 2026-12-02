FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GIT_PYTHON_REFRESH=quiet \
    DVC_CACHE_DIR=/tmp/dvc-cache \
    HOME=/home/trainer

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl git && \
    rm -rf /var/lib/apt/lists/*

ARG TRAINER_UID=1000
ARG TRAINER_GID=1000

RUN groupadd --gid "${TRAINER_GID}" trainer && \
    useradd --uid "${TRAINER_UID}" --gid "${TRAINER_GID}" --create-home --shell /bin/bash trainer

COPY docker/requirements-training.txt /tmp/requirements-training.txt
RUN pip install --no-cache-dir -r /tmp/requirements-training.txt && \
    rm -f /tmp/requirements-training.txt

RUN git config --system --add safe.directory /workspace && \
    mkdir -p /workspace /tmp/dvc-cache /home/trainer/.cache /home/trainer/.prefect \
        /var/lib/mlops/inference_logs /var/lib/mlops/monitoring_reports && \
    chown -R trainer:trainer /workspace /tmp/dvc-cache /home/trainer \
        /var/lib/mlops/inference_logs /var/lib/mlops/monitoring_reports

WORKDIR /workspace

USER trainer

CMD ["bash", "/workspace/infra/scripts/start-prefect-worker.sh"]
