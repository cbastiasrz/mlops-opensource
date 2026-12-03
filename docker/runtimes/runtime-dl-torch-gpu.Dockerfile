# ==============================================================================
# Golden Runtime GPU Template: runtime-dl-torch-gpu (profile: gpu)
# ==============================================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime AS worker

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HOME=/home/appuser \
    RUNTIME_GROUP=runtime-dl-torch-gpu

ARG APP_UID=1000
ARG APP_GID=1000

COPY docker/runtimes/requirements-runtime-torch-gpu.txt /tmp/requirements-torch-gpu.txt

RUN pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements-torch-gpu.txt && \
    rm -f /tmp/requirements-torch-gpu.txt && \
    groupadd --gid "${APP_GID}" appuser && \
    useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/bash appuser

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
