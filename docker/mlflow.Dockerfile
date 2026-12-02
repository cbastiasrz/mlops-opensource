FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 mlflow && \
    useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash mlflow

COPY docker/requirements-mlflow.txt /tmp/requirements-mlflow.txt
RUN pip install --no-cache-dir -r /tmp/requirements-mlflow.txt && \
    rm -f /tmp/requirements-mlflow.txt

RUN mkdir -p /mlflow && chown -R mlflow:mlflow /mlflow
WORKDIR /mlflow

USER mlflow

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
