# ==============================================================================
# Apache Airflow 2.10.5 Orchestrator (non-root, zero ML/DL libraries)
# ==============================================================================
FROM apache/airflow:2.10.5-python3.11

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AIRFLOW_CONSTRAINTS_URL="https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt" \
    PYTHONPATH="/opt/airflow" \
    MODEL_CATALOG_PATH="/opt/airflow/models/catalog.yaml"

USER airflow

RUN pip install --no-cache-dir --disable-pip-version-check \
    --constraint "${AIRFLOW_CONSTRAINTS_URL}" \
    apache-airflow-providers-docker \
    apache-airflow-providers-cncf-kubernetes

COPY --chown=airflow:root models/catalog.yaml /opt/airflow/models/catalog.yaml
COPY --chown=airflow:root src/__init__.py /opt/airflow/src/__init__.py
COPY --chown=airflow:root src/common /opt/airflow/src/common
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
COPY --chown=airflow:root infra/scripts/init-airflow.sh /opt/airflow/scripts/init-airflow.sh
