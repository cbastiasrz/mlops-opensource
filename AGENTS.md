# AGENTS.md — Guía de Arquitectura y Convenciones del Repositorio

Este repositorio implementa una plataforma MLOps **100% open source (licencias OSI)** sobre Docker y Kubernetes siguiendo un enfoque modular, multi-modelo, reproducible e incremental.

## Principios de Arquitectura

1. **Modularidad y 100% Licencias OSI**:
   - Cada servicio cumple una responsabilidad única y se comunica mediante APIs HTTP estándar a través de la red Docker dedicada (`mlops-net`, `name: mlops-net`).
   - Prohibido introducir dependencias *source-available* (cero Redis).
2. **Reproducibilidad**:
   - Versiones exactas fijadas en todas las imágenes base de Docker y manifiestos Kubernetes (prohibido usar `:latest`).
   - Dependencias de Python fijadas con versiones exactas (`==`) en `docker/requirements-*.txt`, `docker/runtimes/requirements-*.txt` y restricciones oficiales de Airflow `2.10.5`.
3. **Separación de entornos y Golden Runtimes**:
   - Experimentación (`jupyter`, perfil opcional `experimentation`) separada de tracking (`mlflow`), almacenamiento (`minio`, `postgres`), orquestación agnóstica (`airflow-webserver`, `airflow-scheduler`), enrutamiento HTTP (`gateway`, cero deps ML/DL), inferencia multi-modelo aislada (`runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `runtime-torch-gpu`), auditoría Parquet (`audit-collector`), drift aislado (`monitoring-evidently`) y observabilidad (`prometheus`, `pushgateway`, `grafana`, `cadvisor`, `node-exporter`).
   - Cada Golden Runtime separa explícitamente su target liviano `worker` (serving HTTP) del target `trainer` (entrenamiento, DVC y exportación).
4. **Seguridad y manejo de secretos**:
   - Prohibido commitear archivos `.env`, `infra/.env`, `.dvc/config.local` o credenciales reales en Git.
   - Documentar todas las variables requeridas en `infra/.env.example`.
   - Enlazar todos los puertos publicados al host estrictamente a `127.0.0.1` (`runtime-*`, `audit-collector`, `pushgateway` y `docker-proxy` permanecen internos en `mlops-net`).
   - Ejecutar todos los contenedores propios como usuarios non-root (`appuser` UID 1000 o `airflow` UID 50000).
5. **Proxy de artefactos en MLflow (`--serve-artifacts`) y aislamiento S3**:
   - MLflow actúa como proxy centralizado de artefactos hacia MinIO usando credenciales S3 de mínimos privilegios (`MLFLOW_S3_ACCESS_KEY` / `MLFLOW_S3_SECRET_KEY`), nunca credenciales root.
   - `gateway`, `runtime-*` y `jupyter` **nunca** reciben `AWS_*`, `MINIO_*`, `MLFLOW_S3_*`, `DVC_S3_*`, `AUDIT_S3_*` ni `POSTGRES_*`.
   - `audit-collector` recibe únicamente `AUDIT_S3_*` regidas por `infra/scripts/audit-s3-policy.json` (solo bucket `inference-logs`).
6. **Versionado de datos con DVC**:
   - Solo se versionan en Git los punteros `.dvc` (`data/**/*.dvc`), `dvc.yaml`, `dvc.lock` y `.dvc/config` (sin credenciales).
   - El acceso de DVC usa el bucket `dvc-storage` y credenciales `DVC_S3_*` regidas por `infra/scripts/dvc-s3-policy.json`, aisladas al subproceso `dvc pull`.
7. **Orquestación agnóstica con Apache Airflow 2.10.5**:
   - Airflow (`airflow-webserver`, `airflow-scheduler`) se conecta únicamente a `airflow_db`, **nunca** instala librerías de ML/DL ni recibe `MINIO_ROOT_*` o `MLFLOW_S3_*`.
   - Los DAGs en `airflow/dags/` son 100% portables entre Docker Compose (`DockerOperator`, `mount_tmp_dir=False`, credenciales vía Jinja templates `{{ conn.dvc_s3.* }}` / `{{ conn.audit_s3.* }}`, nunca `BaseHook.get_connection()` en tiempo de parseo) y Kubernetes (`KubernetesPodOperator`, `random_name_suffix=True`, `Secret`).
   - `docker-socket-proxy` (`tecnativa/docker-socket-proxy:0.3.0`) es exclusivo para desarrollo local; en producción/K8s se utiliza `KubernetesPodOperator` con RBAC mínimo.
8. **Serving Multi-Modelo HTTP Directo, Caché LRU + *Singleflight* y CI/CD**:
   - `gateway` valida payloads dinámicamente contra `models/catalog.yaml` y enruta por HTTP asíncrono (`httpx.AsyncClient`) hacia los Golden Runtimes, incluyendo `POST /v1/predict/multi` con fan-out paralelo y soporte de fallo parcial (`200` / `207 Multi-Status`).
   - Cada runtime implementa caché LRU de 2 niveles (L1 RAM/VRAM + L2 disco atómico) con patrón *singleflight* (lock por modelo) y descarga uniforme por `mlflow.artifacts.download_artifacts(...)` + carga nativa (`onnxruntime.InferenceSession` sin requerir el paquete `onnx` en `worker`).
   - `.github/workflows/ci-cd.yml` ejecuta `ruff` + pruebas unitarias e integración antes de construir, verificar (non-root + smoke imports + tests de DAGs en `mlops-airflow`) y publicar las **10 imágenes CPU** en GHCR con tags inmutables (sin `:latest`).
9. **Auditoría Parquet, Drift vía Pushgateway, Respaldos y Escalamiento**:
   - Los runtimes envían eventos de auditoría de forma asíncrona no bloqueante hacia `audit-collector`, que persiste Parquet particionado (`model_name=<nombre>/dt=YYYY-MM-DD/*.parquet`, esquema estable `features_json`) en `s3://inference-logs`.
   - `monitoring-evidently` aísla `evidently==0.6.7`, separa `DVC_S3_*` de `AUDIT_S3_*`, registra reportes HTML/JSON en MLflow y empuja métricas por `grouping_key={"model_name", "runtime_group"}` a `prom/pushgateway:v1.11.0` (`honor_labels: true` en Prometheus).
   - `infra/scripts/backup.sh` y `infra/scripts/restore.sh --verify-drill` validan paridad real sobre `mlflow_db`, tablas estables de `airflow_db` (`dag`, `slot_pool`, `alembic_version`) y los 3 buckets MinIO (`mlflow-artifacts`, `dvc-storage`, `inference-logs`).
   - Los manifiestos Kubernetes multi-modelo viven en `infra/k8s/multimodel/` y el soporte GPU en `infra/docker-compose.gpu.yml`.
10. **Gestión de recursos y persistencia**:
    - Definir `deploy.resources.limits` en `infra/docker-compose.yml` calibrados para hosts de 15–16 GiB RAM, volúmenes persistentes nombrados (`pg_data`, `minio_data`, `prometheus_data`, `grafana_data`) y healthchecks reales en todos los servicios.

## Flujo de Trabajo

- Operar el stack mediante `Makefile` (`make env-init`, `make build`, `make up`, `make down`, `make ps`, `make logs`, `make smoke-test`, `make lint`, `make test-unit`, `make test-integration`, `make dvc-push`, `make dvc-pull`, `make airflow-train`, `make airflow-drift`, `make serving-health`, `make backup`, `make restore-drill`, `make verify-phase1` .. `make verify-phase5`).
- Realizar commits pequeños, atómicos y verificables por cada punto completado.
