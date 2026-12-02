# AGENTS.md — Guía de Arquitectura y Convenciones del Repositorio

Este repositorio implementa una plataforma MLOps 100% open source sobre Docker siguiendo un enfoque modular, reproducible e incremental.

## Principios de Arquitectura

1. **Modularidad**: Cada servicio cumple una responsabilidad única y se comunica mediante APIs estándar a través de la red Docker dedicada (`mlops-net`).
2. **Reproducibilidad**:
   - Versiones exactas fijadas en todas las imágenes base de Docker (prohibido usar `:latest`).
   - Dependencias de Python fijadas con versiones exactas en `docker/requirements-*.txt` y `pyproject.toml` / `uv.lock`.
3. **Separación de entornos**:
   - Experimentación (`jupyter`) separada de tracking (`mlflow`), almacenamiento (`minio`, `postgres`), entrenamiento/orquestación (`prefect-server`, `prefect-worker`), inferencia (`serving`) y observabilidad (`prometheus`, `grafana`, `cadvisor`, `node-exporter`).
4. **Seguridad y manejo de secretos**:
   - Prohibido commitear archivos `.env`, `infra/.env`, `.dvc/config.local` o credenciales reales en Git.
   - Documentar todas las variables requeridas en `infra/.env.example`.
   - Enlazar todos los puertos publicados al host estrictamente a `127.0.0.1`.
   - Ejecutar contenedores propios con usuarios sin privilegios de `root` (incluyendo `docker/training.Dockerfile` y `docker/serving.Dockerfile`).
5. **Proxy de artefactos en MLflow (`--serve-artifacts`)**:
   - MLflow actúa como proxy centralizado de artefactos hacia MinIO usando credenciales S3 dedicadas de mínimos privilegios (`MLFLOW_S3_ACCESS_KEY` / `MLFLOW_S3_SECRET_KEY`), nunca credenciales root.
   - El entorno de experimentación (`jupyter`), el worker de entrenamiento (`prefect-worker`) y el servicio de inferencia (`serving`) usan `MLFLOW_TRACKING_URI=http://mlflow:5000` para operar vía proxy `--serve-artifacts` y **no** deben recibir `MLFLOW_S3_*` ni `MINIO_ROOT_*` (y `serving` tampoco recibe `DVC_S3_*`, `AWS_*` ni `POSTGRES_*`).
6. **Versionado de datos con DVC y aislamiento S3**:
   - Solo se versionan en Git los punteros `.dvc` (`data/**/*.dvc`), `dvc.yaml`, `dvc.lock` y `.dvc/config` (sin credenciales). Los datasets crudos/procesados (`data/raw/`, `data/processed/`) y `.dvc/config.local` deben permanecer ignorados.
   - El acceso de DVC a MinIO usa el bucket dedicado `dvc-storage` y credenciales S3 de mínimos privilegios (`DVC_S3_ACCESS_KEY` / `DVC_S3_SECRET_KEY`) regidas por `infra/scripts/dvc-s3-policy.json`, aisladas únicamente a las operaciones de DVC.
7. **Orquestación con Prefect y promoción de modelos**:
   - `prefect-server` se conecta únicamente a `prefect_db` en PostgreSQL y no recibe credenciales de MinIO/AWS.
   - `prefect-worker` ejecuta flujos como usuario non-root con `deploy.resources.limits` y healthchecks reales.
   - La promoción automática en MLflow Model Registry asigna `staging` al superar umbrales mínimos de calidad y solo actualiza el alias `champion` cuando el candidato supera estrictamente al `champion` vigente (o inicializa el primero), registrando la referencia exacta del dataset DVC.
8. **Serving (Inferencia) con FastAPI y CI/CD**:
   - El servicio `serving` se construye mediante multi-stage build (`docker/serving.Dockerfile`) usando dependencias ligeras fijadas en `docker/requirements-serving.txt` (`mlflow-skinny`, `fastapi`, `pydantic` v2, `prometheus-client`) y usuario non-root (`appuser`).
   - Carga el modelo por alias desde MLflow Model Registry (`models:/<model>@champion`), valida payloads estrictamente con Pydantic v2 (HTTP `422` ante entradas inválidas), expone `/health`, `/health/live`, `/predict`, `/predict/batch`, `/model/reload` y `/metrics`, y responde `503` en modo degradado ante indisponibilidad temporal de MLflow sin caer en crash-loop.
   - El pipeline `.github/workflows/ci-cd.yml` ejecuta linters (`ruff`) y pruebas unitarias/integración antes de construir y publicar la imagen en GHCR con etiquetas inmutables (SHA y semver, sin `:latest`).
9. **Observabilidad, Detección de Drift, Respaldos y Escalamiento**:
   - Prometheus (`prom/prometheus`) recolecta métricas de `serving`, `cadvisor` y `node-exporter` y evalúa reglas de alerta (`infra/prometheus/alert-rules.yml`); Grafana (`grafana/grafana`) provisiona automáticamente el datasource Prometheus y el dashboard `monitoring/dashboards/mlops-observability.json`, ambos expuestos únicamente en `127.0.0.1`.
   - El servicio `serving` registra entradas y predicciones de forma estrictamente asíncrona y no bloqueante (`src/api/inference_logger.py`, cola acotada en memoria + volumen compartido `inference_logs`) sin recibir credenciales de PostgreSQL ni MinIO/AWS.
   - Un flujo programado en Prefect (`pipelines/flows/drift_monitoring_flow.py`) ejecuta Evidently AI (`evidently==0.6.7`) sobre `KEY_DRIFT_FEATURES` con umbrales explícitos, genera reportes HTML/JSON, emite alertas estructuradas/webhook y expone las métricas de drift a Prometheus (`mlops_data_drift_detected`, `mlops_data_drift_share`).
   - Los respaldos y simulacros de restauración (`infra/scripts/backup.sh` y `infra/scripts/restore.sh --verify-drill`) validan volcados reales `pg_dump` y objetos MinIO con manifiesto SHA-256; el escalamiento GPU/K3s se prepara en `infra/docker-compose.gpu.yml` e `infra/k8s/`.
10. **Gestión de recursos y persistencia**:
   - Definir `deploy.resources.limits` en `infra/docker-compose.yml` para cada servicio.
   - Usar volúmenes persistentes nombrados (`pg_data`, `minio_data`, `prometheus_data`, `grafana_data`, `inference_logs`, `monitoring_reports`) y healthchecks reales en todos los servicios.

## Flujo de Trabajo

- Usar el `Makefile` en la raíz para operar el stack (`make env-init`, `make build`, `make up`, `make down`, `make ps`, `make logs`, `make smoke-test`, `make lint`, `make test-unit`, `make test-integration`, `make verify-phase1`, `make dvc-push`, `make dvc-pull`, `make prefect-run`, `make verify-phase2`, `make serving-health`, `make verify-phase3`, `make drift-run`, `make backup`, `make restore-drill`, `make verify-phase4`).
- Realizar commits pequeños, atómicos y verificables por cada punto completado.
