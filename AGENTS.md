# AGENTS.md — Guía de Arquitectura y Convenciones del Repositorio

Este repositorio implementa una plataforma MLOps 100% open source sobre Docker siguiendo un enfoque modular, reproducible e incremental.

## Principios de Arquitectura

1. **Modularidad**: Cada servicio cumple una responsabilidad única y se comunica mediante APIs estándar a través de la red Docker dedicada (`mlops-net`).
2. **Reproducibilidad**:
   - Versiones exactas fijadas en todas las imágenes base de Docker (prohibido usar `:latest`).
   - Dependencias de Python fijadas con versiones exactas en `docker/requirements-*.txt` y `pyproject.toml` / `uv.lock`.
3. **Separación de entornos**:
   - Experimentación (`jupyter`) separada de tracking (`mlflow`), almacenamiento (`minio`, `postgres`), entrenamiento/orquestación (`prefect-server`, `prefect-worker`) e inferencia (`serving`).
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
9. **Gestión de recursos y persistencia**:
   - Definir `deploy.resources.limits` en `infra/docker-compose.yml` para cada servicio.
   - Usar volúmenes persistentes nombrados (`pg_data`, `minio_data`) y healthchecks reales en todos los servicios.

## Flujo de Trabajo

- Usar el `Makefile` en la raíz para operar el stack (`make env-init`, `make build`, `make up`, `make down`, `make ps`, `make logs`, `make smoke-test`, `make lint`, `make test-unit`, `make test-integration`, `make verify-phase1`, `make dvc-push`, `make dvc-pull`, `make prefect-run`, `make verify-phase2`, `make serving-health`, `make verify-phase3`).
- Realizar commits pequeños, atómicos y verificables por cada punto completado.
