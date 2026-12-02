# Plataforma MLOps Open Source sobre Docker

Infraestructura MLOps modular, reproducible e incremental basada en contenedores Docker.

## Fase 1: Infraestructura Base y Tracking (MVP)

La Fase 1 levanta el núcleo mínimo operativo para experimentar, registrar métricas/parámetros y persistir artefactos de modelos de forma segura y reproducible.

### Arquitectura de Componentes

- **PostgreSQL**: Almacena metadatos de MLflow (`mlflow_db`) y deja preparada la base para Prefect (`prefect_db`) en el volumen persistente `pg_data`.
- **MinIO**: Almacenamiento de objetos compatible con S3 en el volumen persistente `minio_data`. El servicio `minio-init` crea el bucket `mlflow-artifacts` y un usuario de servicio con política de mínimos privilegios (`infra/scripts/mlflow-s3-policy.json`).
- **MLflow Tracking Server (`--serve-artifacts`)**: Centraliza el registro de experimentos contra PostgreSQL y actúa como proxy de artefactos hacia MinIO.
- **JupyterLab**: Entorno interactivo de experimentación conectado únicamente a `mlops-net` con `MLFLOW_TRACKING_URI=http://mlflow:5000`, sin acceso ni credenciales directas de MinIO/AWS.

### Puertos Locales (`127.0.0.1`)

Todos los servicios publicados al host se enlazan exclusivamente a `127.0.0.1`:

| Servicio | Puerto por defecto | URL Local |
| --- | --- | --- |
| MLflow UI / API | `5000` | `http://127.0.0.1:5000` |
| JupyterLab | `8888` | `http://127.0.0.1:8888` |
| MinIO S3 API | `9000` | `http://127.0.0.1:9000` |
| MinIO Console | `9001` | `http://127.0.0.1:9001` |
| PostgreSQL | `5432` | `127.0.0.1:5432` |

### Comandos del `Makefile`

```bash
make env-init      # Crea infra/.env desde infra/.env.example si no existe
make build         # Construye las imágenes Docker de MLflow y JupyterLab
make up            # Levanta el stack en segundo plano
make down          # Detiene los contenedores conservando los volúmenes
make restart       # Reinicia el stack (down + up)
make ps            # Muestra el estado de los servicios
make logs          # Sigue los logs de los servicios
make smoke-test    # Ejecuta src/models/train_baseline.py dentro de jupyter
make test-unit     # Ejecuta pruebas unitarias locales
make verify-phase1 # Ejecuta la verificación end-to-end de la Fase 1
```

### Verificación End-to-End de Fase 1

El script `infra/scripts/verify-phase1.sh` (ejecutado vía `make verify-phase1`) valida automáticamente:

1. Existencia de `infra/.env` y despliegue con `docker compose --env-file infra/.env -f infra/docker-compose.yml up -d --build`.
2. Estado `healthy` de `postgres`, `minio`, `mlflow` y `jupyter`, y finalización exitosa (`exit 0`) de `minio-init`.
3. Creación de las bases de datos `mlflow_db` y `prefect_db` en PostgreSQL.
4. Aislamiento de `jupyter`: presencia de `MLFLOW_TRACKING_URI=http://mlflow:5000` y ausencia total de variables `AWS_*` o `MINIO_*`.
5. Ejecución de `/workspace/src/models/train_baseline.py` dentro de `jupyter` y captura de `RUN_ID`.
6. Verificación vía HTTP (`http://127.0.0.1:${MLFLOW_PORT}`) de la UI (`200`), parámetros, métricas y `run_id`.
7. Verificación de los artefactos físicos del modelo en el bucket `mlflow-artifacts` de MinIO mediante un contenedor efímero con la imagen fijada del cliente `mc` (`minio-init`) en `mlops-net`.
8. Persistencia tras reinicio (`docker compose down` sin `-v` y `docker compose up -d`), revalidando la existencia de la corrida en MLflow y de los artefactos físicos en MinIO.
