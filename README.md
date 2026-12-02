# Plataforma MLOps Open Source sobre Docker

Infraestructura MLOps modular, reproducible e incremental basada en contenedores Docker.

## Fase 1: Infraestructura Base y Tracking (MVP)

La Fase 1 levanta el núcleo mínimo operativo para experimentar, registrar métricas/parámetros y persistir artefactos de modelos de forma segura y reproducible.

### Arquitectura de Componentes

- **PostgreSQL**: Almacena metadatos de MLflow (`mlflow_db`) y la base para Prefect (`prefect_db`) en el volumen persistente `pg_data`.
- **MinIO**: Almacenamiento de objetos compatible con S3 en el volumen persistente `minio_data`. El servicio `minio-init` crea el bucket `mlflow-artifacts` y un usuario de servicio con política de mínimos privilegios (`infra/scripts/mlflow-s3-policy.json`).
- **MLflow Tracking Server (`--serve-artifacts`)**: Centraliza el registro de experimentos contra PostgreSQL y actúa como proxy de artefactos hacia MinIO.
- **JupyterLab**: Entorno interactivo de experimentación conectado únicamente a `mlops-net` con `MLFLOW_TRACKING_URI=http://mlflow:5000`, sin acceso ni credenciales directas de MinIO/AWS.

### Puertos Locales (`127.0.0.1`)

Todos los servicios publicados al host se enlazan exclusivamente a `127.0.0.1`:

| Servicio | Puerto por defecto | URL Local |
| --- | --- | --- |
| Prefect UI / API | `4200` | `http://127.0.0.1:4200` |
| MLflow UI / API | `5000` | `http://127.0.0.1:5000` |
| FastAPI Serving | `8000` | `http://127.0.0.1:8000` |
| JupyterLab | `8888` | `http://127.0.0.1:8888` |
| MinIO S3 API | `9000` | `http://127.0.0.1:9000` |
| MinIO Console | `9001` | `http://127.0.0.1:9001` |
| PostgreSQL | `5432` | `127.0.0.1:5432` |

### Comandos del `Makefile`

```bash
make env-init      # Crea infra/.env desde infra/.env.example si no existe
make build            # Construye las imágenes Docker (MLflow, JupyterLab, Training y Serving)
make up               # Levanta el stack en segundo plano
make down             # Detiene los contenedores conservando los volúmenes
make restart          # Reinicia el stack (down + up)
make ps               # Muestra el estado de los servicios
make logs             # Sigue los logs de los servicios
make smoke-test       # Ejecuta src/models/train_baseline.py dentro de jupyter
make lint             # Ejecuta Ruff sobre src/, pipelines/ y tests/
make test-unit        # Ejecuta pruebas unitarias locales
make test-integration # Ejecuta pruebas de integración de la API con pytest
make verify-phase1    # Ejecuta la verificación end-to-end de la Fase 1
make dvc-push         # Sincroniza datasets versionados con DVC hacia MinIO (dvc-storage)
make dvc-pull         # Descarga datasets versionados con DVC desde MinIO (dvc-storage)
make prefect-run      # Dispara una ejecución del deployment de entrenamiento en Prefect
make verify-phase2    # Ejecuta la verificación end-to-end de la Fase 2
make serving-health   # Consulta el estado /health del servicio FastAPI de inferencia
make verify-phase3    # Ejecuta la verificación end-to-end de la Fase 3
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

---

## Fase 2: Versionado de Datos y Orquestación

La Fase 2 reemplaza la ejecución manual en notebooks por módulos Python reutilizables en `src/`, versiona los datasets con **DVC** sobre MinIO y automatiza el flujo completo de entrenamiento, evaluación y promoción de modelos mediante **Prefect** y **MLflow Model Registry**.

### Arquitectura de Componentes Añadidos

- **DVC + MinIO (`dvc-storage`)**:
  - `minio-init` aprovisiona el bucket dedicado `dvc-storage` y un usuario de mínimos privilegios (`DVC_S3_ACCESS_KEY` / `DVC_S3_SECRET_KEY`) regido por `infra/scripts/dvc-s3-policy.json`, sin acceso a `mlflow-artifacts`.
  - El repositorio configura el remoto DVC `minio` apuntando a `s3://dvc-storage` (`http://minio:9000`) sin credenciales hardcodeadas en `.dvc/config`.
  - Git versiona únicamente los punteros `.dvc` (`data/raw/*.dvc`, `data/processed/*.dvc`) y `dvc.yaml`, manteniendo los archivos CSV/binarios y `.dvc/config.local` fuera del control de versiones.
- **Prefect Server (`prefect-server`)**:
  - Conectado a la base `prefect_db` en PostgreSQL vía `postgresql+asyncpg` dentro de `mlops-net`.
  - Expone la UI y API exclusivamente en `127.0.0.1:${PREFECT_PORT:-4200}:4200`, sin credenciales de MinIO/AWS.
- **Prefect Worker (`prefect-worker`)**:
  - Construido con `docker/training.Dockerfile` (usuario non-root, versiones fijadas en `docker/requirements-training.txt`).
  - Se conecta a `prefect-server` y `mlflow` (`MLFLOW_TRACKING_URI=http://mlflow:5000`), recibiendo únicamente credenciales `DVC_S3_*` de mínimos privilegios para DVC (nunca `MINIO_ROOT_*` ni `MLFLOW_S3_*`).
  - Al iniciar (`infra/scripts/start-prefect-worker.sh`), asegura el work pool de tipo `process`, registra el deployment del flujo de entrenamiento y levanta el worker.
- **Módulos y Flujo de Entrenamiento**:
  - `src/data/prepare.py`: Exportación determinista del dataset crudo, validación estricta (esquema, nulos, balance de clases, mínimo de filas), limpieza, split estratificado y trazabilidad (SHA-256 y hash MD5 `.dvc`).
  - `src/models/train.py`: Entrenamiento, registro de hiperparámetros, métricas (`accuracy`, `f1_macro`, `roc_auc`), etiquetas de trazabilidad exacta del dataset (`data_dvc_md5`, `data_sha256`, `dataset_path`, `git_commit`), firma del modelo y registro de versión en MLflow Model Registry vía `--serve-artifacts`.
  - `src/models/evaluate.py`: Evaluación frente a umbrales mínimos de calidad y promoción automatizada en MLflow Model Registry.
  - `pipelines/flows/training_flow.py`: Flujo Prefect de 4 tareas (`pull_versioned_data_task`, `clean_and_validate_data_task`, `train_and_log_model_task`, `evaluate_and_promote_model_task`).

### Ejecución desde la Interfaz de Prefect

1. Abrir la UI de Prefect en `http://127.0.0.1:4200`.
2. Ir a **Deployments**, seleccionar el deployment del flujo de entrenamiento y pulsar **Run** (con parámetros por defecto o personalizados).
3. Alternativamente, disparar la ejecución vía CLI/Makefile con `make prefect-run`.
4. `prefect-worker` ejecutará automáticamente las 4 tareas sin intervención manual.

### Reglas de Promoción en MLflow Model Registry (`staging` / `champion`)

`src/models/evaluate.py` aplica las siguientes reglas de ciclo de vida sobre las versiones registradas:

1. **Validación de umbral mínimo**: Si el modelo candidato no supera los umbrales mínimos configurados, no se promociona y se registra la etiqueta `promotion_decision` con el rechazo.
2. **Asignación de `staging`**: Todo candidato que cumple los umbrales mínimos recibe el alias `staging`.
3. **Promoción a `champion`**:
   - Si no existe un modelo vigente con alias `champion`, el candidato se promociona automáticamente a `champion` (inicialización).
   - Si ya existe un `champion` vigente, la métrica primaria del candidato debe superar estrictamente la del `champion` actual para reemplazar el alias `champion`; en caso contrario, el `champion` vigente permanece protegido contra regresiones.

### Verificación End-to-End de Fase 2

El script `infra/scripts/verify-phase2.sh` (ejecutado vía `make verify-phase2`) valida automáticamente:

1. Despliegue del stack completo (`--build`) y estado `healthy` de todos los servicios (`postgres`, `minio`, `mlflow`, `jupyter`, `prefect-server`, `prefect-worker`) y `exit 0` de `minio-init`.
2. Existencia del bucket `dvc-storage` en MinIO y aislamiento de permisos de DVC.
3. Ciclo completo `dvc push` → borrado local → `dvc pull`, comprobando integridad respecto a los punteros `.dvc`.
4. Disponibilidad HTTP (`200`) de Prefect UI / `/api/health` y registro activo del deployment en el work pool.
5. Disparo automatizado del deployment en Prefect hasta alcanzar estado `COMPLETED` sin intervención manual.
6. Verificación en MLflow Model Registry de la versión registrada con alias `champion`, referencias exactas del dataset DVC y artefactos físicos en el bucket `mlflow-artifacts` de MinIO.
7. Ejecución de un segundo flujo challenger degradado para confirmar que el alias `champion` permanece protegido ante regresiones.
8. Persistencia tras reinicio (`docker compose down` sin `-v` y `docker compose up -d`) del historial de corridas en Prefect, objetos DVC en MinIO y alias en MLflow Model Registry.

---

## Fase 3: Serving (Inferencia) y CI/CD

La Fase 3 expone el modelo `champion` registrado en MLflow como un servicio productivo ligero de baja latencia basado en **FastAPI**, empaquetado con un Dockerfile **multi-stage** sin privilegios de `root` y automatizado mediante **GitHub Actions + GHCR**.

### Arquitectura de Componentes Añadidos

- **Servicio FastAPI (`serving`)**:
  - Implementado en `src/api/` (`config.py`, `preprocessing.py`, `schemas.py`, `metrics.py`, `model_loader.py`, `main.py`).
  - Carga al iniciar el modelo `models:/breast-cancer-classifier@champion` desde MLflow Model Registry usando `MLFLOW_TRACKING_URI=http://mlflow:5000` vía `--serve-artifacts`, sin recibir credenciales `AWS_*`, `MINIO_*`, `MLFLOW_S3_*`, `DVC_S3_*` ni `POSTGRES_*`.
  - Valida estrictamente los payloads con **Pydantic v2** (acepta nombres canónicos con espacios o `snake_case`, rechaza campos faltantes/desconocidos, tipos incorrectos, booleanos, `null`, `NaN`/`Inf` con HTTP `422`).
  - Resiliencia ante indisponibilidad de MLflow: si el modelo ya está en memoria continúa sirviendo `200`; si MLflow está inaccesible al arrancar, aplica reintentos con backoff exponencial, expone modo degradado (`503`) en `/health` y `/predict` sin caer en crash-loop, y recupera automáticamente el modelo mediante un bucle en segundo plano o vía `POST /model/reload`.
- **Imagen Multi-Stage Ligera (`docker/serving.Dockerfile`)**:
  - Construida sobre `python:3.11.11-slim-bookworm` en dos etapas (`builder` → `runtime`), copiando únicamente `/opt/venv` (dependencias de inferencia fijadas en `docker/requirements-serving.txt`, usando `mlflow-skinny==2.19.0`) y `src/api/`.
  - Ejecutada con usuario non-root (`appuser`), publicada únicamente en `127.0.0.1:${SERVING_PORT:-8000}:8000`, con `restart: unless-stopped`, límites de CPU/RAM (`deploy.resources.limits`) y healthcheck HTTP real.
- **Pipeline CI/CD (`.github/workflows/ci-cd.yml`)**:
  - Ante cada `push` (`main`, `feat/**`, tags `v*.*.*`) o `pull_request` hacia `main`:
    1. `lint-and-test`: ejecuta `ruff check src pipelines tests`, pruebas unitarias (`tests/unit/`) y pruebas de integración de la API (`tests/integration/`).
    2. `build-and-publish`: construye `docker/serving.Dockerfile`, verifica ejecución non-root, peso de imagen y `/health/live`, y publica la imagen en **GHCR** (`ghcr.io/<owner>/mlops-serving`) etiquetada por hash del commit (`sha-...`), versión semántica (`vX.Y.Z`) y rama (sin `:latest`), usando únicamente `secrets.GITHUB_TOKEN` con permisos de mínimos privilegios.

### Endpoints de la API (`http://127.0.0.1:8000`)

| Endpoint | Método | Descripción |
| --- | --- | --- |
| `/health` | `GET` | Estado de disponibilidad del modelo `champion` (`200` si cargado, `503` si degradado). |
| `/health/live` | `GET` | Sonda de liveness del proceso HTTP (`200`). |
| `/predict` | `POST` | Predicción individual con validación estricta Pydantic v2 (`200`, `422` o `503`). |
| `/predict/batch` | `POST` | Predicción por lotes (`instances`, hasta 1000 registros). |
| `/model/reload` | `POST` | Recarga controlada del alias `champion` desde MLflow conservando el modelo en memoria si falla. |
| `/metrics` | `GET` | Métricas en formato Prometheus (`http_requests_total`, latencia, predicciones, errores y estado `model_loaded`). |

### Verificación End-to-End de Fase 3

El script `infra/scripts/verify-phase3.sh` (ejecutado vía `make verify-phase3`) valida automáticamente:

1. Construcción y despliegue del stack completo (`--build`), asegurando un modelo `champion` vigente en MLflow y estado `healthy` del servicio `serving`.
2. Auditoría del contenedor `serving`: usuario non-root, ausencia total de credenciales `AWS_*`/`MINIO_*`/`MLFLOW_S3_*`/`DVC_S3_*`/`POSTGRES_*` y peso ligero de la imagen multi-stage.
3. Concordancia de `GET /health` (`200`) con la versión y `run_id` del alias `champion` en MLflow Model Registry.
4. Inferencia real sobre `POST /predict` (nombres canónicos y `snake_case`) y `POST /predict/batch` con baja latencia y probabilidades válidas.
5. Rechazo controlado con HTTP `422` (nunca `500`) ante múltiples payloads malformados o con tipos inválidos.
6. Exposición de métricas Prometheus válidas en `GET /metrics`.
7. Resiliencia ante caída temporal de MLflow (servicio en memoria, modo degradado `503` tras reinicio en frío sin crash-loop y recuperación automática al volver MLflow).
8. Persistencia completa tras `docker compose down` (sin `-v`) y `docker compose up -d`.
