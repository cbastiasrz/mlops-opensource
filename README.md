# Plataforma MLOps Open Source sobre Docker

Infraestructura MLOps modular, reproducible e incremental basada en contenedores Docker.

## Documentación y Guías Operativas

| Guía | Descripción |
| --- | --- |
| [Guía de Setup del Repositorio](docs/setup-guide.md) | Requisitos, configuración de `infra/.env`, primer despliegue, verificación E2E y troubleshooting. |
| [Guía de Integración de Modelos y Repos Externos](docs/model-integration-guide.md) | Flujos para integrar, servir y monitorear modelos desde otros repositorios o incorporar nuevos modelos a la plataforma. |
| [Respaldo y Restauración](docs/backup-restore.md) | Procedimientos de backup (`pg_dump` + MinIO), simulacros de restauración (`--verify-drill`) y recuperación ante desastres. |
| [Guía de Escalamiento (GPU / K3s)](docs/scaling-guide.md) | Habilitación de NVIDIA Container Toolkit y despliegue horizontal en K3s/Kubernetes con HPA. |
| [Plan de Fase 5 (Multi-Modelo y Airflow)](docs/phase5-multimodel-airflow-plan.md) | Arquitectura multi-modelo HTTP directo (Gateway + Golden Runtimes LRU/Singleflight + Audit Collector Parquet + Pushgateway) y orquestación con Apache Airflow 2.10.5. |
| [Convenciones y Arquitectura](AGENTS.md) | Principios de seguridad, reproducibilidad, aislamiento de red y flujo de trabajo del repositorio. |

## Fase 1: Infraestructura Base y Tracking (MVP)

La Fase 1 levanta el núcleo mínimo operativo para experimentar, registrar métricas/parámetros y persistir artefactos de modelos de forma segura y reproducible.

### Arquitectura de Componentes

- **PostgreSQL**: Almacena metadatos de MLflow (`mlflow_db`) y Apache Airflow (`airflow_db`) en el volumen persistente `pg_data`.
- **MinIO**: Almacenamiento de objetos compatible con S3 en el volumen persistente `minio_data`. El servicio `minio-init` crea el bucket `mlflow-artifacts` y un usuario de servicio con política de mínimos privilegios (`infra/scripts/mlflow-s3-policy.json`).
- **MLflow Tracking Server (`--serve-artifacts`)**: Centraliza el registro de experimentos contra PostgreSQL y actúa como proxy de artefactos hacia MinIO.
- **JupyterLab**: Entorno interactivo de experimentación conectado únicamente a `mlops-net` con `MLFLOW_TRACKING_URI=http://mlflow:5000`, sin acceso ni credenciales directas de MinIO/AWS.

### Puertos Locales (`127.0.0.1`)

Todos los servicios publicados al host se enlazan exclusivamente a `127.0.0.1`:

| Servicio | Puerto por defecto | URL Local |
| --- | --- | --- |
| Grafana | `3000` | `http://127.0.0.1:3000` |
| MLflow UI / API | `5000` | `http://127.0.0.1:5000` |
| Multi-Model FastAPI Gateway | `8000` | `http://127.0.0.1:8000` |
| Apache Airflow UI / API | `8080` | `http://127.0.0.1:8080` |
| JupyterLab *(perfil `experimentation`)* | `8888` | `http://127.0.0.1:8888` |
| MinIO S3 API | `9000` | `http://127.0.0.1:9000` |
| MinIO Console | `9001` | `http://127.0.0.1:9001` |
| Prometheus | `9090` | `http://127.0.0.1:9090` |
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
make lint             # Ejecuta Ruff sobre src/, monitoring/, airflow/ y tests/
make test-unit        # Ejecuta pruebas unitarias locales
make test-integration # Ejecuta pruebas de integración multi-modelo con pytest
make verify-phase1    # Ejecuta la verificación end-to-end de la Fase 1
make dvc-push         # Sincroniza datasets versionados con DVC hacia MinIO (dvc-storage)
make dvc-pull         # Descarga datasets versionados con DVC desde MinIO (dvc-storage)
make airflow-train    # Dispara dag_model_training en Apache Airflow (4 modelos piloto)
make airflow-drift    # Dispara dag_drift_monitoring en Apache Airflow (Evidently + Pushgateway)
make verify-phase2    # Ejecuta la verificación end-to-end de la Fase 2
make serving-health   # Consulta el estado /health del FastAPI Gateway multi-modelo
make verify-phase3    # Ejecuta la verificación end-to-end de la Fase 3
make drift-run        # Alias de make airflow-drift
make backup           # Respalda PostgreSQL (mlflow_db, airflow_db) y los 3 buckets MinIO
make restore-drill    # Ejecuta un simulacro seguro de restauración sobre el último respaldo
make verify-phase4    # Ejecuta la verificación end-to-end de la Fase 4
make verify-phase5    # Ejecuta la verificación end-to-end de la Fase 5 (Multi-Modelo + Airflow)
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

---

## Fase 5: Plataforma Multi-Modelo HTTP Directo y Apache Airflow 2.10.5

La Fase 5 evoluciona la plataforma a una arquitectura **100% open source (licencias OSI, cero Redis)** para servir múltiples modelos con dependencias heterogéneas detrás de un único Gateway HTTP, con orquestación portable en **Apache Airflow 2.10.5**, auditoría Parquet desacoplada y monitoreo multi-modelo vía **Prometheus Pushgateway**.

### Arquitectura de Componentes

- **Catálogo Declarativo (`models/catalog.yaml` + `src/common/`)**: define 4 modelos piloto en 3 Golden Runtimes CPU (`breast-cancer-classifier` y `breast-cancer-logreg` en `runtime-ml-sklearn`, `breast-cancer-xgb` en `runtime-ml-gbdt`, `breast-cancer-mlp-onnx` en `runtime-dl-onnx`), sus esquemas, límites y umbrales de drift.
- **FastAPI Multi-Model Gateway (`src/gateway/`, `:8000`)**: cero dependencias ML/DL y cero credenciales S3/DB. Expone `POST /v1/models/{model_name}/predict`, `/predict/batch`, **`POST /v1/predict/multi`** (fan-out paralelo con soporte de fallo parcial `200`/`207`), `GET /v1/models`, `POST /v1/models/{model_name}/reload`, `/health`, `/health/live` y `/metrics`.
- **Golden Runtimes (`docker/runtimes/` + `src/runtime/`, `:8001` interno)**: separan explícitamente el target liviano `worker` (serving) del target `trainer` (entrenamiento + DVC + exportación ONNX). Implementan caché LRU de 2 niveles (L1 RAM/VRAM + L2 disco atómico) con patrón *singleflight* (lock por modelo) y carga nativa (`onnxruntime.InferenceSession` sin requerir el paquete `onnx` en `worker`).
- **Audit Collector Parquet (`src/audit_collector/`, `:8090` interno)**: recibe eventos asíncronos no bloqueantes y escribe Parquet particionado (`model_name=<nombre>/dt=YYYY-MM-DD/*.parquet`, esquema estable `features_json`) en `s3://inference-logs` con política IAM de mínimos privilegios (`infra/scripts/audit-s3-policy.json`).
- **Apache Airflow 2.10.5 (`docker/airflow.Dockerfile` + `airflow/dags/`)**: reemplaza limpiamente a Prefect. Sin librerías ML/DL instaladas; orquesta contenedores aislados de forma portable entre Docker Compose (`DockerOperator` vía `docker-proxy`, `mount_tmp_dir=False`, credenciales por Jinja templates `{{ conn.* }}`) y Kubernetes (`KubernetesPodOperator`, `random_name_suffix=True`, `Secret`) según `AIRFLOW_EXECUTION_BACKEND`.
- **Drift Multi-Modelo + Pushgateway (`monitoring-evidently` + `prom/pushgateway:v1.11.0`)**: ejecuta Evidently aislado vía Dynamic Task Mapping (`dag_drift_monitoring`), registra reportes en MLflow y empuja métricas por `grouping_key={"model_name", "runtime_group"}` hacia Pushgateway → Prometheus (`honor_labels: true`) → Grafana (`$runtime_group`, `$model_name`).
- **Backup/Restore Dual, Kubernetes Multi-Modelo y CI/CD de 10 Imágenes CPU**:
  - `backup.sh` y `restore.sh --verify-drill` validan paridad real sobre `mlflow_db`, tablas estables de `airflow_db` (`dag`, `slot_pool`, `alembic_version`) y los 3 buckets MinIO (`mlflow-artifacts`, `dvc-storage`, `inference-logs`).
  - Manifiestos Kubernetes endurecidos en `infra/k8s/multimodel/` y soporte GPU en `infra/docker-compose.gpu.yml`.
  - `.github/workflows/ci-cd.yml` ejecuta `ruff`, pruebas unitarias e integración y construye/verifica/publica las **10 imágenes CPU** con tags inmutables (sin `:latest`).

### Verificación End-to-End de Fase 5

```bash
make verify-phase5
```

Valida automáticamente el stack completo, entrenamiento de los 4 modelos piloto vía Airflow, tráfico multi-modelo (`/v1/predict/multi`), evicción LRU en vivo en `runtime-sklearn`, escritura Parquet en `inference-logs`, drift multi-modelo vía Pushgateway/Prometheus/Grafana, `backup.sh` + `restore.sh --verify-drill` y persistencia tras reinicio.

---

## Fase 4: Observabilidad, Detección de Drift y Escalamiento

La Fase 4 cierra el ciclo MLOps añadiendo monitoreo operativo y de infraestructura (**Prometheus + Grafana + cAdvisor + Node Exporter**), registro asíncrono no bloqueante de predicciones, detección programada de data drift con **Evidently AI** y alertas, respaldos verificables con simulacro real de restauración y manifiestos listos para escalar a **GPU / K3s**.

### Arquitectura de Componentes Añadidos

- **Prometheus (`prometheus`) + cAdvisor (`cadvisor`) + Node Exporter (`node-exporter`)**:
  - `infra/prometheus/prometheus.yml` recolecta métricas cada 10s desde `serving:8000/metrics`, `cadvisor:8080` y `node-exporter:9100`, persistiendo series temporales en el volumen `prometheus_data`.
  - `infra/prometheus/alert-rules.yml` evalúa alertas de latencia p95 (`HighInferenceLatencyP95`), tasa de errores 5xx (`HighInferenceErrorRate`), modelo descargado (`ServingModelUnloaded`) y drift significativo (`SignificantDataDriftDetected`).
- **Grafana (`grafana`)**:
  - Provisionado automáticamente vía `infra/grafana/provisioning/` (datasource `Prometheus` y dashboard `monitoring/dashboards/mlops-observability.json`) sobre el volumen `grafana_data`, accesible en `http://127.0.0.1:3000` con credenciales desde `infra/.env`.
  - Visualiza RPS, latencia p50/p95/p99, tasa de errores HTTP, predicciones por clase, estado de drift y consumo de CPU/RAM de contenedores y host.
- **Logging Asíncrono de Inferencia (`src/api/inference_logger.py`)**:
  - Cola acotada en memoria (`asyncio.Queue`) con consumidor en segundo plano que escribe registros JSONL al volumen persistente compartido `inference_logs` sin bloquear `/predict` ni requerir credenciales de PostgreSQL/MinIO en `serving`.
  - Expone contadores `inference_audit_logged_total` / `inference_audit_dropped_total` y métricas de drift (`mlops_data_drift_detected`, `mlops_data_drift_share`, `mlops_key_features_drifted_count`) en `/metrics`.
- **Detección de Drift y Alertas con Evidently AI (`monitoring/evidently/` + `pipelines/flows/drift_monitoring_flow.py`)**:
  - Flujo programado en Prefect (`drift-monitoring-pipeline/breast-cancer-drift-monitoring`, cron por defecto `0 */6 * * *`) que compara los datos de referencia (`data/processed/train.csv`) contra el tráfico reciente en `inference_logs` usando `evidently==0.6.7` (`DataDriftPreset` + `DataQualityPreset`).
  - Monitorea explícitamente las 10 variables clínicas clave (`KEY_DRIFT_FEATURES`) con umbrales configurables y mínimo de muestras (`min_current_rows=20`) para evitar falsas alarmas.
  - Persiste reportes HTML/JSON y `latest_drift_status.json` en `monitoring_reports`, registra métricas/artefactos en MLflow (`phase4-drift-monitoring`), emite alertas en `alerts.jsonl` (y opcionalmente a `ALERT_WEBHOOK_URL`) y permite disparar reentrenamiento controlado (`auto_trigger_retraining`).
- **Respaldo y Restauración Verificable**:
  - `infra/scripts/backup.sh`: realiza volcados `pg_dump` comprimidos (`mlflow_db`, `prefect_db`) y espejo de buckets MinIO (`mlflow-artifacts`, `dvc-storage`) con `manifest.sha256`.
  - `infra/scripts/restore.sh --verify-drill`: verifica checksums, restaura `mlflow_db` en una base de prueba temporal sin afectar producción, compara conteos de tablas y objetos MinIO, y limpia la base temporal. Documentación en `docs/backup-restore.md`.
- **Preparación para Escalamiento (GPU / K3s)**:
  - `infra/docker-compose.gpu.yml`: override para habilitar GPUs NVIDIA vía NVIDIA Container Toolkit.
  - `infra/k8s/`: manifiestos Kubernetes/K3s (`Deployment` non-root con probes y límites, `Service` y `HorizontalPodAutoscaler`) documentados en `docs/scaling-guide.md`.

### Verificación End-to-End de Fase 4

El script `infra/scripts/verify-phase4.sh` (ejecutado vía `make verify-phase4`) valida automáticamente:

1. Despliegue y estado `healthy` de todo el stack (incluyendo `prometheus`, `grafana`, `cadvisor`, `node-exporter` y `serving`).
2. Targets `up` en Prometheus (`serving`, `cadvisor`, `node-exporter`, `prometheus`) y carga de las 4 reglas de alerta.
3. Disponibilidad de Grafana (`200`), datasource `Prometheus` y dashboard `mlops-observability` provisionados.
4. Simulación de tráfico alterado (con drift) y errores `422` deliberados hacia `POST /predict`, validando baja latencia y persistencia asíncrona en `predictions.jsonl`.
5. Visibilidad real de métricas HTTP, de auditoría, de cAdvisor y de Node Exporter en Prometheus.
6. Verificación de la programación y ejecución del flujo Prefect de Evidently AI, confirmando detección de drift, generación de reportes HTML/JSON + alerta, `mlops_data_drift_detected == 1` y activación de la regla `SignificantDataDriftDetected` en Prometheus.
7. Ejecución real de `backup.sh` y simulacro de restauración `restore.sh --verify-drill` contra PostgreSQL y MinIO.
8. Persistencia completa tras `docker compose down` (sin `-v`) y `docker compose up -d`.

---

## Fase 5: Plataforma Multi-Modelo HTTP Directo y Apache Airflow 2.10.5

La Fase 5 evoluciona la plataforma a una arquitectura **100% open source (licencias OSI, cero Redis)** para servir múltiples modelos con dependencias heterogéneas detrás de un único Gateway HTTP, con orquestación portable en **Apache Airflow 2.10.5**, auditoría Parquet desacoplada y monitoreo multi-modelo vía **Prometheus Pushgateway**.

### Arquitectura de Componentes

- **Catálogo Declarativo (`models/catalog.yaml` + `src/common/`)**: define 4 modelos piloto en 3 Golden Runtimes CPU (`breast-cancer-classifier` y `breast-cancer-logreg` en `runtime-ml-sklearn`, `breast-cancer-xgb` en `runtime-ml-gbdt`, `breast-cancer-mlp-onnx` en `runtime-dl-onnx`), sus esquemas, límites y umbrales de drift.
- **FastAPI Multi-Model Gateway (`src/gateway/`, `:8000`)**: cero dependencias ML/DL y cero credenciales S3/DB. Expone `POST /v1/models/{model_name}/predict`, `/predict/batch`, **`POST /v1/predict/multi`** (fan-out paralelo con soporte de fallo parcial `200`/`207`), `GET /v1/models`, `POST /v1/models/{model_name}/reload`, `/health`, `/health/live` y `/metrics`.
- **Golden Runtimes (`docker/runtimes/` + `src/runtime/`, `:8001` interno)**: separan explícitamente el target liviano `worker` (serving) del target `trainer` (entrenamiento + DVC + exportación ONNX). Implementan caché LRU de 2 niveles (L1 RAM/VRAM + L2 disco atómico) con patrón *singleflight* (lock por modelo) y carga nativa (`onnxruntime.InferenceSession` sin requerir el paquete `onnx` en `worker`).
- **Audit Collector Parquet (`src/audit_collector/`, `:8090` interno)**: recibe eventos asíncronos no bloqueantes y escribe Parquet particionado (`model_name=<nombre>/dt=YYYY-MM-DD/*.parquet`, esquema estable `features_json`) en `s3://inference-logs` con política IAM de mínimos privilegios (`infra/scripts/audit-s3-policy.json`).
- **Apache Airflow 2.10.5 (`docker/airflow.Dockerfile` + `airflow/dags/`)**: reemplaza limpiamente a Prefect. Sin librerías ML/DL instaladas; orquesta contenedores aislados de forma portable entre Docker Compose (`DockerOperator` vía `docker-proxy`, `mount_tmp_dir=False`, credenciales por Jinja templates `{{ conn.* }}`) y Kubernetes (`KubernetesPodOperator`, `random_name_suffix=True`, `Secret`) según `AIRFLOW_EXECUTION_BACKEND`.
- **Drift Multi-Modelo + Pushgateway (`monitoring-evidently` + `prom/pushgateway:v1.11.0`)**: ejecuta Evidently aislado vía Dynamic Task Mapping (`dag_drift_monitoring`), registra reportes en MLflow y empuja métricas por `grouping_key={"model_name", "runtime_group"}` hacia Pushgateway → Prometheus (`honor_labels: true`) → Grafana (`$runtime_group`, `$model_name`).
- **Backup/Restore Dual, Kubernetes Multi-Modelo y CI/CD de 10 Imágenes CPU**:
  - `backup.sh` y `restore.sh --verify-drill` validan paridad real sobre `mlflow_db`, tablas estables de `airflow_db` (`dag`, `slot_pool`, `alembic_version`) y los 3 buckets MinIO (`mlflow-artifacts`, `dvc-storage`, `inference-logs`).
  - Manifiestos Kubernetes endurecidos en `infra/k8s/multimodel/` y soporte GPU en `infra/docker-compose.gpu.yml`.
  - `.github/workflows/ci-cd.yml` ejecuta `ruff`, pruebas unitarias e integración y construye/verifica/publica las **10 imágenes CPU** con tags inmutables (sin `:latest`).

### Verificación End-to-End de Fase 5

```bash
make verify-phase5
```

Valida automáticamente el stack completo, entrenamiento de los 4 modelos piloto vía Airflow, tráfico multi-modelo (`/v1/predict/multi`), evicción LRU en vivo en `runtime-sklearn`, escritura Parquet en `inference-logs`, drift multi-modelo vía Pushgateway/Prometheus/Grafana, `backup.sh` + `restore.sh --verify-drill` y persistencia tras reinicio.
