# Plan Definitivo (v3.1 — Opción B) — Fase 5: Plataforma Multi-Modelo HTTP Directo con Dependencias Heterogéneas y Apache Airflow

> **Enfoque arquitectónico acordado (Opción B — 100% Open Source OSI, simple y estándar):**
> - **Serving HTTP directo (sin Redis/Valkey en el camino síncrono):** un único **FastAPI Gateway** valida payloads contra `models/catalog.yaml` y enruta por HTTP asíncrono (`httpx.AsyncClient`) en paralelo hacia los **Golden Runtimes** (`runtime-ml-sklearn`, `runtime-ml-gbdt`, `runtime-dl-onnx`, `runtime-dl-torch-gpu`), cada uno con **caché LRU de 2 niveles + patrón *singleflight*** (lock por modelo). Cumple cómodamente con **N modelos en paralelo (ej. 5 modelos) en < 30 s** sin *head-of-line blocking* ni protocolos de cola custom.
> - **Auditoría Parquet desacoplada por HTTP (`audit-collector`):** envío asíncrono no bloqueante (cola en memoria acotada) hacia `audit-collector` → Parquet particionado en MinIO (`inference-logs`) con esquema estable (`features_json`), manteniendo cero credenciales S3/DB en Gateway y Runtimes.
> - **Métricas de drift por estándar oficial Prometheus (`prom/pushgateway`):** el contenedor efímero `monitoring-evidently` publica sus métricas agrupadas por `model_name` y `runtime_group` a Pushgateway (Apache 2.0, ~20 MB), 100% portable entre Docker Compose y Kubernetes.
> - **Ejecución incremental en 2 hitos desplegables y en verde:** **Hito 5A** (Multi-modelo HTTP + Runtimes + Audit Parquet + Pushgateway + tests/CI actualizados) y **Hito 5B** (Reemplazo limpio de Prefect por Apache Airflow 2.10 + Drift multi-modelo + Backup/Restore + K8s + Matriz CI/CD completa de 10 imágenes CPU), manteniendo el stack y todas las pruebas en verde en cada hito.

---

## 1. Decisiones Confirmadas

| Dimensión | Decisión Acordada |
| --- | --- |
| **Licencias** | **100% Open Source aprobadas por la OSI** (Apache 2.0 / MIT / BSD / PostgreSQL / AGPLv3 en MinIO y Grafana). Cero dependencias *source-available* (sin Redis). |
| **Nube / Portabilidad** | **100% agnóstico**: ejecución local con Docker Compose (`DockerOperator`) y manifiestos/operadores portables para Kubernetes (`KubernetesPodOperator` en K3s, GKE/Cloud Composer o EKS/MWAA) mediante `AIRFLOW_EXECUTION_BACKEND=docker\|kubernetes`. Código y metadatos DVC/catálogo empaquetados en cada imagen (cero bind-mounts relativos del repo en tareas Airflow). |
| **Orquestador** | **Reemplazo limpio de Prefect por Apache Airflow 2.10.5** (Hito 5B, sin código muerto ni duplicación). Airflow **nunca** instala librerías de ML/DL; solo orquesta y lanza contenedores aislados por runtime. |
| **Runtimes piloto, targets `worker` vs. `trainer` y 10 imágenes CPU** | 3 runtimes CPU + **4 modelos piloto** (incluyendo 2 modelos en `runtime-ml-sklearn` para verificar evicción LRU real en vivo): **`runtime-ml-sklearn`** (`RandomForest` + `LogisticRegression`), **`runtime-ml-gbdt`** (`xgboost`) y **`runtime-dl-onnx`** (`onnxruntime` puro, con normalización embebida en el grafo `.onnx`), más plantilla GPU **`runtime-dl-torch-gpu`** (perfil `gpu`) y **`monitoring-evidently`** aislado. Cada Dockerfile de runtime separa el target liviano **`worker`** (inferencia HTTP) del target **`trainer`** (entrenamiento, DVC, exportación ONNX). **Total CI/CD CPU: 10 imágenes inmutables** (`gateway`, `audit-collector`, `monitoring-evidently`, `airflow`, 3 `runtime-*-worker`, 3 `runtime-*-trainer`), con tag explícito sin `:latest` (`MLOPS_IMAGE_TAG=0.5.0`, `IMAGE_REGISTRY` opcional). |
| **Contrato del Gateway y `/v1/predict/multi`** | HTTP síncrono estándar: `POST /v1/models/{model_name}/predict`, `POST /v1/models/{model_name}/predict/batch`, **`POST /v1/predict/multi`** (acepta features compartidas `{"models": [...], "features": {...}}` u opcionalmente `{"requests": [{"model_name": ..., "features": {...}}]}`; fan-out paralelo vía `asyncio.gather` con presupuesto global `< 30 s` y **semántica de respuesta parcial**: `200` si todos responden, `207 Multi-Status` si hay éxitos y fallos parciales, `503`/`504` si todos fallan), `GET /v1/models`, `POST /v1/models/{model_name}/reload`, `GET /health`, `GET /health/live`, `GET /metrics`. |
| **Contrato interno Gateway ↔ Runtimes y carga L2** | Runtimes exponen `:8001` interno con `POST /internal/predict`, `POST /internal/predict/batch`, `POST /internal/models/{model_name}/reload`, `GET /health`, `GET /health/live`, `GET /metrics`. Tanto Gateway como Runtimes leen `models/catalog.yaml`. **Descarga uniforme a L2 + carga nativa:** los runtimes descargan artefactos vía `mlflow.artifacts.download_artifacts("models:/<name>@<alias>", dst_path=...)` hacia `/var/lib/mlops/model_cache` y cargan localmente con su librería nativa (`onnxruntime.InferenceSession` sin requerir el paquete `onnx` en el `worker`). |
| **Concurrencia y LRU** | Caché LRU de 2 niveles (L1 RAM/VRAM + L2 disco atómico) y **patrón *singleflight*** (lock por modelo, nunca bloqueo global durante descargas desde MLflow). Default `WORKER_MAX_MODELS_IN_MEMORY=5` en operación (y recreación temporal a `1` con restauración en `trap` durante la prueba de evicción LRU en `verify-phase5.sh`). |
| **Esquema Parquet de auditoría** | Particionado `s3://inference-logs/model_name=<nombre>/dt=YYYY-MM-DD/part-<ts>-<uuid>.parquet` con esquema estable multi-modelo: `event_id`, `timestamp`, `model_name`, `model_version`, `runtime_group`, `prediction`, `predicted_label`, `probability`, `latency_ms`, `features_json` (JSON string para admitir modelos con columnas heterogéneas sin conflictos de esquema PyArrow). |
| **Drift → Prometheus y doble credencial S3** | `monitoring-evidently` empuja métricas a **`prom/pushgateway:v1.11.0`** (`honor_labels: true` en Prometheus) usando `grouping_key={"model_name": ..., "runtime_group": ...}` (sin duplicar labels en cada `Gauge`). Aísla estrictamente `DVC_S3_*` (solo para el subproceso `dvc pull` contra `dvc-storage`) de `AUDIT_S3_*` (explícito en `boto3`/`pyarrow` contra `inference-logs`). |
| **Presupuesto de recursos local (15 GiB RAM)** | Sin Redis, `pushgateway` 128M, `docker-proxy` 128M, `AIRFLOW__WEBSERVER__WORKERS=2`, `AIRFLOW__SCHEDULER__PARSING_PROCESSES=1`, `cpu_training_pool` con `slots=2`, `jupyter` en perfil opcional `experimentation`, servicios `trainer`/`monitoring-evidently` bajo perfil `jobs` (construidos por `make build` sin quedar corriendo), y `build.network: host` (solo build-time). |

---

## 2. Arquitectura Objetivo

```mermaid
flowchart LR
    CLI["Clientes / Aplicaciones"] --> GW["FastAPI Gateway (:8000, sin deps ML/DL)"]
    CAT["models/catalog.yaml"] -.-> GW
    CAT -.-> R1 & R2 & R3

    GW -->|"HTTP async directo (paralelo / multi-model)"| R1["Runtime ml-sklearn (:8001, LRU + Singleflight, 2 modelos)"]
    GW -->|"HTTP async directo"| R2["Runtime ml-gbdt / XGBoost (:8001, LRU + Singleflight)"]
    GW -->|"HTTP async directo"| R3["Runtime dl-onnx / ONNXRuntime puro (:8001, LRU + Singleflight)"]
    GW -.->|"HTTP async directo (perfil gpu)"| R4["Runtime dl-torch-gpu (:8001, CUDA + LRU VRAM)"]

    R1 & R2 & R3 & R4 -->|"HTTP models:/name@champion (sin creds S3)"| MLF["MLflow Tracking & Registry (--serve-artifacts)"]
    MLF --> PG[("PostgreSQL 16.6 (mlflow_db + airflow_db)")]
    MLF --> MINIO[("MinIO S3 (mlflow-artifacts, dvc-storage, inference-logs)")]

    R1 & R2 & R3 & R4 -->|"HTTP POST async no bloqueante (cola acotada)"| COL["Audit Collector (:8090, creds S3 solo inference-logs)"]
    COL -->|"Parquet particionado model_name/dt (features_json)"| MINIO

    AF["Apache Airflow 2.10.5 (Webserver + Scheduler LocalExecutor)"] -->|"DockerOperator (local, mount_tmp_dir=False) / K8sPodOperator (K3s/GKE/EKS)"| PODS["Contenedores Efímeros (Targets trainer / Batch / monitoring-evidently)"]
    PODS -->|"Tracking + Aliases staging/champion"| MLF
    PODS -->|"DVC (dvc-storage) / Parquet (inference-logs)"| MINIO
    PODS -->|"Push métricas drift por grouping_key"| PGW["Prometheus Pushgateway (:9091)"]

    PROM["Prometheus"] -->|"Scrape /metrics"| GW & R1 & R2 & R3 & COL & PGW
    PROM --> GRAF["Grafana (Dashboard parametrizado $runtime_group / $model_name)"]
```

### Presupuesto de Recursos (`deploy.resources.limits` para host de 15 GiB RAM)

| Servicio | Perfil | CPU Limit | Memory Limit | Notas |
| --- | --- | --- | --- | --- |
| `postgres` | default | `1.0` | `512M` | `mlflow_db` + `airflow_db` |
| `minio` | default | `1.0` | `512M` | 3 buckets (`mlflow-artifacts`, `dvc-storage`, `inference-logs`) |
| `mlflow` | default | `1.0` | `1G` | `--serve-artifacts` |
| `gateway` | default | `0.5` | `384M` | FastAPI + httpx, cero deps ML/DL |
| `runtime-sklearn` | default | `1.0` | `1G` | 2 modelos sklearn + caché LRU |
| `runtime-gbdt` | default | `1.0` | `1G` | XGBoost + caché LRU |
| `runtime-onnx` | default | `1.0` | `512M` | ONNXRuntime puro + caché LRU |
| `audit-collector` | default | `0.5` | `384M` | Buffer acotado + PyArrow Parquet |
| `pushgateway` | default | `0.25` | `128M` | `prom/pushgateway:v1.11.0` |
| `docker-proxy` | default (5B) | `0.25` | `128M` | Proxy local exclusivo para `DockerOperator` |
| `airflow-webserver` | default (5B) | `1.0` | `1.5G` | `WORKERS=2` |
| `airflow-scheduler` | default (5B) | `1.0` | `1.5G` | `LocalExecutor`, `PARSING_PROCESSES=1` |
| `prometheus` | default | `0.5` | `512M` | Scrape multi-modelo + Pushgateway |
| `grafana` | default | `0.5` | `512M` | Dashboard `$runtime_group` / `$model_name` |
| `cadvisor` + `node-exporter` | default | `0.75` | `384M` | Métricas de contenedores y host |
| `jupyter` | `experimentation` | `2.0` | `2G` | Opcional bajo `--profile experimentation` |
| `runtime-torch-gpu` | `gpu` | `2.0` | `4G` | Opcional en hosts con NVIDIA Container Toolkit |
| **Total always-on (límites)** | — | — | **~11.0 GiB** | RSS real estimado ~4.5–6.0 GiB + 2 slots `trainer` (~2 GiB pico) |

### Reglas de Seguridad e Higiene (`AGENTS.md`)
- **Aislamiento estricto de credenciales**:
  - `gateway` y `runtime-*`: **cero** variables `AWS_*`, `MINIO_*`, `MLFLOW_S3_*`, `DVC_S3_*`, `AUDIT_S3_*` ni `POSTGRES_*`. Operan únicamente por HTTP contra `MLFLOW_TRACKING_URI` y `AUDIT_COLLECTOR_URL`.
  - `audit-collector`: recibe únicamente `AUDIT_S3_ACCESS_KEY` / `AUDIT_S3_SECRET_KEY` restringidas por `infra/scripts/audit-s3-policy.json` al bucket `inference-logs`.
  - `monitoring-evidently`: recibe `DVC_S3_*` (solo para subproceso `dvc pull` contra `dvc-storage`) y `AUDIT_S3_*` (explícito en `boto3`/`pyarrow` contra `inference-logs`), nunca un `AWS_ACCESS_KEY_ID` compartido ni credenciales root.
  - `airflow-webserver` / `airflow-scheduler`: se conectan únicamente a `airflow_db`, **nunca** reciben `MINIO_ROOT_*` ni `MLFLOW_S3_*`, y no instalan librerías ML/DL. Las credenciales `DVC_S3_*` y `AUDIT_S3_*` se inyectan a contenedores efímeros exclusivamente vía **Jinja templates** (`{{ conn.dvc_s3.login }}`, `{{ conn.dvc_s3.password }}`, `{{ conn.audit_s3.* }}`) en `DockerOperator` (nunca `BaseHook.get_connection()` en tiempo de parseo) y mediante Kubernetes `Secret` (`secret_ref`) en `KubernetesPodOperator`.
  - **Nota explícita sobre `docker-socket-proxy` en local**: `DockerOperator` requiere `CONTAINERS=1`, `POST=1`, `IMAGES=1`, `NETWORKS=1`, `INFO=1` en el proxy. Aunque reduce superficie evitando montar `/var/run/docker.sock` directamente en Airflow, la capacidad de crear contenedores equivale administrativamente a acceso privilegiado local; por ello es **exclusivo de desarrollo local** y en producción se usa `KubernetesPodOperator` con RBAC mínimo.
- **Cero `:latest`**, todas las dependencias fijadas con `==`, contenedores propios **non-root**, puertos publicados exclusivamente en `127.0.0.1` (`runtime-*`, `audit-collector` y `pushgateway` permanecen internos en `mlops-net`), red explícita `name: mlops-net`, `deploy.resources.limits` y `healthcheck` reales en todos los servicios.

---

## 3. Plan de Implementación Paso a Paso (2 Hitos / 7 Bloques)

### Hito 5A — Plataforma Multi-Modelo HTTP, Golden Runtimes, LRU + Singleflight y Auditoría Parquet

*(Prefect permanece operativo hasta completar y validar 5A; al cerrar 5A se actualizan los tests afectados, `ci-cd.yml` para las imágenes 5A y los scripts/tests de Fase 1 para `jupyter` opcional, dejando 5A 100% en verde.)*

#### Bloque 1 — Catálogo Declarativo de Modelos, Esquemas y Contratos Compartidos
- Mover el preprocesamiento y validación compartida de `src/api/preprocessing.py` a `src/common/preprocessing.py` (generalizando `normalize_feature_mapping` y `map_prediction_output` para aceptar `feature_columns` y `class_labels` dinámicos del catálogo, manteniendo compatibilidad con los defaults de Breast Cancer).
- Crear `models/catalog.yaml` con **4 modelos piloto en 3 runtimes CPU** y esquema declarativo extensible (`model_name`, `model_alias`, `runtime_group`, `runtime_url`, `loader_type`, `train_image`, `serve_image`, `train_module`, `training_pool`, `feature_columns`, `class_labels`, `schema_type`, `timeout_seconds`, `max_batch_size`, `drift_features`, `drift_thresholds`, `owner`):
  1. `breast-cancer-classifier` (`runtime-ml-sklearn`, RandomForest, CPU)
  2. `breast-cancer-logreg` (`runtime-ml-sklearn`, LogisticRegression, CPU — **2.º modelo en el mismo `runtime_group` para verificar evicción LRU real en vivo**)
  3. `breast-cancer-xgb` (`runtime-ml-gbdt`, XGBoost, CPU)
  4. `breast-cancer-mlp-onnx` (`runtime-dl-onnx`, MLP exportado a ONNX con normalización `(x - mean) / std` embebida en el grafo `.onnx`, CPU/GPU)
- Crear `src/common/catalog.py` (validación estricta con Pydantic v2: nombres, alias, límites de timeout `<= 30s` por defecto / `<= 60s` máximo, consistencia entre `drift_features` y `feature_columns`, resolución de prefijo `IMAGE_REGISTRY` y tag `MLOPS_IMAGE_TAG` sin `:latest`).
- Crear `src/common/contracts.py` (esquemas Pydantic v2 compartidos para requests/responses HTTP entre Gateway ↔ Runtimes, `MultiPredictRequest`/`MultiPredictResponse` con soporte para features compartidas u overrides por modelo + resultados parciales, y `AuditEvent`/`AuditEventBatch` hacia `audit-collector`).
- Pruebas unitarias en `tests/unit/test_phase5_catalog.py` y migración de `tests/unit/test_phase3_preprocessing.py` hacia `src.common.preprocessing`.

#### Bloque 2 — Golden Runtimes (`worker` vs. `trainer`) y Módulos de Entrenamiento
- Crear carpeta `docker/runtimes/` con Dockerfiles multi-stage non-root (target **`worker`** mínimo para serving HTTP y target **`trainer`** con `dvc==3.67.1`, `dvc-s3==3.3.0`, `git` y herramientas de entrenamiento/exportación, todo fijado con `==`; el target `trainer` y `monitoring-evidently` empaquetan `src/`, `models/catalog.yaml`, `.dvc/config`, `data/raw/breast_cancer.csv.dvc`, `dvc.yaml`, `dvc.lock` y soportan `dvc pull` sin `.git` en contenedores efímeros):
  - `docker/runtimes/runtime-ml-sklearn.Dockerfile` + `requirements-runtime-sklearn-worker.txt` (`fastapi`, `uvicorn`, `pydantic`, `httpx`, `prometheus-client`, `mlflow-skinny`, `PyYAML`, `scikit-learn`, `pandas`, `numpy`, `cloudpickle`) / `requirements-runtime-sklearn-trainer.txt` (añade `dvc`, `dvc-s3`).
  - `docker/runtimes/runtime-ml-gbdt.Dockerfile` + `requirements-runtime-gbdt-worker.txt` (`fastapi`, `uvicorn`, `pydantic`, `httpx`, `prometheus-client`, `mlflow-skinny`, `PyYAML`, `xgboost`, `pandas`, `numpy`) / `requirements-runtime-gbdt-trainer.txt` (añade `dvc`, `dvc-s3`, `cloudpickle`, `scikit-learn` para métricas).
  - `docker/runtimes/runtime-dl-onnx.Dockerfile`:
    - Target `worker`: únicamente `fastapi`, `uvicorn`, `pydantic`, `httpx`, `prometheus-client`, `mlflow-skinny`, `PyYAML`, `onnxruntime`, `numpy` (**sin** `torch`, **sin** `scikit-learn`, **sin** `pandas`, **sin** `onnx`).
    - Target `trainer`: añade `onnx`, `pandas`, `dvc`, `dvc-s3`, `cloudpickle` para entrenar el MLP en NumPy puro, calcular `accuracy`/`f1_macro`/`roc_auc` en NumPy puro, construir el grafo ONNX con nodos `Sub` + `Div` (normalización embebida) y salida de probabilidades `(N, 2)` cumpliendo `roc_auc >= 0.92`, y registrar con `mlflow.onnx.log_model`.
  - `docker/runtimes/runtime-dl-torch-gpu.Dockerfile` + `requirements-runtime-torch-gpu.txt` (plantilla GPU CUDA fijada bajo perfil `gpu`).
  - `docker/runtimes/monitoring-evidently.Dockerfile` + `requirements-monitoring-evidently.txt` (`evidently==0.6.7`, `numpy==2.0.2`, `pandas==2.2.3`, `pyarrow`, `boto3`, `PyYAML`, `prometheus-client`, `dvc`, `dvc-s3`, `mlflow-skinny==2.19.0`) — **aísla por completo Evidently** y su restricción `numpy<2.1`.
- Módulos de entrenamiento CLI puros (desacoplados del orquestador, con flags `--pull-dvc`, `--prepare-data` y `--promote` invocando `evaluate_and_promote`):
  - Actualizar `src/models/train.py` (RandomForest → `breast-cancer-classifier`) y añadir `src/models/train_logreg.py` (LogisticRegression → `breast-cancer-logreg`).
  - Mantener `src/models/evaluate.py` (compuerta `staging` / `champion`).
  - Añadir `src/models/train_xgb.py` (`XGBClassifier` → `breast-cancer-xgb`, firma MLflow y trazabilidad DVC).
  - Añadir `src/models/train_onnx.py` (MLP en NumPy puro + métricas en NumPy puro + normalización embebida en grafo ONNX salida `(N, 2)` → `mlflow.onnx.log_model` como `breast-cancer-mlp-onnx`).

#### Bloque 3 — FastAPI Gateway + Runtimes HTTP con Caché LRU de 2 Niveles y *Singleflight*
- Crear `src/gateway/` (`config.py`, `schemas.py`, `router_client.py`, `metrics.py`, `main.py`) + `docker/gateway.Dockerfile` (multi-stage, non-root `appuser`, ~140 MB, **cero librerías ML/DL**):
  - `POST /v1/models/{model_name}/predict`: valida dinámicamente contra `feature_columns`/`schema_type` del catálogo (`422` si falla, `404` si el modelo no existe) y enruta vía `httpx.AsyncClient` hacia `POST /internal/predict` del runtime propietario (`504` ante timeout, `503` si el runtime no responde).
  - `POST /v1/models/{model_name}/predict/batch`: valida `max_batch_size` y enruta a `POST /internal/predict/batch`.
  - **`POST /v1/predict/multi`**: acepta `{"models": [...], "features": {...}}` o `{"requests": [{"model_name": ..., "features": {...}}]}`, ejecuta **fan-out paralelo** vía `asyncio.gather` respetando presupuesto global (`<= 30 s`), devuelve `200` si todos responden, `207 Multi-Status` si hay éxitos y fallos parciales, o `503`/`504` si fallan todos, incluyendo resultados/errores y latencias por modelo.
  - `GET /v1/models`: devuelve el catálogo cargado, `runtime_group` y estado.
  - `POST /v1/models/{model_name}/reload`: reenvía la invalidación de caché a `POST /internal/models/{model_name}/reload` del runtime propietario.
  - `GET /health` (`200` si catálogo cargado y runtimes configurados saludables, `503` degradado), `GET /health/live`, `GET /metrics` (etiquetas normalizadas con plantilla de ruta + `model_name` para evitar alta cardinalidad).
- Crear `src/runtime/` (`config.py`, `lru_cache.py`, `loaders.py`, `audit_client.py`, `metrics.py`, `app.py`):
  - **Caché LRU de 2 niveles + patrón *singleflight***:
    - Nivel 1 (RAM/VRAM): `OrderedDict` con límite `WORKER_MAX_MODELS_IN_MEMORY` (default `5` en operación normal; configurable a `1` para pruebas de evicción), evicción LRU explícita (`del` + `gc.collect()` + `torch.cuda.empty_cache()` cuando haya CUDA).
    - **Locks por modelo (*singleflight*):** un lock por `model_name` garantiza que dos requests simultáneos al mismo modelo en frío solo lo descarguen una vez, y que la descarga del modelo A **no bloquee** inferencias concurrentes de modelos B/C ya cargados.
    - Nivel 2 (Disco local `/var/lib/mlops/model_cache`): descarga atómica (`tmp` → `os.replace`) vía `mlflow.artifacts.download_artifacts(...)` por `(model_name, model_version)` con límite `WORKER_MAX_DISK_MODELS` y limpieza de versiones obsoletas.
    - Verificación periódica del alias `champion` en MLflow (`ALIAS_REFRESH_TTL_SECONDS`) + invalidación inmediata vía `POST /internal/models/{model_name}/reload`.
  - **Adaptadores de carga perezosos y nativos (`loaders.py`)**: cargan desde el directorio L2 en disco (`sklearn`, `xgboost`, `onnxruntime.InferenceSession` sobre `model.onnx` sin importar `onnx`, y `pytorch`).
  - **Cliente de auditoría no bloqueante (`audit_client.py`)**: cola `asyncio.Queue` acotada + tarea en segundo plano que agrupa y envía micro-lotes por HTTP `POST /v1/events` hacia `audit-collector` (si falla o se llena, descarta sin afectar latencia de inferencia e incrementa `mlops_audit_dropped_total`).
  - **Métricas Prometheus (`/metrics` en `:8001` interno)**: `mlops_worker_cache_hits_total`, `mlops_worker_cache_misses_total`, `mlops_worker_cache_evictions_total`, `mlops_worker_model_load_seconds`, `mlops_worker_models_loaded`, `inference_predictions_total`, `inference_prediction_duration_seconds`, `mlops_audit_dropped_total`.
- En `infra/docker-compose.yml`:
  - Fijar `networks.mlops-net.name: mlops-net` y `build.network: host` en todos los servicios construidos localmente.
  - Retirar el servicio monolítico `serving` (y limpiar `src/api/`, `docker/serving.Dockerfile`, `docker/requirements-serving.txt`, `tests/integration/test_serving_api.py`).
  - Cablear `gateway`, `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx` (y servicios `profiles: ["jobs"]` para construir los targets `trainer` y `monitoring-evidently` con tags explícitos `mlops-*-trainer:${MLOPS_IMAGE_TAG:-0.5.0}` y `mlops-monitoring-evidently:${MLOPS_IMAGE_TAG:-0.5.0}`).
  - Mover `jupyter` al perfil opcional `profiles: ["experimentation"]` para mantener el consumo base de RAM bajo en hosts de 15 GiB.

#### Bloque 4 — Auditoría Parquet Particionada (`audit-collector` HTTP) + Pushgateway + Drift Multi-Modelo + Grafana + Cierre Verde 5A
- Crear política S3 de mínimos privilegios `infra/scripts/audit-s3-policy.json` (solo bucket `inference-logs`) y actualizar `infra/scripts/init-minio.sh` para aprovisionar `inference-logs` + usuario `AUDIT_S3_ACCESS_KEY`.
- Crear `src/audit_collector/` (`config.py`, `writer.py`, `metrics.py`, `main.py`) + `docker/audit-collector.Dockerfile` (multi-stage, non-root, `fastapi`, `uvicorn`, `pydantic`, `pyarrow`, `boto3`, `prometheus-client`):
  - Recibe micro-lotes en `POST /v1/events` (interno en `:8090`), los acumula en buffer acotado en memoria y hace flush periódico (por tamaño o intervalo, en `SIGTERM` y bajo demanda vía `POST /v1/flush`) a Parquet particionado (`s3://inference-logs/model_name=<nombre>/dt=YYYY-MM-DD/part-<ts>-<uuid>.parquet`) con esquema estable (`features_json`).
  - Expone `/health` y `/metrics` (`mlops_audit_records_written_total`, `mlops_audit_batches_flushed_total`, `mlops_audit_errors_total`).
- Añadir servicio `pushgateway` (`prom/pushgateway:v1.11.0`, interno `:9091` en `mlops-net`, `memory: 128M`, healthcheck `/-/healthy`) en `infra/docker-compose.yml`.
- Actualizar `monitoring/evidently/drift.py` (CLI ejecutable dentro de `monitoring-evidently`):
  - Usa `src.common.preprocessing` y `models/catalog.yaml` (elimina acoplamiento a `src.api`).
  - Obtiene datos de referencia con `DVC_S3_*` aislado (o ruta local en tests), lee Parquet particionado por `model_name` desde `s3://inference-logs` con `AUDIT_S3_*` explícito (manteniendo lectura local en tests), decodifica `features_json`, ejecuta Evidently sobre `drift_features` y umbrales del catálogo, registra el reporte HTML/JSON en MLflow (`--serve-artifacts`) y hace **push** de las métricas (`mlops_data_drift_detected`, `mlops_data_drift_share`, `mlops_drifted_features_count`, `mlops_key_features_drifted_count`, `mlops_drift_last_run_timestamp_seconds`) a `PUSHGATEWAY_URL` usando `grouping_key={"model_name": ..., "runtime_group": ...}` (sin duplicar labels en los `Gauge`).
- Actualizar `infra/prometheus/prometheus.yml` (scrapes a `gateway`, `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `audit-collector`, `pushgateway` con `honor_labels: true`, `cadvisor`, `node-exporter`) y `infra/prometheus/alert-rules.yml`:
  - Reemplazar `ServingModelUnloaded` por `HighInferenceLatencyP95` por `model_name`, `LowModelCacheHitRatio` (con guarda de volumen mínimo para evitar falsas alertas en arranque en frío), `HighGatewayErrorRate` y `SignificantDataDriftDetected` por `model_name` (`{{ $labels.model_name }}`, `{{ $labels.runtime_group }}`).
- Actualizar `monitoring/dashboards/mlops-observability.json` con variables dinámicas `$runtime_group` y `$model_name`, paneles de latencia/caché LRU y vista ejecutiva multi-modelo.
- **Cierre verde de Hito 5A:** añadir `tests/unit/test_phase5_catalog.py`, `tests/unit/test_phase5_lru_cache.py`, `tests/integration/test_phase5_gateway_and_runtimes.py`, alinear `tests/unit/test_phase3_*.py`, `tests/unit/test_phase4_*.py`, `tests/integration/test_phase4_observability.py`, `verify-phase1.sh` / `test_phase1_infra.py` (perfil `experimentation` para `jupyter`), `pipelines/flows/drift_monitoring_flow.py` y `.github/workflows/ci-cd.yml` (matriz 5A), asegurando `ruff` + `unittest` + `pytest` 100% en verde antes de pasar a 5B.

---

### Hito 5B — Reemplazo de Prefect por Apache Airflow, Backup/Restore, K8s y Matriz CI/CD Completa

#### Bloque 5 — Reemplazo Limpio de Prefect por Apache Airflow (Agnóstico)
- Actualizar `infra/scripts/init-postgres.sh` e `infra/.env.example`:
  - Reemplazar `PREFECT_DB` por `AIRFLOW_DB=airflow_db` y documentar `AIRFLOW_PORT=8080`, `AIRFLOW_ADMIN_USER`, `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_FERNET_KEY` (base64 URL-safe de 32 bytes válida — generada automáticamente en `make env-init`), `AIRFLOW_WEBSERVER_SECRET_KEY`, `AIRFLOW_EXECUTION_BACKEND=docker`, `DOCKER_NETWORK=mlops-net`, `MLOPS_IMAGE_TAG=0.5.0`, `IMAGE_REGISTRY=`, `MINIO_AUDIT_BUCKET=inference-logs`, `AUDIT_S3_*`, `AUDIT_COLLECTOR_URL`, `PUSHGATEWAY_URL`, `GATEWAY_PORT=8000`, `WORKER_MAX_MODELS_IN_MEMORY=5`, `WORKER_MAX_DISK_MODELS=10`, `ALIAS_REFRESH_TTL_SECONDS=30`.
  - Asegurar creación idempotente de `airflow_db` al iniciar `airflow-init` (compatible con volúmenes `pg_data` existentes de Fase 4 sin borrar datos).
- En `infra/docker-compose.yml`:
  - Remover `prefect-server`, `prefect-worker`, los volúmenes legados `inference_logs` y `monitoring_reports`, `pipelines/flows/`, `infra/scripts/start-prefect-worker.sh`, `docker/training.Dockerfile` y `docker/requirements-training.txt`.
  - Añadir `docker-proxy` (`tecnativa/docker-socket-proxy` con tag semver exacto verificado, `CONTAINERS=1`, `POST=1`, `IMAGES=1`, `NETWORKS=1`, `INFO=1`), `airflow-init` (one-shot idempotente: crea `airflow_db` si falta, `airflow db migrate`, crea usuario admin, conexiones cifradas `dvc_s3`/`audit_s3` y pools `cpu_training_pool` con `slots=2` y `gpu_training_pool` con `slots=1`), `airflow-webserver` (`127.0.0.1:${AIRFLOW_PORT:-8080}:8080`, `AIRFLOW__WEBSERVER__WORKERS=2`) y `airflow-scheduler` (`LocalExecutor` sobre `airflow_db`, `AIRFLOW__SCHEDULER__PARSING_PROCESSES=1`).
  - Construir `docker/airflow.Dockerfile` sobre `apache/airflow:2.10.5-python3.11` instalando únicamente `apache-airflow-providers-docker` y `apache-airflow-providers-cncf-kubernetes` fijados con el archivo oficial de **constraints** de Airflow `2.10.5` (**cero librerías de ML/DL**).
- Crear `airflow/dags/`:
  - `airflow/dags/common/runtime_runner.py` (abstracción portable `DockerOperator` con `mount_tmp_dir=False` y credenciales vía Jinja templates `{{ conn.dvc_s3.* }}`/`{{ conn.audit_s3.* }}` ↔ `KubernetesPodOperator` con `random_name_suffix=True` y `secret_ref` según `AIRFLOW_EXECUTION_BACKEND`).
  - `airflow/dags/dag_model_training.py`: genera tareas estáticas en bucle desde `models/catalog.yaml` (permite `pool` específico `cpu_training_pool`/`gpu_training_pool` e imagen `train_image` por modelo, `is_paused_upon_creation=False`).
  - `airflow/dags/dag_drift_monitoring.py`: **Dynamic Task Mapping `.expand()`** sobre los modelos activos del catálogo ejecutando `monitoring-evidently` sin `container_name` fijo (`is_paused_upon_creation=False`).
  - `airflow/dags/dag_batch_inference.py`: plantilla portable de inferencia batch en contenedor aislado leyendo/escribiendo Parquet en `s3://inference-logs/batch-outputs/` (verificada en unit tests `test_phase5_airflow_dags.py`).
- Actualizar `Makefile` (`make build` construyendo servicios + perfil `jobs`, `make dvc-push` / `make dvc-pull` mediante contenedor one-shot del target `trainer` con bind-mount local, `make smoke-test` con perfil `experimentation`, `make lint` → `ruff check src monitoring airflow tests`, targets `airflow-train`, `airflow-drift`, `verify-phase5`).
- Actualizar `infra/scripts/backup.sh` y `infra/scripts/restore.sh`:
  - Respaldar `mlflow_db`, `airflow_db` y los 3 buckets (`mlflow-artifacts`, `dvc-storage`, `inference-logs`).
  - En `--verify-drill`: restaurar tanto `mlflow_db` como `airflow_db` en DBs temporales (`mlflow_db_restore_drill` y `airflow_db_restore_drill`, limpiando ambas en `trap`), validar paridad sobre tablas estables de Airflow (`dag`, `slot_pool`, `alembic_version`) y paridad exacta en los 3 buckets MinIO (incluyendo objetos `.parquet` en `inference-logs`).

#### Bloque 6 — Manifiestos K3s/Kubernetes (HPA Estándar) y Matriz CI/CD (10 Imágenes CPU)
- Reemplazar los manifiestos legados `infra/k8s/serving-*.yaml` por `infra/k8s/multimodel/`:
  - `gateway-deployment.yaml`, `gateway-service.yaml`, `gateway-hpa.yaml`
  - `runtime-sklearn-deployment.yaml` (+ Service + HPA), `runtime-gbdt-deployment.yaml` (+ Service + HPA), `runtime-onnx-deployment.yaml` (+ Service + HPA), `runtime-torch-gpu-deployment.yaml` (+ Service)
  - `audit-collector-deployment.yaml` (+ Service)
  - `pushgateway-deployment.yaml` (+ Service)
  - Todos con `minReplicas >= 1` para runtimes online síncronos, `emptyDir` para `/var/lib/mlops/model_cache`, `runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, probes reales y cero credenciales S3/DB en Gateway/Runtimes.
- Actualizar `infra/docker-compose.gpu.yml` para apuntar a `runtime-torch-gpu` (bajo perfil `gpu`) y `jupyter` (perfil `experimentation`).
- Actualizar `.github/workflows/ci-cd.yml` (manteniendo `ubuntu-24.04` + Node 24):
  - Job `lint-and-test`: ejecuta `ruff check src monitoring airflow tests` y pruebas unitarias/integración core en un `venv` mínimo (sin mezclar Airflow + Evidently + runtimes).
  - Job matriz `build-verify-publish`: construye, verifica ejecución non-root, ejecuta pruebas específicas (p. ej. `test_phase5_airflow_dags.py` dentro de `mlops-airflow`, smoke imports por runtime) y publica en GHCR con tags inmutables (`sha-...`, semver, sin `:latest`) las **10 imágenes CPU**: `mlops-gateway`, `mlops-audit-collector`, `mlops-runtime-sklearn-worker`, `mlops-runtime-sklearn-trainer`, `mlops-runtime-gbdt-worker`, `mlops-runtime-gbdt-trainer`, `mlops-runtime-onnx-worker`, `mlops-runtime-onnx-trainer`, `mlops-monitoring-evidently` y `mlops-airflow` (excluyendo la imagen CUDA GPU del build por defecto en runners CPU).

#### Bloque 7 — Pruebas Finales, Scripts de Verificación y Documentación
- **Tests unitarios (`tests/unit/`)**:
  - `test_phase5_catalog.py`, `test_phase5_lru_cache.py`, `test_phase5_airflow_dags.py`, `test_phase5_infra.py`.
  - Actualizar `test_phase1_infra.py` (`AIRFLOW_DB`, `jupyter` en perfil `experimentation`), `test_phase2_infra.py`, `test_phase2_pipeline_modules.py`, `test_phase3_infra.py`, `test_phase3_preprocessing.py`, `test_phase4_infra.py` y `test_phase4_monitoring.py` sin debilitar aserciones de seguridad.
- **Tests de integración (`tests/integration/`)**:
  - `test_phase5_gateway_and_runtimes.py` y actualización de `test_phase4_observability.py`.
- **Verificación E2E real (`infra/scripts/verify-phase5.sh` + actualización de `verify-phase1..4.sh` y `Makefile`)**:
  1. Levanta el stack completo y valida estado `healthy` de todos los servicios activos (`postgres`, `minio`, `minio-init`, `mlflow`, `gateway`, `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `audit-collector`, `pushgateway`, `docker-proxy`, `airflow-webserver`, `airflow-scheduler`, `prometheus`, `grafana`, `cadvisor`, `node-exporter`).
  2. Dispara `dag_model_training` en **Apache Airflow** para los **4 modelos piloto** en contenedores `trainer` aislados y verifica sus versiones `champion` en MLflow Model Registry.
  3. Envía tráfico real vía **un único Gateway** (`127.0.0.1:8000`):
     - `POST /v1/models/{name}/predict` y `/predict/batch` a los 4 modelos (midiendo *cache miss* `< 15 s` y *cache hit* `< 1 s`).
     - **`POST /v1/predict/multi`** consultando los 4 modelos en paralelo (`< 30 s` en frío, `< 1 s` en caliente) + verificación de fallo parcial (`207 Multi-Status`).
     - **Evicción LRU real en vivo** en `runtime-sklearn` (recreando temporalmente `runtime-sklearn` con `WORKER_MAX_MODELS_IN_MEMORY=1`, alternando `breast-cancer-classifier` y `breast-cancer-logreg`, verificando `mlops_worker_cache_evictions_total > 0` y restaurando a `5` en `trap`), más `422` y `404`.
  4. Ejecuta `POST /v1/flush` en `audit-collector`, verifica escritura Parquet particionada (`features_json`) en MinIO (`inference-logs`) y ausencia total de credenciales S3/DB en `gateway` y `runtime-*`.
  5. Dispara `dag_drift_monitoring` en Airflow (Dynamic Task Mapping + contenedor `monitoring-evidently`) sobre tráfico con drift y verifica push a `pushgateway` → alerta en Prometheus + métricas multi-modelo en Grafana.
  6. Ejecuta `backup.sh` + `restore.sh --verify-drill` (paridad real sobre `mlflow_db`, tablas estables de `airflow_db` y los 3 buckets de MinIO) y persistencia tras `docker compose down` + `up -d`.
- **Documentación en español**: actualizar `README.md`, `AGENTS.md`, `docs/setup-guide.md`, `docs/model-integration-guide.md`, `docs/backup-restore.md` y `docs/scaling-guide.md`.

---

## 4. Criterios de Aceptación (Go / No-Go)

- [x] `ruff check src monitoring airflow tests` sin errores y **100% de tests unitarios e integración en verde** (incluyendo validación de DAGs dentro de `mlops-airflow`).
- [x] **100% Open Source OSI** (cero Redis / licencias *source-available*, cero `:latest`, todo non-root y fijado con `==`, **10 imágenes CPU** publicadas con tags inmutables).
- [x] **4 modelos piloto en 3 runtimes aislados (`sklearn` RF + LogReg, `xgboost`, `onnxruntime` puro)** entrenados por Airflow en targets `trainer` aislados y servidos simultáneamente detrás del **mismo FastAPI Gateway** cumpliendo **< 15 s en frío, < 1 s en caliente y < 30 s en consultas multi-modelo en paralelo (`/v1/predict/multi`, con soporte de fallo parcial `207`)**.
- [x] **Evicción LRU + *singleflight*** verificados en vivo sobre `runtime-sklearn` (`mlops_worker_cache_evictions_total > 0`) + cero OOM + cero credenciales S3/DB en `gateway` ni `runtime-*`.
- [x] **Airflow 2.10** corriendo sin ninguna librería de ML instalada, credenciales exclusivamente vía Jinja templates / Kubernetes `Secret`, abstracción probada para `docker` (`mount_tmp_dir=False`) y `kubernetes` (`secret_ref`), y migración limpia sobre `pg_data` existente o vacío.
- [x] **Auditoría Parquet particionada** (`features_json`) en MinIO (`inference-logs`) vía `audit-collector` HTTP + **drift Evidently** en contenedor independiente (aislando `DVC_S3_*` y `AUDIT_S3_*`) publicando a **Prometheus Pushgateway** + **Grafana** parametrizado por `$runtime_group` y `$model_name`.
- [x] **Backup y simulacro de restauración (`--verify-drill`)** pasando con paridad real sobre `mlflow_db`, tablas estables de `airflow_db` y los 3 buckets de MinIO.
- [x] **Persistencia completa** tras `docker compose down` y `docker compose up -d`.
