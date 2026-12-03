# Plan Definitivo — Fase 5: Plataforma Multi-Modelo con Dependencias Heterogéneas y Apache Airflow

## 1. Decisiones Confirmadas

| Dimensión | Decisión Acordada |
| --- | --- |
| **Nube / Portabilidad** | **100% agnóstico**: ejecución local con Docker Compose (`DockerOperator`) y manifiestos/operadores portables para Kubernetes (`KubernetesPodOperator` en K3s, GKE/Cloud Composer o EKS/MWAA) mediante variable `AIRFLOW_EXECUTION_BACKEND=docker\|kubernetes`. |
| **Orquestador** | **Reemplazo limpio de Prefect por Apache Airflow** (sin dejar código muerto ni duplicación de servicios). Airflow **nunca** instala librerías de ML/DL en su imagen; solo orquesta ETLs y dispara contenedores aislados por grupo de runtime. |
| **Runtimes piloto** | 3 runtimes reales ejecutables en CPU local para demostrar aislamiento total de dependencias: **`runtime-ml-sklearn`**, **`runtime-ml-gbdt` (`xgboost`)** y **`runtime-dl-onnx` (`onnxruntime`)**, más la plantilla lista para GPU **`runtime-dl-torch-gpu`** y contenedor independiente **`monitoring-evidently`** (eliminando definitivamente el conflicto `numpy<2.1` de Evidently con el resto de modelos). |
| **Contrato del Gateway** | `POST /v1/models/{model_name}/predict` (y `/predict/batch`) soporta **ambos modos**: **síncrono por defecto** (espera resultado desde Redis hasta `timeout_seconds <= 60s`) y **asíncrono** (`?mode=async` → HTTP `202 Accepted` + `GET /v1/jobs/{job_id}`). |
| **Rama y versionado** | Nueva rama `feat/phase-5-multimodel-airflow` desde `main`, commits atómicos verificables y release final tras pasar regresión completa + E2E. |

---

## 2. Arquitectura Objetivo

```mermaid
flowchart LR
    CLI["Clientes / Aplicaciones"] --> GW["FastAPI Gateway (:8000, sin deps ML/DL)"]
    CAT["models/catalog.yaml"] -.-> GW
    GW -->|"Sync (<=60s) o Async (202 + job_id)"| REDIS[("Redis 7.4 (Colas + Resultados TTL + Audit Stream)")]

    REDIS -->|"queue:runtime-ml-sklearn"| W1["Worker ml-sklearn (CPU + LRU RAM/NVMe)"]
    REDIS -->|"queue:runtime-ml-gbdt"| W2["Worker ml-gbdt / XGBoost (CPU + LRU)"]
    REDIS -->|"queue:runtime-dl-onnx"| W3["Worker dl-onnx / ONNXRuntime (CPU/GPU + LRU)"]
    REDIS -.->|"queue:runtime-dl-torch-gpu (perfil gpu)"| W4["Worker dl-torch-gpu (CUDA + LRU VRAM)"]

    W1 & W2 & W3 & W4 -->|"HTTP models:/name@champion (sin creds S3)"| MLF["MLflow Tracking & Registry (--serve-artifacts)"]
    MLF --> PG[("PostgreSQL (mlflow_db + airflow_db)")]
    MLF --> MINIO[("MinIO S3 (mlflow-artifacts, dvc-storage, inference-logs)")]

    W1 & W2 & W3 & W4 -->|"Eventos asíncronos"| REDIS
    REDIS -->|"stream:inference-audit"| COL["Audit Collector (creds S3 solo inference-logs)"]
    COL -->|"Parquet particionado model_name/dt"| MINIO

    AF["Apache Airflow 2.10 (Webserver + Scheduler LocalExecutor)"] -->|"DockerOperator (local) / K8sPodOperator (K3s/GKE/EKS)"| PODS["Contenedores Efímeros por Runtime Group (Train, Batch, Evidently Drift)"]
    PODS -->|"Tracking + Aliases staging/champion"| MLF
    PODS -->|"DVC / Parquet / Reportes"| MINIO

    PROM["Prometheus"] -->|"Scrape /metrics"| GW & W1 & W2 & W3 & COL
    PROM --> GRAF["Grafana (Dashboard parametrizado $runtime_group / $model_name)"]
```

### Reglas de Seguridad e Higiene que se Mantienen (`AGENTS.md`)
- **Aislamiento estricto de credenciales**:
  - `gateway` y `worker-*`: **cero** variables `AWS_*`, `MINIO_*`, `MLFLOW_S3_*`, `DVC_S3_*`, `AUDIT_S3_*` ni `POSTGRES_*`. Operan únicamente contra `MLFLOW_TRACKING_URI` y `REDIS_URL`.
  - `audit-collector`: recibe únicamente `AUDIT_S3_ACCESS_KEY` / `AUDIT_S3_SECRET_KEY` restringidas por `infra/scripts/audit-s3-policy.json` al bucket `inference-logs`.
  - `airflow-webserver` / `airflow-scheduler`: se conectan únicamente a `airflow_db` (sin credenciales `MINIO_ROOT_*` ni `MLFLOW_S3_*`, y sin librerías ML instaladas). En local, el acceso a Docker para `DockerOperator` pasa por un **`docker-socket-proxy` de mínimos privilegios** (solo endpoints de contenedores/redes necesarios, nunca acceso root directo al host).
- **Cero `:latest`**, todas las dependencias fijadas con `==`, contenedores propios **non-root**, puertos publicados exclusivamente en `127.0.0.1`, `deploy.resources.limits` y `healthcheck` reales en todos los servicios.

---

## 3. Plan de Implementación Paso a Paso (7 Bloques / Commits)

### Bloque 1 — Catálogo Declarativo de Modelos y Contratos Compartidos
- Crear `models/catalog.yaml` con los 3 modelos piloto iniciales:
  1. `breast-cancer-classifier` (`runtime-ml-sklearn`, online, CPU)
  2. `breast-cancer-xgb` (`runtime-ml-gbdt`, online, CPU — dependencia `xgboost` aislada)
  3. `breast-cancer-mlp-onnx` (`runtime-dl-onnx`, online, CPU/GPU — modelo neuronal PyTorch/MLP exportado a ONNX y servido con `onnxruntime` puro)
- Crear `src/common/catalog.py` (validación estricta con Pydantic v2: valida `model_name`, `model_alias`, `runtime_group`, `execution_mode`, `gpu_required`, `timeout_seconds`, `max_batch_size`, `schema_type`, `drift_features`, `drift_thresholds`, `owner`).
- Crear `src/common/protocol.py` (contratos JSON de mensajes de cola Redis: `InferenceJobRequest`, `InferenceJobResult`, `AuditEvent`, claves y prefijos estandarizados).
- Pruebas unitarias en `tests/unit/test_phase5_catalog.py`.

### Bloque 2 — Golden Runtimes (Entrenamiento + Serving + Monitoring Aislados) y Modelos Piloto
- Crear carpeta `docker/runtimes/` con Dockerfiles multi-stage non-root y archivos de requisitos exactos:
  - `docker/runtimes/runtime-ml-sklearn.Dockerfile` + `requirements-runtime-sklearn.txt`
  - `docker/runtimes/runtime-ml-gbdt.Dockerfile` + `requirements-runtime-gbdt.txt` (`xgboost`, `numpy`, `pandas`, `mlflow-skinny`, `redis`, `prometheus-client`)
  - `docker/runtimes/runtime-dl-onnx.Dockerfile` + `requirements-runtime-onnx.txt` (`onnxruntime`, `numpy`, `mlflow-skinny`, `redis`, `prometheus-client` — **sin** `scikit-learn` ni `torch`!)
  - `docker/runtimes/runtime-dl-torch-gpu.Dockerfile` + `requirements-runtime-torch-gpu.txt` (plantilla GPU CUDA fijada)
  - `docker/runtimes/monitoring-evidently.Dockerfile` + `requirements-monitoring-evidently.txt` (`evidently==0.6.7`, `numpy==2.0.2`, `pandas==2.2.3`, `pyarrow`, `boto3` o lectura scoped, `mlflow-skinny==2.19.0`) — **aísla por completo Evidently** para que los modelos puedan usar cualquier versión de `numpy`!
- Crear módulos de entrenamiento modulares (CLI puros, sin acoplar a Airflow ni Prefect):
  - Mantener `src/models/train.py` (sklearn) y `src/models/evaluate.py` (compuerta `staging` / `champion`).
  - Añadir `src/models/train_xgb.py` (entrena `XGBClassifier`, firma MLflow, trazabilidad DVC y registro como `breast-cancer-xgb`).
  - Añadir `src/models/train_onnx.py` (entrena MLP / red neuronal, exporta a formato estándar **ONNX** y registra con `mlflow.onnx.log_model` como `breast-cancer-mlp-onnx`).

### Bloque 3 — FastAPI Gateway + Redis + Workers Genéricos con Caché LRU de 2 Niveles
- Crear `src/gateway/` (`config.py`, `schemas.py`, `queue_client.py`, `metrics.py`, `main.py`) + `docker/gateway.Dockerfile` (multi-stage, non-root `appuser`, ~150 MB, **cero librerías ML/DL**):
  - `POST /v1/models/{model_name}/predict` (síncrono por defecto hasta `timeout_seconds <= 60s`; `?mode=async` → `202` + `job_id`).
  - `POST /v1/models/{model_name}/predict/batch` (síncrono + `?mode=async`).
  - `GET /v1/jobs/{job_id}` (consulta estado `queued|running|completed|failed` y resultado).
  - `GET /v1/models` (catálogo cargado y estado).
  - `POST /v1/models/{model_name}/reload` (publica evento de invalidación de caché hacia el `runtime_group`).
  - `GET /health` (`200` si Redis + catálogo OK, `503` degradado), `GET /health/live`, `GET /metrics`.
- Crear `src/worker/` (`config.py`, `lru_cache.py`, `loaders.py`, `metrics.py`, `runner.py`):
  - **Caché LRU de 2 niveles**:
    - Nivel 1 (RAM/VRAM): `OrderedDict` con límite `WORKER_MAX_MODELS_IN_MEMORY`, evicción LRU explícita (`del` + `gc.collect()` + `torch.cuda.empty_cache()` cuando haya CUDA).
    - Nivel 2 (Disco local `/var/lib/mlops/model_cache`): artefactos descargados por `(model_name, model_version)` para recargas rápidas (~1–3 s) en *cache miss* de RAM.
    - Verificación periódica del alias `champion` en MLflow (`ALIAS_REFRESH_TTL_SECONDS`) + invalidación inmediata por canal Redis Pub/Sub.
  - **Adaptadores de carga por runtime (`loaders.py`)**: `sklearn`, `xgboost`, `onnxruntime`, `pytorch` (importados de forma perezosa según `WORKER_RUNTIME_FLAVOR`).
  - **Servidor HTTP liviano de `/health` y `/metrics`** en el worker (puerto interno `9101` en `mlops-net`) exponiendo `mlops_worker_cache_hits_total`, `mlops_worker_cache_misses_total`, `mlops_worker_cache_evictions_total`, `mlops_worker_model_load_seconds`, `mlops_worker_queue_wait_seconds`, `mlops_worker_models_loaded`, `inference_predictions_total`.
- Retirar el antiguo servicio monolítico `serving` de `infra/docker-compose.yml` y cablear `redis`, `gateway`, `worker-sklearn`, `worker-gbdt`, `worker-onnx`.

### Bloque 4 — Auditoría Parquet Particionada (`audit-collector`) + Drift Multi-Modelo + Grafana Parametrizado
- Crear política S3 de mínimos privilegios `infra/scripts/audit-s3-policy.json` (solo bucket `inference-logs`) y actualizar `infra/scripts/init-minio.sh` para aprovisionar `inference-logs` + usuario `AUDIT_S3_ACCESS_KEY`.
- Crear `src/audit_collector/` (`main.py`, `writer.py`, `metrics.py`) + `docker/audit-collector.Dockerfile`:
  - Consume micro-lotes del stream Redis (`stream:inference-audit`) con consumer groups (entrega confiable, sin perder registros) y escribe Parquet particionado (`s3://inference-logs/model_name=<nombre>/dt=YYYY-MM-DD/part-<ts>-<uuid>.parquet`).
  - Expone `/health` y `/metrics` (`mlops_audit_records_written_total`, `mlops_audit_batches_flushed_total`, `mlops_audit_errors_total`).
- Actualizar `monitoring/evidently/drift.py` para leer Parquet particionado por `model_name` desde `inference-logs` (manteniendo soporte para lectura local en tests), leer `drift_features` y umbrales desde `models/catalog.yaml` y publicar métricas etiquetadas por `model_name` y `runtime_group`.
- Actualizar `infra/prometheus/prometheus.yml` (scrapes a `gateway`, `worker-sklearn`, `worker-gbdt`, `worker-onnx`, `audit-collector`, `cadvisor`, `node-exporter`) y `infra/prometheus/alert-rules.yml` (`HighInferenceQueueWait`, `LowModelCacheHitRatio`, `HighGatewayErrorRate`, `SignificantDataDriftDetected` por `model_name`).
- Actualizar `monitoring/dashboards/mlops-observability.json` con variables dinámicas `$runtime_group` y `$model_name`, paneles de cola/caché LRU y vista ejecutiva multi-modelo.

### Bloque 5 — Reemplazo de Prefect por Apache Airflow (Agnóstico)
- Actualizar `infra/scripts/init-postgres.sh` e `infra/.env.example`: reemplazar `PREFECT_DB` por `AIRFLOW_DB=airflow_db` y documentar `AIRFLOW_PORT=8080`, `AIRFLOW_ADMIN_USER`, `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_FERNET_KEY`, `AIRFLOW_EXECUTION_BACKEND=docker`, `AUDIT_S3_*`, `REDIS_*`.
- En `infra/docker-compose.yml`:
  - Remover `prefect-server` y `prefect-worker`.
  - Añadir `docker-proxy` (`tecnativa/docker-socket-proxy` fijado, exponiendo solo API de contenedores/imágenes/redes a `mlops-net`), `airflow-init` (one-shot: `airflow db migrate`, creación de usuario admin y pools `cpu_training_pool` / `gpu_training_pool`), `airflow-webserver` (`127.0.0.1:${AIRFLOW_PORT:-8080}:8080`) y `airflow-scheduler` (`LocalExecutor` sobre `airflow_db`).
  - Construir `docker/airflow.Dockerfile` sobre `apache/airflow:2.10.5-python3.11` añadiendo únicamente `apache-airflow-providers-docker` y `apache-airflow-providers-cncf-kubernetes` fijados (**cero librerías de ML/DL**).
- Remover `pipelines/flows/` y `infra/scripts/start-prefect-worker.sh`, y crear `airflow/dags/`:
  - `airflow/dags/common/runtime_runner.py` (abstracción portable `DockerOperator` ↔ `KubernetesPodOperator` según `AIRFLOW_EXECUTION_BACKEND`).
  - `airflow/dags/dag_model_training.py` (entrena + evalúa/promueve modelos del catálogo en su imagen de `runtime_group`, con `pool="cpu_training_pool"` o `"gpu_training_pool"`).
  - `airflow/dags/dag_drift_monitoring.py` (**Dynamic Task Mapping `.expand()`** ejecutando `monitoring-evidently` por cada modelo activo del catálogo).
  - `airflow/dags/dag_batch_inference.py` (plantilla de inferencia batch en contenedor aislado leyendo/escribiendo Parquet en MinIO/S3/GCS).
- Actualizar `infra/scripts/backup.sh` y `infra/scripts/restore.sh` para respaldar y verificar `airflow_db` (en lugar de `prefect_db`) y el bucket `inference-logs`.

### Bloque 6 — Manifiestos K3s/Kubernetes + KEDA y Matriz CI/CD
- Crear `infra/k8s/multimodel/`:
  - `gateway-deployment.yaml`, `gateway-service.yaml`, `gateway-hpa.yaml`
  - `redis-statefulset.yaml` (o referencia a Redis gestionado)
  - `worker-sklearn-deployment.yaml`, `worker-gbdt-deployment.yaml`, `worker-onnx-deployment.yaml`, `worker-torch-gpu-deployment.yaml`
  - `audit-collector-deployment.yaml`
  - `keda-scaledobjects.yaml` (escala workers según longitud de lista Redis, soportando `minReplicaCount: 0` para grupos de baja demanda).
- Actualizar `infra/docker-compose.gpu.yml` para apuntar a `worker-torch-gpu` y `jupyter`.
- Actualizar `.github/workflows/ci-cd.yml` (manteniendo `ubuntu-24.04` + Node 24) con matriz para validar y publicar en GHCR `mlops-gateway`, `mlops-audit-collector`, `mlops-worker-sklearn`, `mlops-worker-gbdt`, `mlops-worker-onnx` y `mlops-monitoring-evidently` con tags inmutables (`sha-...`, semver).

### Bloque 7 — Pruebas, Scripts de Verificación, Makefile y Documentación
- **Tests unitarios (`tests/unit/`)**:
  - `test_phase5_catalog.py`: validación del catálogo declarativo y protocolos Redis.
  - `test_phase5_lru_cache.py`: hits, misses, orden LRU, evicción con límite `max_models=1`, recarga por cambio de alias `champion`.
  - `test_phase5_airflow_dags.py`: integridad de DAGs, cero ciclos, cero imports de ML en Airflow, abstracción `docker` vs `kubernetes` y pools.
  - `test_phase5_infra.py`: auditoría de seguridad completa (non-root, versiones fijadas sin `:latest`, aislamiento de credenciales, `audit-s3-policy.json`, K8s/KEDA, CI/CD matriz).
  - Actualizar `test_phase2_infra.py`, `test_phase3_infra.py` y `test_phase4_infra.py` para alinearlos limpiamente al stack con Airflow + Gateway/Workers (sin debilitar ninguna aserción de seguridad).
- **Tests de integración (`tests/integration/`)**:
  - `test_phase5_gateway_and_workers.py`: flujo completo Gateway → cola (fake/in-memory Redis) → Worker LRU → respuesta síncrona (`200`), asíncrona (`202` + `GET /v1/jobs/{id}`), `422`, `404`, `503`, `504` timeout, y eventos de auditoría.
- **Verificación E2E real (`infra/scripts/verify-phase5.sh` + actualización de `verify-phase2..4.sh` y `Makefile`)**:
  1. Levanta el stack completo y valida estado `healthy` de todos los servicios (`postgres`, `minio`, `minio-init`, `mlflow`, `redis`, `gateway`, `worker-sklearn`, `worker-gbdt`, `worker-onnx`, `audit-collector`, `docker-proxy`, `airflow-webserver`, `airflow-scheduler`, `prometheus`, `grafana`, `cadvisor`, `node-exporter`).
  2. Dispara `dag_model_training` en **Apache Airflow** para los 3 modelos piloto (`sklearn`, `xgboost`, `onnxruntime`) en contenedores aislados y verifica sus 3 versiones `champion` en MLflow Model Registry.
  3. Envía tráfico real síncrono y asíncrono (`?mode=async`) a los 3 modelos vía **un único Gateway** (`127.0.0.1:8000/v1/models/{name}/predict`), midiendo *cache miss* (< 15 s), *cache hit* (< 1 s), evicción LRU, `422` y `404`.
  4. Verifica escritura Parquet particionada por `model_name` en MinIO (`inference-logs`) y ausencia total de credenciales S3/DB en `gateway` y `worker-*`.
  5. Dispara `dag_drift_monitoring` en Airflow (Dynamic Task Mapping + contenedor `monitoring-evidently`) sobre tráfico con drift y verifica alerta en Prometheus + métricas multi-modelo en Grafana.
  6. Ejecuta `backup.sh` + `restore.sh --verify-drill` (incluyendo `airflow_db` e `inference-logs`) y persistencia tras `docker compose down` + `up -d`.
- **Documentación en español**: actualizar `README.md`, `AGENTS.md`, `docs/setup-guide.md`, `docs/model-integration-guide.md`, `docs/backup-restore.md` y `docs/scaling-guide.md`.

---

## 4. Criterios de Aceptación (Go / No-Go)

- [ ] `ruff check` sin errores y **100% de tests unitarios e integración en verde**.
- [ ] **3 modelos con librerías distintas (`sklearn`, `xgboost`, `onnxruntime`)** entrenados por Airflow en contenedores aislados y servidos simultáneamente detrás del **mismo FastAPI Gateway** cumpliendo latencia **< 15 s en frío y < 1 s en caliente** (muy por debajo del SLA de 30–60 s).
- [ ] **Evicción LRU** verificada en vivo + cero OOM + cero credenciales S3/DB en `gateway` ni `worker-*`.
- [ ] **Airflow** corriendo sin ninguna librería de ML instalada, con abstracción probada para `docker` (local) y `kubernetes` (K3s/GKE/EKS).
- [ ] **Auditoría Parquet particionada** en MinIO (`inference-logs`) + **drift Evidently** en su propio contenedor independiente + **Prometheus/Grafana** parametrizados por `$runtime_group` y `$model_name`.
- [ ] **Backup y simulacro de restauración** (`--verify-drill`) pasando con paridad real sobre `mlflow_db`, `airflow_db` y los 3 buckets de MinIO.
- [ ] **Persistencia completa** tras `docker compose down` y `docker compose up -d`.
