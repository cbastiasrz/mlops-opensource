# Guía de Integración y Despliegue de Nuevos Modelos (Multi-Modelo + Apache Airflow)

Esta guía describe cómo incorporar nuevos modelos a la plataforma MLOps **100% open source** aprovechando el catálogo declarativo (`models/catalog.yaml`), los **Golden Runtimes** aislados (`runtime-ml-sklearn`, `runtime-ml-gbdt`, `runtime-dl-onnx`, `runtime-dl-torch-gpu`), el **FastAPI Gateway** multi-modelo y **Apache Airflow 2.10.5**.

---

## 1. Arquitectura de Integración

```mermaid
flowchart LR
    CAT["models/catalog.yaml"] -.-> GW["FastAPI Gateway (:8000)"]
    CAT -.-> AF["Apache Airflow 2.10.5"]
    CAT -.-> RT["Golden Runtimes (:8001, LRU + Singleflight)"]

    AF -->|"DockerOperator / K8sPodOperator"| TR["Target trainer (DVC + MLflow Registry)"]
    TR -->|"models:/modelo@champion"| MLF["MLflow (--serve-artifacts)"]
    GW -->|"HTTP async / /v1/predict/multi"| RT
    RT -->|"Download L2 + Native Load"| MLF
    RT -->|"Async HTTP batch"| COL["Audit Collector (:8090)"]
    COL -->|"Parquet model_name/dt (features_json)"| MINIO[("MinIO (inference-logs)")]
    AF -->|"Dynamic Task Mapping .expand()"| EV["monitoring-evidently"]
    EV -->|"Push grouping_key"| PGW["Pushgateway (:9091)"]
    PGW --> PROM["Prometheus"] --> GRAF["Grafana ($runtime_group / $model_name)"]
```

### Reglas Obligatorias (`AGENTS.md`)

1. **Aislamiento estricto de credenciales**: `gateway` y `runtime-*` nunca reciben `AWS_*`, `MINIO_*`, `MLFLOW_S3_*`, `DVC_S3_*`, `AUDIT_S3_*` ni `POSTGRES_*`.
2. **Sin dependencias ML en Gateway ni Airflow**: toda dependencia de ML/DL vive exclusivamente en su Golden Runtime (`docker/runtimes/`).
3. **100% Licencias OSI y tags inmutables**: prohibido `:latest` y prohibido introducir software *source-available* (cero Redis).
4. **Esquema Parquet estable**: los eventos de auditoría siempre usan `features_json` para evitar conflictos de esquema PyArrow entre modelos con columnas distintas.

---

## 2. Cómo Agregar un Nuevo Modelo a un Runtime Existente (3 pasos)

Si tu nuevo modelo usa `scikit-learn`, `XGBoost`, `ONNXRuntime` o `PyTorch`:

### Paso 1 — Crear el módulo entrenador CLI en `src/models/`

Sigue el patrón de `src/models/train_logreg.py`, `src/models/train_xgb.py` o `src/models/train_onnx.py`:
- Aceptar `--pull-dvc`, `--prepare-data`, `--promote`, `--registered-model-name`.
- Usar `src.models.training_utils.ensure_training_splits` (que aísla `DVC_S3_*` al subproceso `dvc pull`).
- Registrar el modelo en MLflow Model Registry con firma (`infer_signature`) y trazabilidad (`data_dvc_md5`, `data_sha256`, `git_commit`).
- Invocar `src.models.evaluate.evaluate_and_promote(...)` para asignar los alias `staging` y `champion`.

### Paso 2 — Declarar el modelo en `models/catalog.yaml`

Añade una entrada bajo `models:` en `models/catalog.yaml`:

```yaml
  - model_name: fraud-detector-xgb
    model_alias: champion
    runtime_group: runtime-ml-gbdt
    runtime_url: http://runtime-gbdt:8001
    loader_type: xgboost
    train_image: mlops-runtime-gbdt-trainer:0.5.0
    serve_image: mlops-runtime-gbdt-worker:0.5.0
    train_module: src.models.train_fraud_xgb
    training_pool: cpu_training_pool
    schema_type: tabular_numeric
    timeout_seconds: 15.0
    max_batch_size: 1000
    enabled: true
    owner: risk-team
    description: "Clasificador XGBoost de detección de fraude."
    class_labels:
      0: legit
      1: fraud
    feature_columns:
      - amount
      - tx_velocity_1h
    drift_features:
      - amount
      - tx_velocity_1h
    drift_thresholds:
      stattest_threshold: 0.05
      drift_share_threshold: 0.30
      key_feature_drift_count_threshold: 1
      min_current_rows: 20
```

Con esto automáticamente:
- **Gateway** expone `POST /v1/models/fraud-detector-xgb/predict`, `/predict/batch`, `/reload` y lo habilita en `POST /v1/predict/multi`.
- **Apache Airflow** añade su tarea en `dag_model_training` y lo incluye en el Dynamic Task Mapping de `dag_drift_monitoring`.
- **Audit Collector** crea la partición `s3://inference-logs/model_name=fraud-detector-xgb/dt=YYYY-MM-DD/*.parquet`.
- **Prometheus y Grafana** lo muestran automáticamente en los selectores `$runtime_group` y `$model_name`.

### Paso 3 — Reconstruir, probar y entrenar

```bash
make lint && make test-unit && make test-integration
make build && make up
make airflow-train
```

---

## 3. Cómo Incorporar un Nuevo Golden Runtime (o Modelo desde Repo Externo)

Si un modelo requiere un framework o versión de Python distinta (p. ej. `lightgbm`, `catboost` o `transformers`):

1. **Dockerfile multi-stage non-root** en `docker/runtimes/runtime-<familia>.Dockerfile` con targets `worker` (serving liviano en `:8001`) y `trainer` (entrenamiento + DVC).
2. **Adaptador de carga perezoso** en `src/runtime/loaders.py` que cargue desde el directorio L2 en disco (descargado por `mlflow.artifacts.download_artifacts(...)`).
3. **Servicio en Compose y K8s**: declarar el servicio en `infra/docker-compose.yml` (interno en `mlops-net`, sin puertos publicados al host ni credenciales S3/DB) y añadir su manifiesto en `infra/k8s/multimodel/` + scrape en `infra/prometheus/prometheus.yml`.
4. **CI/CD**: agregar ambos targets (`worker` y `trainer`) a la matriz de `.github/workflows/ci-cd.yml` para publicación con tags inmutables en GHCR.
5. **Modelos entrenados en repositorios externos**: pueden registrar sus artefactos directamente vía HTTP contra `MLFLOW_TRACKING_URI` (`--serve-artifacts`, sin credenciales MinIO) asignando el alias `@champion` y registrándose en `models/catalog.yaml` apuntando al runtime compatible.

---

## 4. Contratos HTTP del FastAPI Gateway

| Endpoint | Uso | Códigos esperados |
| --- | --- | --- |
| `GET /v1/models` | Lista modelos habilitados del catálogo | `200` |
| `POST /v1/models/{model_name}/predict` | Inferencia individual (acepta nombres canónicos o `snake_case`) | `200`, `404`, `422`, `503`, `504` |
| `POST /v1/models/{model_name}/predict/batch` | Inferencia por lotes (`<= max_batch_size`) | `200`, `404`, `422`, `503`, `504` |
| `POST /v1/predict/multi` | Fan-out paralelo multi-modelo (`{"models": [...], "features": {...}}` o `{"requests": [...]}`) | `200` (todos ok), `207` (éxito parcial), `404`/`422`/`503`/`504` |
| `POST /v1/models/{model_name}/reload` | Invalida/recarga el alias `@champion` en el runtime propietario | `200`, `404`, `503` |
| `GET /health` / `GET /health/live` / `GET /metrics` | Salud agregada, liveness y métricas Prometheus | `200` / `503` |

---

## 5. Checklist de Incorporación de Nuevo Modelo

- [ ] Dependencias fijadas con `==`, imágenes base fijadas (cero `:latest`) y contenedores non-root.
- [ ] Entrada validada en `models/catalog.yaml` (`test_phase5_catalog.py` en verde).
- [ ] Cero credenciales S3/DB en `gateway` y `runtime-*`.
- [ ] Entrenamiento reproducible con trazabilidad DVC y promoción vía compuerta de calidad (`evaluate_and_promote`).
- [ ] Monitoreo de drift activo vía `dag_drift_monitoring` → MLflow + Pushgateway → alerta `SignificantDataDriftDetected`.
