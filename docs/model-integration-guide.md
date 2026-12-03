# Guía para Integrar y Servir Nuevos Modelos

Esta guía explica cómo funciona el flujo multi-modelo de la plataforma y cómo sumar un modelo nuevo (propio o entrenado en otro repositorio) sin romper el aislamiento ni mezclar dependencias.

---

## 1. ¿Cómo funciona la plataforma por dentro?

En lugar de meter todas las librerías de Machine Learning en un solo contenedor gigante, la plataforma separa tres piezas:

1. **`models/catalog.yaml` (el catálogo)**: un único archivo YAML donde declaras qué modelos existen, qué columnas esperan, qué motor los ejecuta y sus umbrales de drift.
2. **FastAPI Gateway (`:8000`)**: es la puerta de entrada. No tiene librerías de ML ni claves de S3; solo valida que el JSON de entrada esté bien formado y reenvía la consulta al motor correspondiente.
3. **Golden Runtimes (`:8001` internos)**: contenedores especializados por tecnología (`runtime-ml-sklearn`, `runtime-ml-gbdt`, `runtime-dl-onnx` y plantilla `runtime-dl-torch-gpu`). Cada runtime descarga sus modelos bajo demanda desde MLflow usando una **caché LRU de 2 niveles** (RAM + disco local) y guarda las predicciones en segundo plano enviándolas al **Audit Collector** (Parquet en MinIO).

```mermaid
flowchart LR
    CAT["models/catalog.yaml"] -.-> GW["FastAPI Gateway (:8000)"]
    CAT -.-> AF["Apache Airflow"]
    CAT -.-> RT["Golden Runtimes (:8001)"]

    AF -->|"Entrena en contenedor aislado"| TR["Target trainer (DVC + MLflow)"]
    TR -->|"Registra alias @champion"| MLF["MLflow (--serve-artifacts)"]
    GW -->|"HTTP async"| RT
    RT -->|"Descarga modelo (sin claves S3)"| MLF
    RT -->|"Auditoría async"| COL["Audit Collector (:8090)"]
    COL -->|"Parquet particionado"| MINIO[("MinIO (inference-logs)")]
    AF -->|"Drift por modelo"| EV["monitoring-evidently"]
    EV --> PGW["Pushgateway"] --> PROM["Prometheus"] --> GRAF["Grafana"]
```

### Alcance actual (léelo antes de integrar)
- **Tipo de modelos soportado hoy**: clasificación tabular con features numéricas (`schema_type: tabular_numeric`, al menos 2 clases en `class_labels`). Regresión, texto, imágenes o columnas categóricas requieren extender `src/common/preprocessing.py` y `src/common/catalog.py`.
- **Recarga del catálogo**: `models/catalog.yaml` se empaqueta dentro de las imágenes Docker, por lo que al añadir un modelo nuevo debes ejecutar `make build && make up`.
- **Inferencia batch**: el DAG `airflow/dags/dag_batch_inference.py` es actualmente una plantilla de punto de partida (solo imprime variables); si necesitas inferencia batch real sobre Parquet en S3, usa una imagen con `pyarrow` y `boto3`.

---

## 2. Cómo agregar un modelo usando un Runtime existente (3 pasos)

Si tu modelo usa **scikit-learn**, **XGBoost** u **ONNXRuntime**, no necesitas crear un nuevo Dockerfile.

### Paso 1: Crear el script entrenador en `src/models/`

Toma como referencia [`src/models/train_logreg.py`](../src/models/train_logreg.py), [`src/models/train_xgb.py`](../src/models/train_xgb.py) o [`src/models/train_onnx.py`](../src/models/train_onnx.py). Tu script debe:
1. Aceptar los flags estándar que usa Airflow: `--pull-dvc`, `--prepare-data`, `--promote` y `--registered-model-name`.
2. Descargar y preparar datos con `src.models.training_utils.ensure_training_splits` (si usas un dataset nuevo en `data/raw/`, recuerda versionarlo con DVC y copiar su puntero `.dvc` en el Dockerfile del `trainer` y en `monitoring-evidently.Dockerfile`).
3. Registrar el modelo en MLflow con firma (`infer_signature`) y trazabilidad (`data_dvc_md5`, `data_sha256`, `git_commit`).
4. Llamar a `src.models.evaluate.evaluate_and_promote(...)` para evaluar umbrales de calidad y mover el alias `@champion` solo si el nuevo modelo mejora al vigente.

### Paso 2: Registrar el modelo en `models/catalog.yaml`

Añade una entrada bajo `models:`. No hace falta repetir todos los valores comunes porque **`load_catalog()` hereda automáticamente el bloque `defaults`** (incluyendo overrides parciales dentro de `drift_thresholds`):

```yaml
  - model_name: fraud-detector-xgb
    runtime_group: runtime-ml-gbdt
    runtime_url: http://runtime-gbdt:8001
    loader_type: xgboost
    train_image: mlops-runtime-gbdt-trainer:0.5.0
    serve_image: mlops-runtime-gbdt-worker:0.5.0
    train_module: src.models.train_fraud_xgb
    owner: risk-team
    description: "Clasificador XGBoost para detección de fraude."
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
      key_feature_drift_count_threshold: 1
```

Con solo declarar ese bloque en `models/catalog.yaml`, automáticamente obtienes:
- Endpoints en el Gateway (`/v1/models/fraud-detector-xgb/predict`, `/predict/batch`, `/reload` y soporte en `/v1/predict/multi`).
- Tarea de entrenamiento en `dag_model_training` y chequeo automático de drift en `dag_drift_monitoring` dentro de Airflow.
- Partición propia en MinIO (`s3://inference-logs/model_name=fraud-detector-xgb/dt=YYYY-MM-DD/*.parquet`).
- Filtros automáticos en Grafana (`$runtime_group` y `$model_name`).

### Paso 3: Validar, reconstruir y entrenar

```bash
make lint && make test-unit && make test-integration
make build && make up
make airflow-train
```

---

## 3. Cómo usar la API del Gateway (ejemplos prácticos)

### Listar modelos disponibles
```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

### Predicción individual (`POST /v1/models/{model_name}/predict`)
Acepta nombres de columnas exactos o en `snake_case` (por ejemplo `"mean radius"` o `"mean_radius"`):
```bash
curl -fsS -X POST http://127.0.0.1:8000/v1/models/breast-cancer-xgb/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"mean_radius": 13.54, "...": 0.0}}'
```

### Predicción en paralelo sobre varios modelos (`POST /v1/predict/multi`)
Útil para comparar modelos o ejecutar un ensamble en una sola llamada HTTP (devuelve `200` si todos responden, `207 Multi-Status` si alguno falla y el resto acierta):
```bash
curl -fsS -X POST http://127.0.0.1:8000/v1/predict/multi \
  -H "Content-Type: application/json" \
  -d '{
    "models": ["breast-cancer-classifier", "breast-cancer-xgb", "breast-cancer-mlp-onnx"],
    "features": {"mean radius": 13.54, "...": 0.0}
  }'
```

### Forzar recarga del alias `@champion` (`POST /v1/models/{model_name}/reload`)
Los runtimes refrescan el alias automáticamente cada 30 s (`ALIAS_REFRESH_TTL_SECONDS`), pero puedes forzar una recarga inmediata tras promover un modelo:
```bash
curl -fsS -X POST http://127.0.0.1:8000/v1/models/breast-cancer-xgb/reload
```

### Tabla resumen de endpoints

| Endpoint | Uso | Respuestas HTTP típicas |
| --- | --- | --- |
| `GET /v1/models` | Lista modelos habilitados | `200` |
| `POST /v1/models/{model_name}/predict` | Predicción individual | `200`, `404`, `422`, `503`, `504` |
| `POST /v1/models/{model_name}/predict/batch` | Predicción por lote (`<= max_batch_size`) | `200`, `404`, `422`, `503`, `504` |
| `POST /v1/predict/multi` | Fan-out paralelo multi-modelo | `200`, `207`, `404`, `422`, `503`, `504` |
| `POST /v1/models/{model_name}/reload` | Recarga inmediata del alias `@champion` | `200`, `404`, `503` |
| `GET /health` / `/health/live` / `/metrics` | Salud de runtimes, liveness y métricas Prometheus | `200` / `503` |

---

## 4. Integrar modelos desde un repositorio externo o añadir un nuevo Runtime

### Caso A: El modelo ya se entrena en otro repositorio
Si tu framework ya es compatible con uno de los runtimes (`sklearn`, `xgboost`, `onnxruntime`):
1. Desde tu repositorio externo, apunta `MLFLOW_TRACKING_URI` al servidor de MLflow (no necesitas credenciales de MinIO gracias a `--serve-artifacts`).
2. Registra el modelo en MLflow Model Registry y asígnale el alias `@champion`.
3. Agrégalo a `models/catalog.yaml` y reinicia Gateway y Runtime (`make build && make up`).

### Caso B: Necesitas un framework nuevo (ej. LightGBM, CatBoost o Hugging Face)
1. Crea un Dockerfile *multi-stage* *non-root* en `docker/runtimes/runtime-<familia>.Dockerfile` separando target `worker` (inferencia liviana en `:8001`) y target `trainer` (entrenamiento + DVC), con todas las dependencias fijadas con `==`.
2. Añade su adaptador de carga perezoso en [`src/runtime/loaders.py`](../src/runtime/loaders.py).
3. Declara el nuevo servicio en `infra/docker-compose.yml` (interno en `mlops-net`, sin `ports:`, sin credenciales S3/DB), añade su *scrape* en `infra/prometheus/prometheus.yml`, su manifiesto en `infra/k8s/multimodel/` y agrégalo a la matriz de `.github/workflows/ci-cd.yml`.

---

## 5. Checklist antes de pasar a producción

- [ ] Todas las dependencias fijadas con `==` y cero etiquetas `:latest`.
- [ ] Entrada validada en `models/catalog.yaml` (`make test-unit` en verde).
- [ ] Cero credenciales S3/DB en `gateway` ni en ningún `runtime-*`.
- [ ] Entrenamiento reproducible con trazabilidad DVC y promoción mediante `evaluate_and_promote`.
- [ ] Monitoreo de drift verificado con `make airflow-drift` y visible en Grafana.
