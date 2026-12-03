# Guía Visual de Tecnologías y Flujos para Integrar un Repositorio de Modelos

Esta guía explica **con esquemas y diagramas paso a paso**:
1. **Cómo se conectan todas las tecnologías del proyecto** (y qué hace cada una en lenguaje simple).
2. **Qué pasa por dentro** cuando entrenas un modelo, haces una predicción o mides *data drift*.
3. **Qué flujo seguir para integrar otro repositorio que ya tiene modelos** dentro de esta plataforma.

---

## Parte 1: Mapa general de la plataforma

Antes de ver cada herramienta por separado, este esquema muestra **las 4 capas del sistema** y cómo hablan entre sí dentro de la red privada `mlops-net`:

```mermaid
flowchart TB
    USER["Usuario / Aplicación externa"]

    subgraph CAPA_SERVING["1. Capa de Serving (Predicciones en vivo)"]
        GW["FastAPI Gateway (:8000)\nValida JSON y enruta"]
        R1["runtime-sklearn (:8001)\nCaché LRU L1/L2"]
        R2["runtime-gbdt (:8001)\nCaché LRU L1/L2"]
        R3["runtime-onnx (:8001)\nCaché LRU L1/L2"]
        CAT["models/catalog.yaml\n(Catálogo de modelos)"]
        CAT -.-> GW
        CAT -.-> R1 & R2 & R3
        GW --> R1 & R2 & R3
    end

    subgraph CAPA_DATOS["2. Capa de Datos y Registro"]
        MLF["MLflow (:5000)\nTracking + Registry\n(--serve-artifacts)"]
        PG[("PostgreSQL 16\nmlflow_db + airflow_db")]
        MINIO[("MinIO S3\nmlflow-artifacts\ndvc-storage\ninference-logs")]
        MLF --> PG
        MLF --> MINIO
    end

    subgraph CAPA_ORQ["3. Capa de Orquestación (Automática)"]
        AF["Apache Airflow 2.10 (:8080)\nSin librerías de ML"]
        TR["Contenedores trainer\n(efímeros: DVC + Entrenamiento)"]
        EV["monitoring-evidently\n(efímero: Drift)"]
        AF -->|"Docker / K8s"| TR
        AF -->|"Docker / K8s"| EV
    end

    subgraph CAPA_OBS["4. Capa de Auditoría y Observabilidad"]
        COL["Audit Collector (:8090)\nEscribe Parquet"]
        PGW["Pushgateway (:9091)\nRecibe métricas de jobs"]
        PROM["Prometheus (:9090)\nGuarda métricas y reglas"]
        GRAF["Grafana (:3000)\nDashboards visuales"]
        COL --> MINIO
        PGW --> PROM
        PROM --> GRAF
    end

    USER -->|"HTTP POST /v1/models/.../predict"| GW
    R1 & R2 & R3 -->|"Descarga modelo por HTTP"| MLF
    R1 & R2 & R3 -.->|"Envía predicción en 2.º plano"| COL
    TR -->|"Lee dataset DVC"| MINIO
    TR -->|"Registra modelo @champion"| MLF
    EV -->|"Lee referencia DVC + logs Parquet"| MINIO
    EV -->|"Sube reporte HTML/JSON"| MLF
    EV -->|"Empuja métricas drift"| PGW
    PROM -->|"Recolecta /metrics"| GW & R1 & R2 & R3 & COL
```

---

## Parte 2: Cada tecnología explicada en simple

### 1. Contenedores y despliegue

| Tecnología | ¿Qué es? | ¿Para qué se usa aquí? | Dónde vive en el repo |
| --- | --- | --- | --- |
| **Docker** | Empaqueta código + versión exacta de Python y librerías en una "caja" portable. | Cada servicio corre aislado, sin usuario `root` (`appuser` o `airflow`) y con versiones exactas (cero `:latest`). | [`docker/`](../docker/) y [`docker/runtimes/`](../docker/runtimes/) |
| **Docker Compose** | Archivo YAML que levanta y conecta todos los contenedores a la vez. | Crea la red privada `mlops-net`, fija límites de RAM/CPU y separa perfiles opcionales (`jobs`, `experimentation`, `gpu`). | [`infra/docker-compose.yml`](../infra/docker-compose.yml) y [`infra/docker-compose.gpu.yml`](../infra/docker-compose.gpu.yml) |
| **Kubernetes / K3s + HPA** | Orquestador de contenedores para producción con autoescalado automático. | Permite escalar réplicas del Gateway y Runtimes cuando sube la CPU o el tráfico. | [`infra/k8s/multimodel/`](../infra/k8s/multimodel/) |

### 2. Datos y almacenamiento

| Tecnología | ¿Qué es? | ¿Para qué se usa aquí? | Dónde vive en el repo |
| --- | --- | --- | --- |
| **PostgreSQL 16** | Base de datos relacional (tablas SQL). | Guarda metadatos en dos bases separadas: `mlflow_db` (experimentos/modelos) y `airflow_db` (DAGs/conexiones). | [`infra/scripts/init-postgres.sh`](../infra/scripts/init-postgres.sh) |
| **MinIO** | Almacenamiento de archivos tipo AWS S3 en tu servidor. | Guarda archivos pesados en 3 *buckets* aislados: `mlflow-artifacts`, `dvc-storage` e `inference-logs`. | [`infra/scripts/init-minio.sh`](../infra/scripts/init-minio.sh) |
| **DVC** | "Git para datasets pesados". | Git guarda solo un puntero liviano (`.dvc`) y DVC sube/baja los `.csv` reales desde MinIO (`make dvc-push` / `make dvc-pull`). | [`.dvc/config`](../.dvc/config), [`dvc.yaml`](../dvc.yaml) |
| **Parquet + PyArrow** | Formato columnar comprimido ideal para analítica. | `audit-collector` escribe todas las predicciones en `model_name=.../dt=YYYY-MM-DD/*.parquet` usando `features_json` para evitar choques de columnas entre modelos. | [`src/audit_collector/writer.py`](../src/audit_collector/writer.py) |

### 3. Ciclo de vida del modelo y orquestación

| Tecnología | ¿Qué es? | ¿Para qué se usa aquí? | Dónde vive en el repo |
| --- | --- | --- | --- |
| **MLflow** | Bitácora de experimentos y registro de versiones de modelos (*Model Registry*). | Guarda parámetros, métricas y archivos del modelo, y asigna alias (`staging`, `champion`). Con `--serve-artifacts` actúa como **proxy HTTP** hacia MinIO. | [`docker/mlflow.Dockerfile`](../docker/mlflow.Dockerfile), [`src/models/evaluate.py`](../src/models/evaluate.py) |
| **Apache Airflow 2.10.5** | Programador de tareas automáticas (*DAGs*). | Lanza contenedores aislados de entrenamiento (`dag_model_training`) y drift (`dag_drift_monitoring`) sin instalar librerías de ML dentro de Airflow. | [`airflow/dags/`](../airflow/dags/), [`docker/airflow.Dockerfile`](../docker/airflow.Dockerfile) |
| **JupyterLab** *(opcional)* | Notebooks interactivos en el navegador. | Experimentación rápida conectada a MLflow por HTTP sin claves S3 (bajo `--profile experimentation`). | [`notebooks/`](../notebooks/) |

### 4. Serving multi-modelo, observabilidad y CI/CD

| Tecnología | ¿Qué es? | ¿Para qué se usa aquí? | Dónde vive en el repo |
| --- | --- | --- | --- |
| **FastAPI + Pydantic v2 + httpx** | API web Python rápida + validación estricta de JSON + cliente HTTP paralelo. | Construye el **Gateway (`:8000`)**, que valida contra `models/catalog.yaml` y enruta en paralelo (`/v1/predict/multi`) sin depender de librerías ML. | [`src/gateway/`](../src/gateway/), [`src/common/`](../src/common/) |
| **Golden Runtimes** | Motores especializados (`sklearn`, `xgboost`, `onnxruntime`, plantilla `torch-gpu`). | Separan `worker` (serving liviano) de `trainer` (entrenamiento + DVC). Usan caché LRU (L1 RAM + L2 disco) y *singleflight* (1 sola descarga concurrente por modelo). | [`src/runtime/`](../src/runtime/), [`docker/runtimes/`](../docker/runtimes/) |
| **Evidently AI** | Detector estadístico de *data drift* y calidad de datos. | Corre aislado en `monitoring-evidently`, compara entrenamiento vs. Parquet real, sube reportes a MLflow y envía alertas. | [`monitoring/evidently/`](../monitoring/evidently/) |
| **Prometheus + Pushgateway + Grafana** | Recolección de métricas, buzón para jobs efímeros y dashboards visuales. | Muestran latencia, errores, caché LRU, drift y CPU/RAM (`cAdvisor` y `Node Exporter`). | [`infra/prometheus/`](../infra/prometheus/), [`infra/grafana/`](../infra/grafana/) |
| **GitHub Actions + GHCR + Ruff** | Automatización CI/CD, registro de imágenes Docker y linter Python. | Ejecuta `ruff`, tests unitarios/integración y publica las **10 imágenes CPU** con tags inmutables (sin `:latest`). | [`.github/workflows/ci-cd.yml`](../.github/workflows/ci-cd.yml) |

---

## Parte 3: Los 4 flujos internos clave (en diagramas)

### Flujo 1: ¿Qué pasa cuando un cliente pide una predicción?

```mermaid
sequenceDiagram
    autonumber
    actor Cliente
    participant GW as FastAPI Gateway (:8000)
    participant RT as Golden Runtime (:8001)
    participant MLF as MLflow (:5000)
    participant COL as Audit Collector (:8090)
    participant S3 as MinIO (inference-logs)

    Cliente->>GW: POST /v1/models/breast-cancer-xgb/predict (JSON)
    GW->>GW: Valida modelo y columnas contra models/catalog.yaml
    Note right of GW: Modelo no existe -> 404 | Features invalidas -> 422
    GW->>RT: POST /internal/predict (features limpias)
    alt Modelo ya está en caché L1 (RAM)
        RT->>RT: Cache HIT (< 10 ms)
    else Modelo en frío (Cache MISS)
        RT->>MLF: Descarga models:/breast-cancer-xgb@champion (singleflight)
        MLF-->>RT: Artefactos del modelo -> guarda en caché L2 (disco) y L1 (RAM)
    end
    RT->>RT: Ejecuta inferencia nativa
    RT-->>GW: Respuesta JSON (prediction, probability, latency_ms)
    GW-->>Cliente: HTTP 200 OK
    RT--)COL: Envío asíncrono en segundo plano (cola en memoria, no bloquea)
    COL->>S3: Escribe lote Parquet (model_name=.../dt=YYYY-MM-DD/*.parquet)
```

### Flujo 2: ¿Cómo entrena y promueve modelos Apache Airflow?

```mermaid
flowchart LR
    TRIG["make airflow-train\n(o disparo en UI)"] --> DAG["Airflow: dag_model_training\nLee models/catalog.yaml"]
    DAG -->|"Lanza contenedor trainer\n(pool: cpu_training_pool)"| PULL["1. dvc pull\nDescarga dataset desde MinIO"]
    PULL --> PREP["2. prepare.py\nValida esquema, limpia y separa\ntrain.csv / test.csv"]
    PREP --> TRAIN["3. Entrena modelo\n(RF / LogReg / XGB / ONNX)"]
    TRAIN --> LOG["4. Registra en MLflow\nMétricas + Firma + DVC MD5 + Git SHA"]
    LOG --> GATE{"5. Compuerta de calidad\n(evaluate.py)\n¿Supera umbrales?"}
    GATE -->|"No"| REJ["Rechazado\n(alias @champion intacto)"]
    GATE -->|"Sí"| STG["Asigna alias @staging"]
    STG --> CMP{"¿Supera al @champion\nactual en roc_auc?"}
    CMP -->|"No"| KEEP["Conserva @champion anterior\n(protege contra regresiones)"]
    CMP -->|"Sí"| CHAMP["Promueve a @champion\n(los Runtimes lo recargan)"]
```

### Flujo 3: ¿Cómo se detecta el *Data Drift*?

```mermaid
flowchart LR
    CRON["Cron cada 6 h\n(o make airflow-drift)"] --> DAG["Airflow: dag_drift_monitoring\n(.expand() por cada modelo)"]
    DAG --> EV["Contenedor monitoring-evidently"]
    DVC[("MinIO: dvc-storage\nDatos de entrenamiento")] -->|"Credenciales DVC_S3_*"| EV
    AUD[("MinIO: inference-logs\nParquet de predicciones")] -->|"Credenciales AUDIT_S3_*"| EV
    EV --> CHECK{"¿Hay >= min_current_rows\ny drift significativo?"}
    CHECK -->|"Siempre"| MLF["Guarda reporte HTML/JSON\nen MLflow"]
    CHECK -->|"Siempre"| PGW["Push a Pushgateway\n(model_name, runtime_group)"]
    PGW --> PROM["Prometheus\nRegla SignificantDataDriftDetected"] --> GRAF["Grafana"]
    CHECK -->|"Si hay drift"| WH["Alerta en alerts.jsonl\n+ Webhook (Slack/HTTP)"]
```

### Flujo 4: Esquema de seguridad — ¿Quién tiene acceso a qué credenciales?

Una regla central del proyecto es el **aislamiento de secretos**. Cada servicio recibe solo las llaves mínimas que necesita:

```mermaid
flowchart LR
    subgraph SIN_CLAVES["CERO credenciales S3 ni PostgreSQL"]
        JUP["JupyterLab"]
        GW["FastAPI Gateway"]
        RT["Golden Runtimes (worker)"]
    end

    subgraph CLAVES_MINIMAS["Credenciales de mínimos privilegios"]
        MLF["MLflow\n(solo MLFLOW_S3_*)"]
        TR["Trainers efímeros\n(solo DVC_S3_* vía Jinja/Secret)"]
        COL["Audit Collector\n(solo AUDIT_S3_*)"]
        EV["monitoring-evidently\n(DVC_S3_* y AUDIT_S3_* aisladas)"]
    end

    B1[("Bucket: mlflow-artifacts")]
    B2[("Bucket: dvc-storage")]
    B3[("Bucket: inference-logs")]

    JUP & GW & RT -->|"Solo HTTP"| MLF
    MLF --> B1
    TR --> B2
    COL --> B3
    EV --> B2 & B3
```

---

## Parte 4: Cómo integrar un repositorio externo que tiene modelos

Imagina que tienes otro repositorio (`mi-repo-modelos/`) con notebooks o scripts Python que entrenan modelos y quieres traerlos a esta plataforma.

### Árbol de decisión: ¿qué flujo necesito?

```mermaid
flowchart TD
    START["Tengo un repo externo\ncon modelos de ML"] --> Q1{"¿Es clasificación tabular numérica\nen sklearn, XGBoost u ONNX?"}
    Q1 -->|"No (LightGBM, PyTorch,\nregresión, texto o imágenes)"| Q2{"¿Puedo exportarlo a ONNX\ncomo clasificación tabular?"}
    Q2 -->|"Sí"| Q3
    Q2 -->|"No"| FC["Usar FLUJO C\nExtender Runtime y/o esquema"]
    Q1 -->|"Sí"| Q3{"¿Quiero seguir entrenando en\nmi repo externo o automatizar\nel entrenamiento en Airflow?"}
    Q3 -->|"Entrenar en mi repo externo\ny solo servir/monitorear aquí"| FA["Usar FLUJO A\nRegistro HTTP en MLflow\n+ models/catalog.yaml"]
    Q3 -->|"Automatizar todo aquí\n(DVC + Airflow + Promoción)"| FB["Usar FLUJO B\nMigración completa\na src/models/ + DVC + Catálogo"]
```

---

### Flujo A: Entrenar en tu repo externo y servir/monitorear aquí (el más rápido)

```mermaid
flowchart LR
    S1["Paso 1\nEmpaquetar scaler +\nmodelo en Pipeline/ONNX"] --> S2["Paso 2\nEjecutar mlflow.log_model()\n+ alias @champion por HTTP"]
    S2 --> S3["Paso 3\nAgregar entrada en\nmodels/catalog.yaml"]
    S3 --> S4["Paso 4\nmake test-unit\nmake build && make up"]
    S4 --> S5["Paso 5\nProbar POST /v1/models/\n{nombre}/predict"]
```

#### Paso 1: Prepara el modelo en tu repo externo
- Mete el preprocesamiento **adentro** del modelo (`sklearn.pipeline.Pipeline` o nodos `Sub`/`Div` en ONNX).
- Usa versiones compatibles con el runtime destino (`scikit-learn==1.6.1`, `xgboost==2.1.4`, `onnxruntime==1.20.1`).

#### Paso 2: Registra el modelo en MLflow desde tu repo externo (sin claves de MinIO)
```python
import mlflow
import mlflow.sklearn  # o mlflow.xgboost / mlflow.onnx
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "mi-modelo-riesgo"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("mi-repo-externo")

with mlflow.start_run(run_name="entrenamiento-v1"):
    mlflow.log_params({"modelo": "RandomForest", "source_repo": "mi-repo-modelos"})
    mlflow.log_metrics({"accuracy": 0.94, "f1_macro": 0.93, "roc_auc": 0.97})

    signature = infer_signature(X_train, model.predict(X_train))
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=X_train.iloc[:5],
        registered_model_name=MODEL_NAME,
    )

client = MlflowClient(tracking_uri=TRACKING_URI)
client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    str(model_info.registered_model_version),
)
```

#### Paso 3: Declara el modelo en [`models/catalog.yaml`](../models/catalog.yaml)
*(Hereda automáticamente `defaults`, así que solo declaras lo propio de tu modelo)*:

```yaml
  - model_name: mi-modelo-riesgo
    runtime_group: runtime-ml-sklearn        # o runtime-ml-gbdt / runtime-dl-onnx
    runtime_url: http://runtime-sklearn:8001 # o http://runtime-gbdt:8001 / http://runtime-onnx:8001
    loader_type: sklearn                     # o xgboost / onnxruntime
    train_image: mlops-runtime-sklearn-trainer:0.5.0
    serve_image: mlops-runtime-sklearn-worker:0.5.0
    train_module: src.models.train
    owner: mi-equipo
    description: "Modelo entrenado en mi-repo-modelos y servido en la plataforma."
    class_labels:
      0: bajo_riesgo
      1: alto_riesgo
    feature_columns:
      - ingreso_mensual
      - antiguedad_meses
      - deuda_actual
    drift_features:
      - ingreso_mensual
      - deuda_actual
```

#### Paso 4: Reconstruir y probar
```bash
make test-unit
make build && make up
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS -X POST http://127.0.0.1:8000/v1/models/mi-modelo-riesgo/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"ingreso_mensual": 2500.0, "antiguedad_meses": 18, "deuda_actual": 400.0}}'
```

> **Tip**: cuando publiques una nueva versión en MLflow y muevas el alias `@champion`, el runtime la toma sola tras 30 s o al instante con `POST /v1/models/mi-modelo-riesgo/reload`.

---

### Flujo B: Integración completa (DVC + Airflow + Promoción + Drift)

```mermaid
flowchart LR
    B1["1. Dataset en data/raw/\ndvc add + make dvc-push"] --> B2["2. Script CLI en\nsrc/models/train_{nombre}.py"]
    B2 --> B3["3. Copiar .dvc en\ntrainer + evidently Dockerfiles"]
    B3 --> B4["4. Registrar modelo en\nmodels/catalog.yaml"]
    B4 --> B5["5. make lint && test\nmake build && make up"]
    B5 --> B6["6. make airflow-train\nmake airflow-drift"]
```

1. **Versiona el dataset con DVC**:
   ```bash
   cp /ruta/a/mi-repo-modelos/dataset.csv data/raw/mi_dataset.csv
   dvc add data/raw/mi_dataset.csv
   make dvc-push
   ```
   *(Confirma con `git status` que solo se versiona `data/raw/mi_dataset.csv.dvc`, nunca el `.csv`.)*
2. **Crea `src/models/train_<nombre>.py`** tomando como plantilla [`src/models/train_logreg.py`](../src/models/train_logreg.py) o [`src/models/train_xgb.py`](../src/models/train_xgb.py):
   - Acepta `--pull-dvc`, `--prepare-data`, `--promote`, `--registered-model-name`, `--raw-path` y `--processed-dir`.
   - Usa `ensure_training_splits(...)` de [`src/models/training_utils.py`](../src/models/training_utils.py).
   - Llama a `evaluate_and_promote(...)` de [`src/models/evaluate.py`](../src/models/evaluate.py) (pasa `thresholds={...}` propios si tu modelo no usa los umbrales de Breast Cancer).
3. **Empaqueta el puntero `.dvc` en los Dockerfiles efímeros**: añade `COPY --chown=appuser:appuser data/raw/mi_dataset.csv.dvc /app/data/raw/` en el target `trainer` de tu runtime y en [`docker/runtimes/monitoring-evidently.Dockerfile`](../docker/runtimes/monitoring-evidently.Dockerfile). Si usas un dataset distinto al piloto para drift, pásalo en `--raw-path` dentro de [`airflow/dags/dag_drift_monitoring.py`](../airflow/dags/dag_drift_monitoring.py).
4. **Registra el modelo en [`models/catalog.yaml`](../models/catalog.yaml)** apuntando `train_module: src.models.train_<nombre>`.
5. **Valida, construye y ejecuta**:
   ```bash
   make lint && make test-unit && make test-integration
   make build && make up
   make airflow-train
   make airflow-drift
   ```

---

### Flujo C: Agregar un framework nuevo o un tipo de dato distinto

Este esquema muestra **exactamente qué archivos tocar** según lo que necesite tu repo externo:

```mermaid
flowchart TD
    NEED["Necesito algo no cubierto\npor los 3 runtimes CPU actuales"] --> TYPE{"¿Qué cambia?"}

    TYPE -->|"Solo framework nuevo\n(ej. LightGBM, CatBoost, PyTorch)"| FW1["1. docker/runtimes/runtime-{familia}.Dockerfile\n(targets worker + trainer, non-root, ==)"]
    FW1 --> FW2["2. src/common/catalog.py\n(agregar RuntimeGroup y LoaderType)"]
    FW2 --> FW3["3. src/runtime/loaders.py\n(agregar adaptador con import perezoso)"]
    FW3 --> FW4["4. infra/docker-compose.yml + prometheus.yml\n+ infra/k8s/multimodel/ + .github/workflows/ci-cd.yml"]

    TYPE -->|"También cambia el tipo de dato\n(regresión, categóricas, texto, imágenes)"| DT1["1. src/common/catalog.py\n(extender SchemaType y validación)"]
    DT1 --> DT2["2. src/common/preprocessing.py\ny src/common/contracts.py"]
    DT2 --> DT3["3. src/models/evaluate.py\n(métricas acordes, ej. RMSE/R2)"]
    DT3 --> FW4
```

---

## Parte 5: Errores frecuentes al integrar un repo externo

| Síntoma | Causa más probable | Solución rápida |
| --- | --- | --- |
| **HTTP `422`** al llamar `/predict` | Los nombres o tipos de columnas no coinciden con `feature_columns` en `catalog.yaml` (o enviaste `null`, `NaN`, texto o booleanos). | Consulta `GET /v1/models` y revisa `catalog.yaml` (acepta nombres exactos o `snake_case`). |
| **HTTP `503`** en la primera llamada | El modelo figura en `catalog.yaml`, pero no tiene alias `@champion` en MLflow o el nombre no coincide exactamente. | Abre MLflow en `http://127.0.0.1:5000` y comprueba el nombre exacto y el alias `champion`. |
| **Predicciones distintas a tu notebook** | El `StandardScaler` o preprocesamiento quedó fuera del modelo guardado. | Empaqueta todo en un `Pipeline` (`sklearn`) o dentro del grafo `.onnx`. |
| **Error de permisos S3 en tu repo externo** | Intentaste configurar claves de MinIO en lugar de usar el proxy de MLflow. | Quita `AWS_*` / `MINIO_*` de tu cliente y usa solo `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. |
| **El modelo bueno no sube a `@champion`** | Los umbrales por defecto de `evaluate.py` (`0.90 / 0.88 / 0.92`) son demasiado exigentes para tu dataset. | Pasa tus propios `thresholds={...}` en `evaluate_and_promote(...)`. |
| **Falla `dvc pull` dentro de Airflow** | Faltó subir los datos a MinIO o copiar el nuevo `.dvc` al Dockerfile del `trainer`. | Ejecuta `make dvc-push`, revisa el `COPY` en el Dockerfile y corre `make build`. |
