# Guía de Integración y Despliegue de Nuevos Modelos

Esta guía describe la arquitectura, los contratos técnicos y el procedimiento paso a paso para integrar, registrar, desplegar y monitorear nuevos modelos de Machine Learning sobre esta plataforma MLOps open source (`mlops-opensource`), tanto desde **repositorios externos desacoplados** como **directamente dentro de este repositorio**.

---

## 1. Visión General y Contrato de la Plataforma

La plataforma centraliza el ciclo de vida completo de los modelos detrás de APIs estándar sobre la red Docker aislada `mlops-net` (o el namespace `mlops` en K3s):

- **Tracking y Model Registry (`mlflow`)**: servidor MLflow con PostgreSQL (`mlflow_db`) como *backend store* y proxy de artefactos `--serve-artifacts` hacia MinIO (`s3://${MINIO_MLFLOW_BUCKET}`).
- **Almacenamiento de objetos y datos (`minio` + `postgres`)**: MinIO almacena artefactos MLflow (`mlflow-artifacts`), datos DVC (`dvc-storage`) y auditoría Parquet particionada (`inference-logs`) con políticas IAM dedicadas de mínimos privilegios.
- **Orquestación agnóstica (`airflow-webserver` + `airflow-scheduler`)**: Apache Airflow 2.10.5 ejecuta tareas aisladas en contenedores (`DockerOperator` en local / `KubernetesPodOperator` en K3s/GKE/EKS) a partir de `models/catalog.yaml`.
- **Inferencia multi-modelo (`gateway` + `runtime-sklearn` / `runtime-gbdt` / `runtime-onnx` / `runtime-torch-gpu`)**: un único FastAPI Gateway enruta por HTTP asíncrono (incluyendo `POST /v1/predict/multi` en paralelo) hacia los Golden Runtimes con caché LRU de 2 niveles + *singleflight*.
- **Observabilidad y Drift (`audit-collector`, `monitoring-evidently`, `pushgateway`, `prometheus`, `grafana`)**: auditoría Parquet no bloqueante en MinIO, detección de drift aislada con push de métricas por `(model_name, runtime_group)` a Prometheus Pushgateway y dashboard Grafana parametrizado por `$runtime_group` y `$model_name`.

```mermaid
flowchart LR
    subgraph EXT["Repositorio Externo de ML (external-ml-repo)"]
        CODE["Código ML / Entrenamiento"]
        CI["CI/CD (Ruff, Tests, Build Multi-Stage)"]
        GHCR["GHCR (Imagen Inmutable sha-/semver)"]
        CODE --> CI --> GHCR
    end

    subgraph CORE["Plataforma Central (mlops-opensource / mlops-net)"]
        MLF["MLflow Tracking & Registry (--serve-artifacts)"]
        PG[("PostgreSQL (mlflow_db / prefect_db)")]
        MINIO[("MinIO S3 (mlflow-artifacts / dvc-storage)")]
        PREF["Prefect Server & Worker"]
        SRV["Serving API (serving-modelo :8000)"]
        LOGS[("Volumen inference_logs (JSONL)")]
        EVID["Evidently AI (Drift Flow)"]
        REPS[("Volumen monitoring_reports (HTML/JSON)")]
        PROM["Prometheus (:9090)"]
        GRAF["Grafana (:3000)"]
    end

    CODE -->|"HTTP MLFLOW_TRACKING_URI (sin creds S3)"| MLF
    MLF -->|"Metadatos"| PG
    MLF -->|"Proxy S3 (MLFLOW_S3_*)"| MINIO
    GHCR -.->|"Pull imagen fijada"| SRV
    SRV -->|"models:/modelo@champion (HTTP)"| MLF
    SRV -->|"Escritura asíncrona"| LOGS
    LOGS -->|"Lectura :ro"| EVID
    PREF -->|"Ejecuta cron"| EVID
    EVID -->|"Escribe reportes + status JSON"| REPS
    EVID -->|"Registra reporte/métricas"| MLF
    REPS -->|"Lectura :ro"| SRV
    PROM -->|"Scrape /metrics"| SRV
    PROM --> GRAF
```

### Principios Obligatorios de la Plataforma (`AGENTS.md`)

Todo modelo o servicio que se conecte a la plataforma **debe** respetar estas reglas sin excepción:

1. **Aislamiento estricto de credenciales (Zero S3/DB en Serving y Experimentación)**:
   - Los contenedores de inferencia (`serving`, `serving-<modelo>`) **nunca** deben recibir `MLFLOW_S3_*`, `MINIO_ROOT_*`, `AWS_*`, `DVC_S3_*` ni `POSTGRES_*`. Operan exclusivamente contra `MLFLOW_TRACKING_URI` vía proxy `--serve-artifacts`.
   - Los entornos de experimentación (`jupyter`) y entrenamiento (`prefect-worker`) **no** reciben `MLFLOW_S3_*` ni `MINIO_ROOT_*`. Cuando un flujo necesita datos DVC, `DVC_S3_*` se inyecta únicamente en el subproceso efímero de `dvc pull` (ver `_build_dvc_subprocess_env` en `pipelines/flows/training_flow.py`).
2. **Reproducibilidad sin `:latest`**:
   - Todas las imágenes base (`FROM python:3.11.11-slim-bookworm`, etc.) e imágenes publicadas en GHCR deben fijarse con etiquetas inmutables (`sha-<commit>` o semver `x.y.z`). Prohibido usar `:latest`.
   - Todas las dependencias Python deben fijarse con versiones exactas (`==`) en `requirements-*.txt` o lockfiles (`uv.lock`).
3. **Ejecución sin privilegios de `root`**:
   - Todo Dockerfile de entrenamiento o serving debe crear y ejecutar bajo usuario non-root (p. ej. `appuser` UID/GID `1000`, igual que `docker/serving.Dockerfile`). En K3s, declarar `runAsNonRoot: true`, `allowPrivilegeEscalation: false` y `capabilities.drop: ["ALL"]`.
4. **Gobierno mediante MLflow Aliases (nunca *Stages*)**:
   - Usar únicamente aliases (`staging`, `champion`) con `set_registered_model_alias` y `get_model_version_by_alias`. No utilizar los *Stages* legados (`Staging`/`Production`).
5. **Exposición de red segura**:
   - En `infra/docker-compose.yml`, todo puerto expuesto al host debe enlazarse estrictamente a `127.0.0.1:<puerto_host>:<puerto_contenedor>`. El tráfico interno entre servicios ocurre exclusivamente en `mlops-net`.
   - Declarar siempre `deploy.resources.limits` y `healthcheck` real en cada servicio.
6. **Validación estricta (`HTTP 422`) y modo degradado resiliente (`HTTP 503`)**:
   - Validar payloads de entrada con Pydantic v2 (`ConfigDict(extra="forbid")`, rechazando `NaN`, `Inf`, booleanos como numéricos o campos extra con `HTTP 422`).
   - Si MLflow no está disponible o el alias `@champion` aún no existe al arrancar, el servicio **no debe caer en crash-loop**: `/health/live` debe seguir respondiendo `HTTP 200`, mientras `/health`, `/predict` y `/predict/batch` responden `HTTP 503` y un bucle en segundo plano reintenta la carga (`MODEL_RELOAD_INTERVAL_SECONDS`).

---

## 2. Dos Estrategias de Integración (Cuándo Elegir Cada Una)

La plataforma soporta dos patrones arquitectónicos complementarios según la autonomía del equipo y la heterogeneidad tecnológica del modelo:

| Criterio | Patrón A — Repo Externo Desacoplado (*Bring Your Own Repo / CI*) | Patrón B — Integración Completa en Monorepo (`mlops-opensource`) |
| :--- | :--- | :--- |
| **Ubicación del código ML** | Repositorio Git propio del equipo (`external-ml-repo`) | Dentro de `mlops-opensource` (`src/`, `pipelines/`, `monitoring/`) |
| **Dependencias y frameworks** | Totales y aisladas por proyecto (PyTorch, XGBoost, LightGBM, ONNX, NLP/LLM, CUDA) | Compartidas con `docker/requirements-training.txt` y `docker/requirements-serving.txt` |
| **Pipeline CI/CD** | Propio del repo externo; construye y publica imagen inmutable en GHCR | `.github/workflows/ci-cd.yml` centralizado |
| **Versionado de datos** | Propio del equipo (DVC apuntando a su bucket/prefijo, LakeFS, snapshots etiquetados por SHA-256) | DVC del repositorio (`data/raw/`, `dvc.yaml`, bucket `dvc-storage`) |
| **Orquestación de entrenamiento** | GitHub Actions, GitLab CI, Airflow externo o Prefect propio conectado a `MLFLOW_TRACKING_URI` | `prefect-worker` central (`pipelines/flows/`) |
| **Punto de integración con la plataforma** | Contratos estándar: MLflow HTTP (`--serve-artifacts`), Registry Aliases, API HTTP Serving, `/metrics` Prometheus y JSONL `inference_logs` | Módulos Python directos + registro en `infra/scripts/start-prefect-worker.sh` |
| **Despliegue de inferencia** | Servicio dedicado `serving-<modelo>` en `infra/docker-compose.yml` o manifiestos K3s (`infra/k8s/`) | Servicio existente o servicio adicional construido desde el monorepo |
| **Cuándo elegirlo** | Múltiples equipos, modelos heterogéneos, ciclos de release independientes o librerías pesadas/conflictivas | Equipos pequeños, prototipos rápidos o catálogo acotado de modelos tabulares homogéneos |

> **Recomendación general**: ante la duda o cuando existan distintos frameworks (por ejemplo, un modelo en `scikit-learn` y otro en `xgboost` o `torch`), **prefiera el Patrón A** con un contenedor de serving dedicado por modelo. Mantiene las imágenes ligeras, evita conflictos de dependencias y desacopla los despliegues.

---

## 3. Paso a Paso — Patrón A: Integrar y Desplegar Modelos desde un Repositorio Externo

A continuación se ilustra la integración completa usando como ejemplo un modelo externo ficticio llamado `churn-classifier` alojado en `ghcr.io/<org>/churn-serving`.

### Paso 1 — Tracking y Registro en MLflow (`--serve-artifacts`)

El repositorio externo solo necesita conocer la URL HTTP de MLflow (`MLFLOW_TRACKING_URI`):

- **Desde el host local (desarrollo)**: `http://127.0.0.1:5000`
- **Desde contenedores en la red `mlops-net`**: `http://mlflow:5000`
- **Desde pods dentro de K3s (namespace `mlops`)**: `http://mlflow.mlops.svc.cluster.local:5000`

Al estar MLflow configurado con `--serve-artifacts`, el cliente Python sube los artefactos por HTTP al servidor MLflow y este los persiste en MinIO con sus propias credenciales (`MLFLOW_S3_*`). **No configure `AWS_ACCESS_KEY_ID` ni `MLFLOW_S3_*` en el repo externo.**

#### Requisitos de trazabilidad en el run de entrenamiento

Siguiendo la convención de `src/models/train.py` y `src/api/model_loader.py`, cada entrenamiento debe registrar:

- **Nombre de modelo único en Registry**: p. ej. `churn-classifier` o `fraud-detector`.
- **Firma (`infer_signature`) e `input_example`**: garantizan contrato de entrada/salida verificable en MLflow.
- **Tags y params de trazabilidad**:
  - `dataset_path`: ruta lógica o identificador del dataset.
  - `data_sha256`: hash SHA-256 del dataset exacto usado en entrenamiento.
  - `data_dvc_md5`: hash MD5 del puntero `.dvc` (o `"untracked"` / identificador de snapshot externo). El servicio de serving lee este campo para exponerlo en `/health`.
  - `git_commit`: SHA del commit del repositorio externo (`git rev-parse HEAD`).
- **Flavor adecuado**:
  - `mlflow.sklearn.log_model(...)` para scikit-learn.
  - `mlflow.xgboost.log_model(...)` o `mlflow.lightgbm.log_model(...)` para GBDT.
  - `mlflow.pytorch.log_model(...)` para modelos PyTorch.
  - `mlflow.pyfunc.log_model(python_model=...)` cuando se requiere preprocesamiento/postprocesamiento personalizado o combinación de artefactos en un único wrapper uniforme.

#### Snippet Python listo para copiar (`train_and_register.py` en el repo externo)

```python
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
import mlflow.pyfunc
import mlflow.sklearn  # o mlflow.xgboost / mlflow.pytorch según flavor
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"


def log_and_register_model(
    *,
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    dataset_path: Path,
    registered_model_name: str = "churn-classifier",
    experiment_name: str = "churn-classifier-training",
    data_dvc_md5: str = "untracked",
) -> dict[str, object]:
    # Nunca inyectar AWS_*/MLFLOW_S3_* aquí; MLflow opera como proxy --serve-artifacts.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    traceability = {
        "dataset_path": str(dataset_path),
        "data_sha256": compute_sha256(dataset_path),
        "data_dvc_md5": data_dvc_md5,
        "git_commit": get_git_commit(),
    }

    with mlflow.start_run(run_name=f"{registered_model_name}-train") as run:
        mlflow.log_params({
            "model_type": type(model).__name__,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            **traceability,
        })
        mlflow.set_tags(traceability)
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, model.predict(X_train))
        input_example = X_train.iloc[:5]

        # Cambie a mlflow.xgboost.log_model / mlflow.pytorch.log_model / mlflow.pyfunc.log_model según corresponda
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
        )
        run_id = run.info.run_id

    version = getattr(model_info, "registered_model_version", None)
    if version is None:
        client = MlflowClient(tracking_uri=tracking_uri)
        for mv in client.search_model_versions(f"name='{registered_model_name}'"):
            if mv.run_id == run_id:
                version = str(mv.version)
                break

    return {
        "run_id": run_id,
        "registered_model_name": registered_model_name,
        "model_version": str(version),
        "metrics": metrics,
    }
```

---

### Paso 2 — Promoción Controlada con Aliases (`staging` / `champion`)

Ningún modelo recién registrado debe pasar directamente a producción sin compuertas de calidad. La plataforma aplica la política implementada en `src/models/evaluate.py`:

1. **Compuerta de umbrales mínimos**: todas las métricas configuradas (p. ej. `accuracy >= 0.85`, `f1_macro >= 0.80`, `roc_auc >= 0.88`) deben cumplirse. Si alguna falla, la versión recibe el tag `promotion_decision=rejected_threshold` y no obtiene ningún alias.
2. **Promoción a `staging`**: si supera todos los umbrales, se asigna el alias `staging` a la nueva versión.
3. **Protección contra regresiones (`champion`)**:
   - Se consulta `get_model_version_by_alias(model_name, "champion")`.
   - Si no existe `champion` previo → se promueve como campeón inicial (`promotion_decision=promoted_initial_champion`).
   - Si existe `champion` previo → se lee su métrica primaria desde el `run_id` vigente y **solo se actualiza el alias `champion` si `candidate_score > incumbent_score`** estrictamente (`promoted_challenger`). Si empata o empeora, queda como `rejected_challenger_not_better` y el `champion` actual permanece intacto.
4. **Auditoría en Model Version Tags**: se escriben `promotion_decision`, `primary_metric`, `primary_metric_value`, `incumbent_champion_version` e `incumbent_metric_value`.

#### Snippet Python de promoción para el repo externo

```python
from __future__ import annotations

import os
from mlflow.tracking import MlflowClient


def promote_model_version(
    *,
    model_name: str,
    model_version: str | int,
    candidate_metrics: dict[str, float],
    primary_metric: str = "roc_auc",
    thresholds: dict[str, float] | None = None,
    staging_alias: str = "staging",
    champion_alias: str = "champion",
) -> dict[str, object]:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    client = MlflowClient(tracking_uri=tracking_uri)
    version_str = str(model_version)
    active_thresholds = thresholds or {"accuracy": 0.85, "f1_macro": 0.80, "roc_auc": 0.88}

    passed = all(
        candidate_metrics.get(m) is not None and float(candidate_metrics[m]) >= float(t)
        for m, t in active_thresholds.items()
    )
    candidate_score = candidate_metrics.get(primary_metric)

    if not passed or candidate_score is None:
        client.set_model_version_tag(model_name, version_str, "promotion_decision", "rejected_threshold")
        client.set_model_version_tag(model_name, version_str, "primary_metric", primary_metric)
        return {"promoted_to_staging": False, "promoted_to_champion": False, "decision": "rejected_threshold"}

    candidate_score = float(candidate_score)
    client.set_registered_model_alias(model_name, staging_alias, version_str)

    try:
        incumbent = client.get_model_version_by_alias(model_name, champion_alias)
    except Exception:
        incumbent = None

    if incumbent is None:
        decision = "promoted_initial_champion"
        promoted_champion = True
        client.set_registered_model_alias(model_name, champion_alias, version_str)
    else:
        incumbent_run = client.get_run(incumbent.run_id)
        raw_incumbent = incumbent_run.data.metrics.get(primary_metric)
        incumbent_score = float(raw_incumbent) if raw_incumbent is not None else float("-inf")
        if candidate_score > incumbent_score:
            decision = "promoted_challenger"
            promoted_champion = True
            client.set_registered_model_alias(model_name, champion_alias, version_str)
        else:
            decision = "rejected_challenger_not_better"
            promoted_champion = False
        client.set_model_version_tag(model_name, version_str, "incumbent_champion_version", str(incumbent.version))
        client.set_model_version_tag(model_name, version_str, "incumbent_metric_value", f"{incumbent_score:.6f}")

    client.set_model_version_tag(model_name, version_str, "promotion_decision", decision)
    client.set_model_version_tag(model_name, version_str, "primary_metric", primary_metric)
    client.set_model_version_tag(model_name, version_str, "primary_metric_value", f"{candidate_score:.6f}")

    return {
        "promoted_to_staging": True,
        "promoted_to_champion": promoted_champion,
        "decision": decision,
    }
```

---

### Paso 3 — Contrato del Servicio de Inferencia (Serving)

El repositorio externo puede implementar su propia API FastAPI o reutilizar la arquitectura de referencia en `src/api/` (`config.py`, `model_loader.py`, `metrics.py`, `inference_logger.py`, `schemas.py`, `main.py`), adaptando únicamente el esquema Pydantic de features y el flavor de carga (`mlflow.pyfunc.load_model`, `mlflow.xgboost.load_model`, `mlflow.pytorch.load_model`, etc.).

#### 3.1 Variables de entorno estándar (`src/api/config.py`)

| Variable | Ejemplo / Default | Descripción |
| :--- | :--- | :--- |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | URL HTTP del servidor MLflow (`--serve-artifacts`) |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` | `1` | Limita reintentos internos de urllib3 para control limpio de backoff |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | `10` | Timeout HTTP (segundos) hacia MLflow |
| `SERVING_MODEL_NAME` | `churn-classifier` | Nombre del modelo registrado en MLflow |
| `SERVING_MODEL_ALIAS` | `champion` | Alias a cargar (`models:/<model_name>@<alias>`) |
| `SERVING_HOST` / `SERVING_PORT` | `0.0.0.0` / `8000` | Dirección y puerto interno de escucha |
| `MODEL_LOAD_MAX_RETRIES` | `3` | Reintentos con backoff exponencial al iniciar |
| `MODEL_LOAD_RETRY_DELAY_SECONDS` | `1` | Espera base entre reintentos de arranque |
| `MODEL_RELOAD_INTERVAL_SECONDS` | `5` | Intervalo del loop en background si arrancó degradado |
| `INFERENCE_LOG_ENABLED` | `true` | Habilita auditoría asíncrona JSONL |
| `INFERENCE_LOG_PATH` | `/var/lib/mlops/inference_logs/churn-classifier/predictions.jsonl` | Ruta JSONL aislada por modelo |
| `INFERENCE_LOG_QUEUE_SIZE` | `2048` | Capacidad máxima acotada de la cola en memoria |
| `DRIFT_STATUS_PATH` | `/var/lib/mlops/monitoring_reports/churn-classifier/latest_drift_status.json` | Archivo de estado escrito por Evidently AI |
| `LOG_LEVEL` | `INFO` | Nivel de logging |

#### 3.2 Contrato de endpoints HTTP (`src/api/main.py`)

| Endpoint | Método | Códigos HTTP | Contrato requerido |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | `200` (listo), `503` (degradado) | Readiness probe. Devuelve `status` (`"ok"`/`"degraded"`), `model_loaded`, `model_name`, `model_alias`, `model_version`, `run_id`, `data_dvc_md5`, `mlflow_tracking_uri`, `error`. |
| `/health/live` | `GET` | `200` | Liveness probe. Siempre devuelve `{"status": "alive"}` mientras el proceso siga vivo, evitando crash-loops ante fallos temporales de MLflow. |
| `/predict` | `POST` | `200`, `422`, `503`, `500` | Inferencia individual. Valida estrictamente con Pydantic v2 (`extra="forbid"`, sin `NaN`/`Inf`) retornando `422` ante payloads inválidos y `503` si `model_loaded=false`. Incluye `model_name`, `model_alias`, `model_version`, `run_id` y `latency_ms`. |
| `/predict/batch` | `POST` | `200`, `422`, `503`, `500` | Inferencia por lote (`instances`: `min_length=1`, `max_length=1000`). Misma política de validación y trazabilidad. |
| `/model/reload` | `POST` | `200`, `503` | Recarga `models:/<model_name>@<alias>` desde MLflow. Ante fallo, **conserva en memoria el modelo previo** y devuelve `503` con el error detallado. |
| `/metrics` | `GET` | `200` | Expone métricas OpenMetrics/Prometheus y refresca los gauges de drift desde `DRIFT_STATUS_PATH`. |

#### 3.3 Contrato de métricas Prometheus (`src/api/metrics.py`)

Para que las alertas de `infra/prometheus/alert-rules.yml` y los dashboards de Grafana funcionen sin fricción, la API debe exponer:

- `http_requests_total{method, endpoint, status_code}` (*Counter*)
- `http_request_duration_seconds{method, endpoint}` (*Histogram*)
- `inference_predictions_total{model_name, model_version, predicted_class}` (*Counter*)
- `inference_prediction_duration_seconds{model_name, model_version}` (*Histogram*)
- `inference_errors_total{error_type}` (*Counter*, p. ej. `validation_error`, `model_not_loaded`, `inference_error`, `model_reload_error`)
- `model_loaded` (*Gauge*: `1` cargado, `0` degradado)
- `model_info{model_name, model_alias, model_version, run_id}` (*Gauge*: `1`)
- `inference_audit_logged_total` y `inference_audit_dropped_total` (*Counters*)
- Gauges de drift (actualizados desde `DRIFT_STATUS_PATH` al consultar `/metrics`):
  - `mlops_data_drift_detected` (`0` o `1`)
  - `mlops_data_drift_share`
  - `mlops_drifted_features_count`
  - `mlops_key_features_drifted_count`
  - `mlops_drift_last_run_timestamp_seconds`

#### 3.4 Contrato de logging asíncrono (`src/api/inference_logger.py`)

El registro de inferencias para monitoreo de drift **nunca debe bloquear la latencia de `/predict`**:

- Usar una cola en memoria acotada (`asyncio.Queue(maxsize=INFERENCE_LOG_QUEUE_SIZE)`) con `put_nowait()`. Si la cola se llena o falla el disco, se descarta el evento de auditoría e incrementa `inference_audit_dropped_total` sin fallar la respuesta al cliente.
- Escribir líneas JSONL por lotes en una subcarpeta dedicada del volumen compartido `inference_logs`: `/var/lib/mlops/inference_logs/<model_name>/predictions.jsonl`.
- Esquema de cada línea JSONL (compatible con `monitoring/evidently/drift.py`):

```json
{
  "timestamp": "2026-03-01T12:00:00.123456+00:00",
  "endpoint": "/predict",
  "model_name": "churn-classifier",
  "model_alias": "champion",
  "model_version": "3",
  "run_id": "9f1c2e...",
  "features": {"tenure_months": 14.0, "monthly_charges": 79.5, "support_tickets": 2.0},
  "prediction": 1,
  "predicted_label": "churn",
  "probability": 0.84,
  "probabilities": {"retain": 0.16, "churn": 0.84},
  "latency_ms": 4.215
}
```

#### 3.5 Construcción multi-stage non-root y publicación en GHCR

Siga exactamente el patrón de `docker/serving.Dockerfile` y `.github/workflows/ci-cd.yml` en el repositorio externo:

1. **Multi-stage build fijado**: `FROM python:3.11.11-slim-bookworm AS builder` instala dependencias exactas (`mlflow-skinny==2.19.0`, `fastapi==0.115.6`, `uvicorn==0.34.0`, `pydantic==2.10.5`, `prometheus-client==0.21.1` + el runtime del flavor, p. ej. `xgboost==2.1.4`) en `/opt/venv`. La etapa `runtime` copia únicamente `/opt/venv` y el código API, crea `appuser` (`UID/GID 1000`), crea `/var/lib/mlops/inference_logs` y `/var/lib/mlops/monitoring_reports` con dueño `appuser:appuser`, y termina con `USER appuser`.
2. **Pipeline CI/CD en el repo externo**:
   - **Job 1 (`lint-and-test`)**: `ruff check`, pruebas unitarias (validación Pydantic `422`, lógica de carga/fallback) y pruebas de integración (`/health`, `/health/live`, `/predict`, `/metrics`, modo degradado `503`).
   - **Job 2 (`build-and-publish`)**:
     - Construye la imagen y verifica que `id -u` no sea `0` (falla el build si corre como `root`).
     - Arranca el contenedor con `MODEL_LOAD_MAX_RETRIES=1` y `MODEL_RELOAD_INTERVAL_SECONDS=0` (sin MLflow) y verifica que `/health/live` responda `HTTP 200`.
     - Publica en GHCR con `docker/metadata-action` fijando `latest=false` y etiquetas inmutables `type=sha,prefix=sha-` y `type=semver,pattern={{version}}`.

---

### Paso 4 — Despliegue en la Plataforma (Docker Compose o K3s)

#### Opción A: Servicio dedicado en `infra/docker-compose.yml`

Agregue un bloque de servicio `serving-<modelo>` apuntando a la imagen inmutable publicada en GHCR. Observe que **no contiene credenciales S3, AWS ni PostgreSQL**, enlaza el puerto estrictamente a `127.0.0.1` y aísla sus archivos dentro de los volúmenes compartidos:

```yaml
  serving-churn:
    image: ghcr.io/<org>/churn-serving:1.0.0
    restart: unless-stopped
    depends_on:
      mlflow:
        condition: service_healthy
    environment:
      MLFLOW_TRACKING_URI: ${MLFLOW_TRACKING_URI:-http://mlflow:5000}
      MLFLOW_HTTP_REQUEST_MAX_RETRIES: "1"
      MLFLOW_HTTP_REQUEST_TIMEOUT: "10"
      SERVING_MODEL_NAME: churn-classifier
      SERVING_MODEL_ALIAS: champion
      SERVING_HOST: "0.0.0.0"
      SERVING_PORT: "8000"
      MODEL_LOAD_MAX_RETRIES: ${MODEL_LOAD_MAX_RETRIES:-3}
      MODEL_LOAD_RETRY_DELAY_SECONDS: ${MODEL_LOAD_RETRY_DELAY_SECONDS:-1}
      MODEL_RELOAD_INTERVAL_SECONDS: ${MODEL_RELOAD_INTERVAL_SECONDS:-5}
      INFERENCE_LOG_ENABLED: ${INFERENCE_LOG_ENABLED:-true}
      INFERENCE_LOG_PATH: /var/lib/mlops/inference_logs/churn-classifier/predictions.jsonl
      INFERENCE_LOG_QUEUE_SIZE: ${INFERENCE_LOG_QUEUE_SIZE:-2048}
      DRIFT_STATUS_PATH: /var/lib/mlops/monitoring_reports/churn-classifier/latest_drift_status.json
      LOG_LEVEL: ${SERVING_LOG_LEVEL:-INFO}
    ports:
      - "127.0.0.1:${SERVING_CHURN_PORT:-8001}:8000"
    volumes:
      - inference_logs:/var/lib/mlops/inference_logs
      - monitoring_reports:/var/lib/mlops/monitoring_reports:ro
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
      interval: 10s
      timeout: 5s
      retries: 10
      start_period: 20s
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 1G
    networks:
      - mlops-net
```

Documente `SERVING_CHURN_PORT=8001` en `infra/.env.example`, levante el servicio y verifique salud:

```bash
docker compose --env-file infra/.env -f infra/docker-compose.yml up -d serving-churn
curl -fsS http://127.0.0.1:8001/health
```

#### Opción B: Escalamiento horizontal en K3s (`infra/k8s/`)

Para desplegar el nuevo modelo en K3s con réplicas y autoescalado, duplique o parametrice (mediante Kustomize o Helm) los tres manifiestos de referencia:

1. `infra/k8s/serving-deployment.yaml` → `infra/k8s/serving-churn-deployment.yaml`:
   - Cambie `metadata.name` y selector `app.kubernetes.io/name: mlops-serving-churn`.
   - Fije `image: ghcr.io/<org>/churn-serving:1.0.0` (nunca `:latest`).
   - Actualice `SERVING_MODEL_NAME: "churn-classifier"` y mantenga `MLFLOW_TRACKING_URI: "http://mlflow.mlops.svc.cluster.local:5000"`.
   - Conserve el bloque `securityContext` (`runAsNonRoot: true`, `runAsUser: 1000`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`), `strategy.rollingUpdate` (`maxUnavailable: 0`, `maxSurge: 1`), `readinessProbe` (`/health`), `livenessProbe` (`/health/live`) y anotaciones `prometheus.io/scrape: "true"`.
   - Si la imagen GHCR es privada, agregue `imagePullSecrets: [{ name: ghcr-pull-secret }]` (ver `docs/scaling-guide.md`).
2. `infra/k8s/serving-service.yaml` → `infra/k8s/serving-churn-service.yaml` (`ClusterIP` apuntando al selector `app.kubernetes.io/name: mlops-serving-churn`).
3. `infra/k8s/serving-hpa.yaml` → `infra/k8s/serving-churn-hpa.yaml` (`scaleTargetRef.name: mlops-serving-churn`, ajustando `minReplicas`/`maxReplicas` y umbrales CPU/memoria).

---

### Paso 5 — Conectar Observabilidad y Monitoreo de Drift

#### 5.1 Registrar el target en Prometheus (`infra/prometheus/prometheus.yml`)

Agregue un nuevo `scrape_config` apuntando al servicio en `mlops-net`:

```yaml
  - job_name: serving-churn
    metrics_path: /metrics
    static_configs:
      - targets:
          - serving-churn:8000
        labels:
          model_name: churn-classifier
```

Dado que Prometheus arranca con `--web.enable-lifecycle`, puede recargar la configuración sin reiniciar el contenedor (o reiniciar `prometheus`):

```bash
curl -fsS -X POST http://127.0.0.1:9090/-/reload
```

> **Nota sobre reglas de alerta (`infra/prometheus/alert-rules.yml`)**: las alertas `HighInferenceLatencyP95` y `HighInferenceErrorRate` agregan globalmente por defecto. Al operar múltiples modelos en paralelo, conviene agruparlas por `job` (p. ej. `by (job, le)` y `by (job)`) para identificar exactamente qué servicio disparó la alerta; las reglas `ServingModelUnloaded` (`model_loaded == 0`) y `SignificantDataDriftDetected` (`mlops_data_drift_detected == 1`) ya conservan automáticamente las etiquetas `job`, `instance` y `model_name` de cada target.

#### 5.2 Configurar monitoreo de drift con Evidently AI y Prefect

Para evaluar drift del modelo externo con Evidently AI (`evidently==0.6.7`):

1. **Dataset de referencia**: publique el split de entrenamiento de referencia (CSV/Parquet) como artefacto del run de MLflow o en un directorio montado de solo lectura (p. ej. `data/reference/churn-classifier/train.csv`).
2. **Features clave de negocio (`KEY_DRIFT_FEATURES`) y umbrales**: defina las columnas críticas del dominio (p. ej. `("tenure_months", "monthly_charges", "support_tickets")`) y umbrales explícitos (`stattest_threshold=0.05`, `drift_share_threshold=0.30`, `key_feature_drift_count_threshold=2`, `min_current_rows=50`).
3. **Rutas aisladas por modelo**:
   - Lectura de logs: `/var/lib/mlops/inference_logs/churn-classifier/predictions.jsonl`
   - Escritura de reportes HTML/JSON y estado atómico: `/var/lib/mlops/monitoring_reports/churn-classifier/` y `/var/lib/mlops/monitoring_reports/churn-classifier/latest_drift_status.json`
4. **Deployment programado en Prefect**: cree un flujo de drift (siguiendo `pipelines/flows/drift_monitoring_flow.py`) que cargue el dataset de referencia + los logs JSONL de `churn-classifier`, ejecute `DataDriftPreset` + `DataQualityPreset`, escriba `latest_drift_status.json` atómicamente, suba los reportes HTML/JSON al experimento MLflow (`churn-drift-monitoring`), despache alerta por `ALERT_WEBHOOK_URL` si `alert_triggered=true`, y programe su deployment con `--cron "0 */6 * * *"`.

Al leer `DRIFT_STATUS_PATH` en cada `GET /metrics`, el servicio `serving-churn` expondrá automáticamente `mlops_data_drift_detected`, `mlops_data_drift_share`, `mlops_drifted_features_count`, `mlops_key_features_drifted_count` y `mlops_drift_last_run_timestamp_seconds` a Prometheus.

#### 5.3 Visualización en Grafana (`monitoring/dashboards/mlops-observability.json`)

Grafana aprovisiona automáticamente el datasource Prometheus (`infra/grafana/provisioning/`) y todos los archivos `.json` ubicados en `monitoring/dashboards/`. Para soportar múltiples modelos:

- **Opción recomendada**: agregue una variable de plantilla (`templating`) en `monitoring/dashboards/mlops-observability.json` llamada `job` (query `label_values(model_loaded, job)`) y filtre los paneles con `{job="$job"}` (y `inference_predictions_total{model_name=~"$model_name"}`).
- **Opción alternativa**: duplique el JSON como `monitoring/dashboards/<modelo>-observability.json` con un `uid` y `title` propios y filtros fijos `{job="serving-churn"}`.

---

## 4. Paso a Paso — Patrón B: Incorporar un Nuevo Modelo Directamente en este Repositorio

Si el modelo formará parte del monorepo `mlops-opensource`, siga este checklist archivo por archivo respetando las convenciones existentes:

1. **Datos y versionado DVC**:
   - Coloque el dataset en `data/raw/<modelo>/dataset.csv` y ejecute `dvc add data/raw/<modelo>/dataset.csv`.
   - Confirme que `data/raw/<modelo>/dataset.csv` quede ignorado por Git y commitee únicamente el puntero `data/raw/<modelo>/dataset.csv.dvc`.
   - Agregue la etapa de preparación correspondiente en `dvc.yaml` (similar a `prepare`, con salida en `data/processed/<modelo>/train.csv` y `test.csv`).
   - Suba el dataset a MinIO (`dvc-storage`) con `make dvc-push`.
2. **Preparación de datos y entrenamiento (`src/data/` y `src/models/`)**:
   - Cree `src/data/<modelo>_prepare.py` (validando esquema, valores finitos, filas mínimas y balance de clases, reutilizando `extract_dataset_traceability` de `src/data/prepare.py`).
   - Cree `src/models/<modelo>_train.py` siguiendo `src/models/train.py`: logueo de parámetros, métricas, tags (`dataset_path`, `data_sha256`, `data_dvc_md5`, `git_commit`), `infer_signature`, `input_example` y registro bajo `registered_model_name="<modelo>"`.
   - Reutilice `evaluate_and_promote()` de `src/models/evaluate.py` pasando los `thresholds` y `primary_metric` propios del nuevo modelo.
3. **Orquestación en Prefect (`pipelines/flows/` e `infra/scripts/`)**:
   - Cree `pipelines/flows/<modelo>_training_flow.py` replicando las 4 tareas de `pipelines/flows/training_flow.py` (`pull-versioned-data` con `_build_dvc_subprocess_env()`, `clean-and-validate-data`, `train-and-log-model`, `evaluate-and-promote-model`).
   - Registre el nuevo deployment al arranque del worker añadiendo la invocación `--register-deployment` en `infra/scripts/start-prefect-worker.sh` sobre `--work-pool "${WORK_POOL}"`.
4. **Servicio de inferencia (`src/api/`, `docker/` e `infra/docker-compose.yml`)**:
   - Cree el subpaquete de esquemas y preprocesamiento (p. ej. `src/api/<modelo>/schemas.py`, `preprocessing.py`, `main.py`) reutilizando `ServingSettings`, `ModelManager`, `ServingMetrics` y `AsyncInferenceLogger`.
   - Si el modelo requiere dependencias adicionales (p. ej. `lightgbm` o `xgboost`), cree un archivo dedicado `docker/requirements-serving-<modelo>.txt` y `docker/serving-<modelo>.Dockerfile` (non-root, multi-stage, versiones fijadas) en lugar de engordar la imagen base.
   - Declare el servicio `serving-<modelo>` en `infra/docker-compose.yml` con puerto propio en `127.0.0.1`, límites de recursos y rutas aisladas de `INFERENCE_LOG_PATH` y `DRIFT_STATUS_PATH`.
5. **Monitoreo de drift (`monitoring/evidently/` y `pipelines/flows/`)**:
   - Defina las `KEY_DRIFT_FEATURES` y columnas esperadas del nuevo modelo en `monitoring/evidently/` (parametrizando `load_inference_logs` y `run_evidently_drift_report` o creando `monitoring/evidently/<modelo>_drift.py`).
   - Cree `pipelines/flows/<modelo>_drift_monitoring_flow.py` (o registre un segundo deployment parametrizado con `--deployment-name <modelo>-drift-monitoring`) en `infra/scripts/start-prefect-worker.sh`.
   - Agregue el scrape target en `infra/prometheus/prometheus.yml` y el dashboard o filtro en `monitoring/dashboards/`.
6. **Pruebas y verificación local**:
   - Agregue pruebas unitarias en `tests/unit/` (validación estricta `422`, compuerta de promoción `staging`/`champion`, reglas de drift).
   - Agregue pruebas de integración en `tests/integration/` (`/health`, `/health/live`, `/predict`, `/predict/batch`, `/metrics` y modo degradado `503`).
   - Ejecute antes de commitear:
     ```bash
     make lint
     make test-unit
     make test-integration
     ```

---

## 5. Manejo de Múltiples Modelos, Flavors y Dependencias Especiales

### Un contenedor de serving por modelo vs. múltiples modelos en una sola API

| Aspecto | 1 Servicio Serving por Modelo (Recomendado) | Múltiples Modelos en una Sola API |
| :--- | :--- | :--- |
| **Aislamiento de dependencias** | Total (`sklearn` en uno, `xgboost` en otro, `torch`/`onnxruntime` en otro) | Alto riesgo de conflictos de versiones (`numpy`, `scipy`, CUDA, `protobuf`) |
| **Tamaño de imagen** | Mínimo (~150–400 MB por servicio tabular) | Imagen monolítica pesada y lenta de construir/desplegar |
| **Escalamiento (HPA / K3s)** | Independiente por demanda de tráfico y memoria de cada modelo | Todos los modelos escalan juntos aunque solo uno tenga carga |
| **Radio de impacto (*blast radius*)** | Un fallo o OOM afecta únicamente a ese modelo | Un fallo de memoria o bug derriba todos los modelos |
| **Cuándo usarlo** | **Estándar por defecto** para cualquier modelo productivo o con dependencias distintas | Solo para decenas de modelos ligeros con **exactamente** el mismo runtime, esquema y SLA (p. ej. modelos por tenant en `scikit-learn`) |

### Modelos pesados, Deep Learning y soporte GPU

- **Entrenamiento y experimentación con GPU**: utilice el override `infra/docker-compose.gpu.yml` tal como detalla `docs/scaling-guide.md`, que reserva GPUs NVIDIA en `jupyter` y `prefect-worker` sin relajar el aislamiento de red ni credenciales:
  ```bash
  docker compose --env-file infra/.env \
    -f infra/docker-compose.yml \
    -f infra/docker-compose.gpu.yml up -d
  ```
- **Inferencia optimizada**:
  - Para modelos pesados de PyTorch/TensorFlow que corran en CPU, exporte a **ONNX** (`mlflow.onnx`) y sirva con `onnxruntime` fijado para reducir latencia y tamaño de imagen.
  - Si requiere GPU en inferencia, declare una sección `deploy.resources.reservations.devices` equivalente en `infra/docker-compose.gpu.yml` para `serving-<modelo>` (o `nvidia.com/gpu: 1` en K3s con device plugin), fije exactamente la imagen base CUDA/cuDNN (nunca `:latest`) y aumente `start_period` / `initialDelaySeconds` y `MLFLOW_HTTP_REQUEST_TIMEOUT` según el tiempo de descarga y carga en VRAM del modelo.

### Estrategia de actualización sin downtime al promover un nuevo `champion`

Cuando el pipeline promueve una nueva versión al alias `champion` en MLflow Model Registry, elija la estrategia según qué haya cambiado:

1. **Recarga en caliente (`POST /model/reload`)** — *cuando solo cambian los pesos/artefacto del modelo (mismo esquema Pydantic y mismas dependencias)*:
   - `ModelManager.load()` (`src/api/model_loader.py`) descarga la nueva versión bajo un lock dedicado y hace intercambio atómico en memoria. Si la descarga o carga falla, **mantiene sirviendo el modelo anterior** sin pérdida de disponibilidad.
   - En Docker Compose (instancia única):
     ```bash
     curl -fsS -X POST http://127.0.0.1:8001/model/reload
     ```
   - **Advertencia en K3s con múltiples réplicas**: enviar `POST /model/reload` al `Service` (`ClusterIP`) solo recargará **un** pod. En despliegues multi-réplica, prefiera un rolling restart (`kubectl -n mlops rollout restart deployment/mlops-serving-churn`) para actualizar todos los pods ordenadamente con `maxUnavailable: 0`.
2. **Rolling Update inmutable en K3s** — *obligatorio cuando cambian el código API, esquemas de features o dependencias Python*:
   - Publique una nueva etiqueta inmutable desde CI/CD (`sha-...` o semver) y actualice el `Deployment` aprovechando `maxUnavailable: 0` y `maxSurge: 1` junto con `readinessProbe` (`/health`):
     ```bash
     kubectl -n mlops set image deployment/mlops-serving-churn \
       serving=ghcr.io/<org>/churn-serving:<semver-o-sha>
     kubectl -n mlops rollout status deployment/mlops-serving-churn
     ```
   - Kubernetes solo enrutará tráfico al pod nuevo cuando `/health` devuelva `HTTP 200` (modelo cargado en memoria), garantizando cero downtime.

---

## 6. Checklist de Aprobación Antes de Pasar a Producción

Verifique todos los puntos siguientes antes de aprobar el pase a producción de un nuevo modelo:

### Seguridad y Aislamiento
- [ ] El servicio de serving **no** recibe `MLFLOW_S3_*`, `MINIO_ROOT_*`, `AWS_*`, `DVC_S3_*` ni `POSTGRES_*`.
- [ ] No hay credenciales, tokens ni archivos `.env` / `.dvc/config.local` commiteados en Git; toda variable nueva está documentada en `infra/.env.example`.
- [ ] Todas las imágenes base e imágenes de despliegue están fijadas con versiones exactas o tags inmutables (`sha-...` / semver); cero referencias a `:latest`.
- [ ] El contenedor corre como usuario non-root (`id -u` != `0`) y en K3s declara `runAsNonRoot: true`, `allowPrivilegeEscalation: false` y `capabilities.drop: ["ALL"]`.
- [ ] Los puertos publicados en Docker Compose están enlazados estrictamente a `127.0.0.1:<puerto>:8000` y tienen `deploy.resources.limits`.

### Reproducibilidad y Gobierno del Modelo
- [ ] El run en MLflow registra `signature`, `input_example`, métricas de evaluación y tags de trazabilidad (`dataset_path`, `data_sha256`, `data_dvc_md5`, `git_commit`).
- [ ] La promoción utiliza únicamente MLflow **Aliases** (`staging` y `champion`), con compuerta de umbrales mínimos y validación estricta contra el `champion` vigente.
- [ ] Las dependencias Python de entrenamiento y serving están fijadas con versiones exactas (`==`).

### Contrato HTTP, Validación y Resiliencia
- [ ] `GET /health` devuelve `200` con `model_version`, `run_id` y `data_dvc_md5` cuando está listo, y `503` si no hay modelo cargado.
- [ ] `GET /health/live` devuelve `200` incluso si MLflow está caído al arrancar (sin crash-loop) y el servicio recupera automáticamente el modelo cuando MLflow vuelve.
- [ ] `POST /predict` y `POST /predict/batch` validan estrictamente con Pydantic v2 y retornan `HTTP 422` ante campos faltantes, campos extra, strings inválidos, `NaN`, `Inf` o booleanos.
- [ ] `POST /model/reload` actualiza al nuevo `champion` sin caída y preserva el modelo anterior si la recarga falla.

### Observabilidad, Drift y Continuidad Operativa
- [ ] `GET /metrics` expone las métricas HTTP, de inferencia, `model_loaded`, `model_info`, auditoría y drift (`mlops_data_drift_*`), y el target aparece `UP` en Prometheus (`http://127.0.0.1:9090/targets`).
- [ ] Los paneles del nuevo modelo están visibles en Grafana (`http://127.0.0.1:3000`) y las alertas de latencia, tasa de errores 5xx, modelo descargado y drift están cubiertas.
- [ ] El logging de inferencias es estrictamente asíncrono y escribe en una ruta aislada `/var/lib/mlops/inference_logs/<modelo>/predictions.jsonl` sin degradar la latencia P95.
- [ ] El flujo de drift con Evidently AI está programado en Prefect con `KEY_DRIFT_FEATURES`, umbrales de negocio, dataset de referencia y archivo atómico `latest_drift_status.json` propio.
- [ ] El respaldo y simulacro de restauración de la plataforma (`make backup` y `make restore-drill` usando `infra/scripts/backup.sh` e `infra/scripts/restore.sh --verify-drill`) cubre los metadatos en PostgreSQL y artefactos en MinIO del nuevo modelo.
