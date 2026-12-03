# Arquitectura Multi-Modelo y Apache Airflow (Fase 5 — Implementado)

Este documento resume las decisiones técnicas de la **arquitectura actual (Fase 5)** y explica los conceptos clave detrás del diseño multi-modelo con **100% software open source (licencias OSI)**.

---

## 1. Conceptos clave explicados en simple

Si es tu primera vez trabajando con una arquitectura MLOps multi-modelo, estos son los 5 conceptos que la sostienen:

- **FastAPI Gateway sin dependencias ML**: en vez de meter `scikit-learn`, `xgboost` y `onnxruntime` juntos (lo que genera conflictos de versiones y contenedores de varios GB), un Gateway liviano valida las entradas contra `models/catalog.yaml` y reenvía cada petición por HTTP al motor correspondiente.
- **Golden Runtimes (`worker` vs. `trainer`)**: cada familia de modelos tiene su propia imagen Docker con dos versiones (*targets*): `worker` (mínima, solo para predecir rápido) y `trainer` (con DVC y herramientas de entrenamiento).
- **Caché LRU de 2 niveles + *Singleflight***: cada runtime puede servir muchos modelos sin quedarse sin memoria. Mantiene los más usados en RAM (**L1**) y los descargados en disco local (**L2**). Cuando se llena L1, saca el menos usado recientemente (*LRU*). Con *singleflight*, si 10 clientes piden a la vez un modelo que aún no está cargado, solo se descarga **una vez** sin bloquear a los demás modelos.
- **Auditoría Parquet asíncrona (`audit-collector`)**: cada predicción se encola en memoria y se envía en segundo plano a `audit-collector`, que escribe archivos Parquet particionados en MinIO (`model_name=.../dt=YYYY-MM-DD/*.parquet`) guardando las features en un campo `features_json` estable. Si `audit-collector` falla, la predicción nunca se frena (*fail-open*).
- **Orquestación agnóstica (Apache Airflow 2.10.5) + Pushgateway**: Airflow no instala ninguna librería de ML; lanza contenedores efímeros vía `DockerOperator` en local o `KubernetesPodOperator` en clúster. Para el monitoreo de drift, el contenedor efímero `monitoring-evidently` empuja sus métricas a **Prometheus Pushgateway**, porque Prometheus normalmente no puede hacer *scrape* a contenedores que nacen y mueren en segundos.

---

## 2. Diagrama de arquitectura actual

```mermaid
flowchart LR
    CLI["Clientes / Aplicaciones"] --> GW["FastAPI Gateway (:8000, sin deps ML/DL)"]
    CAT["models/catalog.yaml"] -.-> GW
    CAT -.-> R1 & R2 & R3

    GW -->|"HTTP async directo (paralelo / multi-model)"| R1["runtime-sklearn (:8001, 2 modelos, LRU)"]
    GW -->|"HTTP async directo"| R2["runtime-gbdt / XGBoost (:8001, LRU)"]
    GW -->|"HTTP async directo"| R3["runtime-onnx / ONNXRuntime puro (:8001, LRU)"]
    GW -.->|"HTTP async directo (perfil gpu)"| R4["runtime-torch-gpu (:8001, plantilla GPU)"]

    R1 & R2 & R3 & R4 -->|"HTTP models:/name@champion (sin creds S3)"| MLF["MLflow Tracking & Registry (--serve-artifacts)"]
    MLF --> PG[("PostgreSQL 16.6 (mlflow_db + airflow_db)")]
    MLF --> MINIO[("MinIO S3 (mlflow-artifacts, dvc-storage, inference-logs)")]

    R1 & R2 & R3 & R4 -->|"HTTP POST async no bloqueante"| COL["Audit Collector (:8090, solo inference-logs)"]
    COL -->|"Parquet particionado (features_json)"| MINIO

    AF["Apache Airflow 2.10.5 (LocalExecutor)"] -->|"DockerOperator (local) / K8sPodOperator (K8s)"| PODS["Contenedores Efímeros (trainer / monitoring-evidently)"]
    PODS -->|"Tracking + Aliases staging/champion"| MLF
    PODS -->|"DVC (dvc-storage) / Parquet (inference-logs)"| MINIO
    PODS -->|"Push métricas drift (grouping_key)"| PGW["Prometheus Pushgateway (:9091)"]

    PROM["Prometheus"] -->|"Scrape /metrics"| GW & R1 & R2 & R3 & COL & PGW
    PROM --> GRAF["Grafana ($runtime_group / $model_name)"]
```

---

## 3. Decisiones de diseño implementadas

| Dimensión | Implementación actual |
| --- | --- |
| **Licencias** | **100% Open Source OSI** (Apache 2.0 / MIT / BSD / PostgreSQL / AGPLv3 en MinIO y Grafana). Cero software *source-available* (sin Redis). |
| **4 modelos piloto en 3 runtimes CPU** | `breast-cancer-classifier` (RandomForest) y `breast-cancer-logreg` (LogisticRegression) en `runtime-ml-sklearn`; `breast-cancer-xgb` (XGBoost) en `runtime-ml-gbdt`; `breast-cancer-mlp-onnx` (MLP con normalización embebida en el grafo `.onnx`) en `runtime-dl-onnx`. |
| **Contratos del Gateway** | `GET /v1/models`, `POST /v1/models/{name}/predict`, `/predict/batch`, `/reload` y `POST /v1/predict/multi` (fan-out paralelo `< 30 s` con respuestas `200`, `207 Multi-Status` ante fallo parcial o `503`/`504`). |
| **Herencia en `catalog.yaml`** | El bloque `defaults` se aplica automáticamente sobre cada modelo (incluyendo mezcla parcial de `drift_thresholds`). |
| **Aislamiento de credenciales** | `gateway`, `runtime-*` y `jupyter` tienen cero claves S3/DB. `audit-collector` solo accede a `inference-logs`. Airflow inyecta `DVC_S3_*` y `AUDIT_S3_*` mediante Jinja templates (`{{ conn.* }}`) en Docker o `Secret` en Kubernetes. |
| **Nota sobre `docker-proxy`** | `tecnativa/docker-socket-proxy:0.3.0` se usa **exclusivamente en desarrollo local** para que `DockerOperator` cree contenedores sin montar `/var/run/docker.sock` directamente en Airflow. En producción/K8s se usa `KubernetesPodOperator` con RBAC mínimo. |
| **CI/CD (10 imágenes CPU)** | `.github/workflows/ci-cd.yml` ejecuta `ruff`, pruebas unitarias e integración antes de construir, verificar (usuario *non-root*, smoke imports y tests de DAGs dentro de `mlops-airflow`) y publicar las 10 imágenes CPU en GHCR con tags inmutables (`latest=false`). |

---

## 4. Presupuesto de recursos local (host de 16 GB RAM)

| Servicio | Perfil | Límite CPU | Límite RAM | Rol |
| --- | --- | --- | --- | --- |
| `postgres` | default | `1.0` | `512M` | `mlflow_db` + `airflow_db` |
| `minio` | default | `1.0` | `512M` | Buckets `mlflow-artifacts`, `dvc-storage`, `inference-logs` |
| `mlflow` | default | `1.0` | `1G` | Tracking + Model Registry (`--serve-artifacts`) |
| `gateway` | default | `0.5` | `384M` | API multi-modelo sin deps ML |
| `runtime-sklearn` | default | `1.0` | `1G` | Modelos sklearn + caché LRU |
| `runtime-gbdt` | default | `1.0` | `1G` | Modelos XGBoost + caché LRU |
| `runtime-onnx` | default | `1.0` | `512M` | Modelos ONNXRuntime puro + caché LRU |
| `audit-collector` | default | `0.5` | `384M` | Escritura Parquet particionada |
| `pushgateway` | default | `0.25` | `128M` | Recepción de métricas de drift |
| `docker-proxy` | default | `0.25` | `128M` | Proxy local para `DockerOperator` |
| `airflow-webserver` | default | `1.0` | `1.5G` | UI / API de Airflow (`WORKERS=2`) |
| `airflow-scheduler` | default | `1.0` | `1.5G` | Scheduler `LocalExecutor` |
| `prometheus` + `grafana` | default | `1.0` | `1G` | Métricas, reglas de alerta y dashboards |
| `cadvisor` + `node-exporter` | default | `0.75` | `384M` | Métricas de contenedores y del servidor |
| `jupyter` | `experimentation` | `2.0` | `2G` | Opcional bajo `--profile experimentation` |
| `runtime-torch-gpu` | `gpu` | `2.0` | `4G` | Plantilla GPU opcional |

---

## 5. Estado de verificación

- [x] `ruff`, 89 pruebas unitarias y 4 pruebas de integración en verde.
- [x] 100% licencias OSI, cero `:latest`, todo *non-root* y dependencias fijadas con `==`.
- [x] 4 modelos piloto entrenados vía Airflow y servidos detrás del mismo Gateway (`/v1/predict/multi` con soporte `207` y evicción LRU verificable en vivo).
- [x] Auditoría Parquet en `inference-logs`, drift aislado con Evidently → Pushgateway → Prometheus/Grafana.
- [x] Backup y simulacro no destructivo (`--verify-drill`) sobre `mlflow_db`, `airflow_db` y los 3 buckets MinIO.
- [x] Verificación end-to-end automatizada con `make verify-phase5`.
