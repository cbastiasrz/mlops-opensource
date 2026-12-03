# Guía de Instalación y Operación desde Cero

Esta guía documenta paso a paso cómo instalar, configurar, desplegar, verificar y operar la plataforma **MLOps Open Source Multi-Modelo sobre Docker y Kubernetes** desde un clon limpio del repositorio.

La plataforma implementa el ciclo de vida completo de Machine Learning multi-modelo en contenedores aislados sobre la red Docker `mlops-net`: experimentación opcional (**JupyterLab** bajo perfil `experimentation`), tracking y Model Registry (**MLflow** con proxy `--serve-artifacts`), almacenamiento (**PostgreSQL** + **MinIO**), versionado de datos (**DVC**), orquestación agnóstica (**Apache Airflow 2.10.5**), inferencia multi-modelo HTTP directo (**FastAPI Gateway** + **Golden Runtimes** `sklearn`/`gbdt`/`onnx`/`torch-gpu` con caché LRU + *singleflight*), auditoría Parquet (**Audit Collector**), observabilidad (**Prometheus**, **Pushgateway**, **Grafana**, **cAdvisor**, **Node Exporter**), detección de drift (**Evidently AI** aislado) y respaldos verificables.

---

## 1. Requisitos Previos

### Sistema Operativo y Hardware

| Componente | Recomendación Mínima | Notas |
| --- | --- | --- |
| **Sistema Operativo** | Linux (Ubuntu 22.04/24.04, Debian 12 o equivalente) | Recomendado para soporte nativo de Docker, cAdvisor y Node Exporter (`/` y `/proc` montados en solo lectura). |
| **CPU** | 4–8 vCPU | `cpu_training_pool` limita entrenamiento concurrente a 2 slots. |
| **Memoria RAM** | 16 GB RAM | Calibrado para ejecutar la Fase 5 completa (PostgreSQL, MinIO, MLflow, Apache Airflow 2.10, Gateway, 3 Golden Runtimes, Audit Collector, Pushgateway y observabilidad; Jupyter en perfil opcional `experimentation`). |
| **Almacenamiento** | 100 GB SSD | Espacio para las 10 imágenes CPU, volúmenes persistentes (`pg_data`, `minio_data`, `prometheus_data`, `grafana_data`) y respaldos. |

### Herramientas Requeridas en el Host

```bash
docker --version
docker compose version
git --version
python3 --version
make --version
curl --version
```

---

## 2. Clonado e Inicialización de Variables de Entorno

```bash
git clone https://github.com/cbastiasrz/mlops-opensource.git
cd mlops-opensource
make env-init
```

`make env-init` crea `infra/.env` desde `infra/.env.example` y genera automáticamente una clave Fernet válida de 32 bytes (`AIRFLOW_FERNET_KEY`).

> **Importante**: edita `infra/.env` antes del primer arranque para personalizar contraseñas (`POSTGRES_PASSWORD`, `MINIO_ROOT_PASSWORD`, `MLFLOW_S3_SECRET_KEY`, `DVC_S3_SECRET_KEY`, `AUDIT_S3_SECRET_KEY`, `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_WEBSERVER_SECRET_KEY`, `GRAFANA_ADMIN_PASSWORD`, `JUPYTER_TOKEN`). Nunca commitees `infra/.env` en Git.

### Variables Clave de `infra/.env`

| Variable | Propósito |
| --- | --- |
| `MLOPS_IMAGE_TAG` | Tag inmutable para todas las imágenes locales (por defecto `0.5.0`, nunca `:latest`). |
| `AIRFLOW_DB` / `MLFLOW_DB` | Bases de datos en PostgreSQL (`airflow_db`, `mlflow_db`). |
| `MINIO_MLFLOW_BUCKET` / `MINIO_DVC_BUCKET` / `MINIO_AUDIT_BUCKET` | Buckets S3 en MinIO (`mlflow-artifacts`, `dvc-storage`, `inference-logs`), cada uno con usuario y política IAM de mínimos privilegios. |
| `AIRFLOW_EXECUTION_BACKEND` | `docker` en desarrollo local (`DockerOperator` vía `docker-proxy`) o `kubernetes` en producción (`KubernetesPodOperator`). |
| `WORKER_MAX_MODELS_IN_MEMORY` | Límite L1 de modelos en RAM/VRAM por runtime (por defecto `5`). |
| `PUSHGATEWAY_URL` | Endpoint interno de Prometheus Pushgateway (`http://pushgateway:9091`). |
| `DRIFT_MONITORING_CRON` | Expresión cron de `dag_drift_monitoring` (mantener entre comillas dobles: `"0 */6 * * *"`). |

---

## 3. Construcción y Despliegue del Stack

```bash
# 1. Construir servicios base + perfil jobs (targets trainer y monitoring-evidently)
make build

# 2. Levantar la plataforma completa en segundo plano
make up

# 3. Verificar estado de todos los contenedores
make ps
```

*(Opcional)* Para levantar JupyterLab para experimentación interactiva:

```bash
docker compose --env-file infra/.env -f infra/docker-compose.yml --profile experimentation up -d jupyter
```

### Servicios Publicados en `127.0.0.1`

| Servicio | URL Local | Credenciales |
| --- | --- | --- |
| **Multi-Model FastAPI Gateway** | `http://127.0.0.1:8000` (`/docs`, `/health`, `/v1/models`) | Sin auth local |
| **Apache Airflow UI / API** | `http://127.0.0.1:8080` | `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` |
| **MLflow Tracking & Registry** | `http://127.0.0.1:5000` | Sin auth local |
| **Grafana** | `http://127.0.0.1:3000` | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` |
| **Prometheus** | `http://127.0.0.1:9090` | Sin auth local |
| **MinIO Console** | `http://127.0.0.1:9001` | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` |
| **JupyterLab** *(perfil `experimentation`)* | `http://127.0.0.1:8888` | `JUPYTER_TOKEN` |

*(Los servicios `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `audit-collector`, `pushgateway` y `docker-proxy` son estrictamente internos en `mlops-net`.)*

---

## 4. Primer Flujo Operativo Completo

```bash
# 1. Sincronizar dataset versionado con DVC hacia MinIO (dvc-storage)
make dvc-push

# 2. Entrenar y promover los 4 modelos piloto vía Apache Airflow
make airflow-train

# 3. Verificar salud del Gateway y catálogo activo
make serving-health
curl -fsS http://127.0.0.1:8000/v1/models

# 4. Disparar monitoreo de drift multi-modelo (Evidently -> MLflow + Pushgateway)
make airflow-drift

# 5. Ejecutar respaldo y simulacro no destructivo de restauración
make backup
make restore-drill
```

### Verificación End-to-End Automatizada

```bash
make verify-phase5
```

El script `infra/scripts/verify-phase5.sh` valida en vivo:
1. Build y salud de los 18 servicios/jobs de la plataforma.
2. Ejecución completa de `dag_model_training` en Apache Airflow para los 4 modelos piloto (`breast-cancer-classifier`, `breast-cancer-logreg`, `breast-cancer-xgb`, `breast-cancer-mlp-onnx`).
3. Inferencia individual, batch, fan-out paralelo `POST /v1/predict/multi` (`< 30 s`), errores `404`/`422` y evicción LRU en vivo en `runtime-sklearn` (`mlops_worker_cache_evictions_total >= 1`).
4. Flush de `audit-collector` hacia Parquet particionado en MinIO (`inference-logs`) y auditoría de cero credenciales S3/DB en `gateway` y `runtime-*`.
5. Ejecución de `dag_drift_monitoring` en Airflow (Dynamic Task Mapping) sobre tráfico con drift → métricas en Prometheus vía Pushgateway + dashboard en Grafana.
6. `backup.sh` + `restore.sh --verify-drill` (sobre `mlflow_db`, `airflow_db` y los 3 buckets MinIO) y persistencia tras `docker compose down && up -d`.

---

## 5. Pruebas Locales y Troubleshooting

```bash
make lint
make test-unit
make test-integration
```

- **Si `airflow-init` falla por `AIRFLOW_FERNET_KEY`**: asegúrate de tener una clave URL-safe base64 de 32 bytes generada con `python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())'`.
- **Si actualizaste desde Fase 4 conservando `pg_data`**: `airflow-init` crea `airflow_db` automáticamente sin tocar `mlflow_db` ni borrar volúmenes.
- **Si necesitas inspeccionar logs de un servicio**: `docker compose --env-file infra/.env -f infra/docker-compose.yml logs -f <servicio>`.
