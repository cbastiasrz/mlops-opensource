# Plataforma MLOps Open Source sobre Docker y Kubernetes

Plataforma MLOps **100% open source (licencias OSI)**, modular y reproducible para **versionar datos, entrenar, evaluar, servir múltiples modelos en paralelo, auditar predicciones y detectar *data drift***, todo en contenedores aislados.

---

## ¿Qué hace cada pieza? (Resumen rápido)

Si estás comenzando con estas tecnologías, así se divide la plataforma:

| Pieza | Herramienta | Para qué sirve |
| --- | --- | --- |
| **Almacenamiento** | **PostgreSQL 16 + MinIO (S3)** | Guarda metadatos (`mlflow_db`, `airflow_db`) y archivos en 3 *buckets* (`mlflow-artifacts`, `dvc-storage`, `inference-logs`). |
| **Versionado de datos** | **DVC** | Controla versiones de datasets pesados en MinIO sin subir `.csv` a Git. |
| **Experimentos y modelos** | **MLflow (`--serve-artifacts`)** | Registra métricas/artefactos y gestiona versiones con alias `staging` y `champion`. |
| **Orquestación** | **Apache Airflow 2.10.5** | Automatiza entrenamiento (`dag_model_training`) y monitoreo de drift (`dag_drift_monitoring`) lanzando contenedores aislados. |
| **API de predicciones** | **FastAPI Gateway + Golden Runtimes** | Un solo endpoint (`:8000`) enruta tráfico a motores aislados (`sklearn`, `xgboost`, `onnxruntime`, plantilla `torch-gpu`) con caché LRU + *singleflight*. |
| **Auditoría y Drift** | **Audit Collector + Evidently AI** | Guarda predicciones en Parquet particionado sin frenar la API y detecta cambios en los datos reales. |
| **Observabilidad** | **Prometheus + Pushgateway + Grafana** | Mide latencia, errores, caché LRU, drift y uso de CPU/RAM (`cAdvisor` y `Node Exporter`). |
| **Experimentación** *(opcional)* | **JupyterLab** | Notebooks interactivos bajo `--profile experimentation`. |

---

## Inicio rápido (en 6 comandos)

```bash
# 1. Crear infra/.env (genera automáticamente AIRFLOW_FERNET_KEY)
make env-init

# 2. Construir imágenes del stack y contenedores de entrenamiento/monitoreo
make build

# 3. Levantar toda la plataforma en segundo plano
make up

# 4. Subir el dataset versionado con DVC hacia MinIO
make dvc-push

# 5. Entrenar y promover los 4 modelos piloto vía Apache Airflow
make airflow-train

# 6. Verificar salud del Gateway y listar modelos listos para predecir
make serving-health
curl -fsS http://127.0.0.1:8000/v1/models
```

> ¿Prefieres validar todo automáticamente de punta a punta? Ejecuta **`make verify-phase5`**.

---

## Guías y documentación

| Guía | Qué encontrarás ahí |
| --- | --- |
| [Guía de Instalación y Primer Uso](docs/setup-guide.md) | Requisitos, configuración de `infra/.env`, primer flujo completo con `curl` y solución de problemas. |
| [Tecnologías e Integración de Repos Externos](docs/technologies-and-repo-integration.md) | Explicación simple de cada tecnología del stack y los 3 flujos paso a paso para integrar un repo externo con modelos. |
| [Roadmap y Mapa de Herramientas](docs/roadmap.md) | Explicación simple de cada herramienta, estructura real del repo, fases completadas y próximos pasos. |
| [Guía de Integración de Modelos](docs/model-integration-guide.md) | Cómo agregar un modelo nuevo en `models/catalog.yaml`, usar `/v1/predict/multi` o integrar un repo externo. |
| [Respaldo y Restauración](docs/backup-restore.md) | Cómo crear backups (`make backup`), probarlos sin riesgo (`make restore-drill`) y recuperar ante desastres. |
| [Guía de Escalamiento (GPU / K3s)](docs/scaling-guide.md) | Cómo habilitar GPU NVIDIA en Compose y escalar horizontalmente en K3s/Kubernetes con HPA. |
| [Arquitectura Multi-Modelo y Airflow (Fase 5)](docs/phase5-multimodel-airflow-plan.md) | Detalle técnico del Gateway, Golden Runtimes, caché LRU, Audit Collector Parquet y presupuesto de recursos. |
| [Guía de Revisión Humana (Human-in-the-Loop)](docs/human-review-guide.md) | Checklist práctico de seguridad, reproducibilidad y señales de alerta al revisar cambios o trabajo de agentes de IA. |
| [Convenciones del Repositorio](AGENTS.md) | Reglas de arquitectura, seguridad y flujo de trabajo del proyecto. |

---

## Interfaces locales (`127.0.0.1`)

Por seguridad, ningún puerto se expone a internet (`0.0.0.0`); todo queda enlazado solo a tu equipo local:

| Servicio | URL Local |
| --- | --- |
| **Multi-Model FastAPI Gateway (Swagger UI)** | `http://127.0.0.1:8000/docs` |
| **Apache Airflow UI / API** | `http://127.0.0.1:8080` |
| **MLflow Tracking & Model Registry** | `http://127.0.0.1:5000` |
| **Grafana** | `http://127.0.0.1:3000` |
| **Prometheus** | `http://127.0.0.1:9090` |
| **MinIO Console** | `http://127.0.0.1:9001` |
| **MinIO S3 API** | `http://127.0.0.1:9000` |
| **PostgreSQL** | `127.0.0.1:5432` |
| **JupyterLab** *(opcional, perfil `experimentation`)* | `http://127.0.0.1:8888` |

*(Los servicios `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `audit-collector`, `pushgateway` y `docker-proxy` son internos en la red `mlops-net`.)*

---

## Comandos principales del `Makefile`

```bash
# Ciclo de vida del stack
make env-init          # Crea infra/.env desde infra/.env.example con Fernet key válida
make build             # Construye todas las imágenes base y de jobs (trainers y monitoring)
make up                # Levanta el stack completo en segundo plano
make down              # Detiene los contenedores conservando todos los volúmenes de datos
make restart           # Reinicia el stack (down + up)
make ps                # Muestra el estado de cada contenedor
make logs              # Sigue los logs en vivo

# Datos, entrenamiento, serving y monitoreo
make dvc-push          # Sube datasets versionados con DVC hacia MinIO (dvc-storage)
make dvc-pull          # Descarga datasets versionados con DVC desde MinIO
make airflow-train     # Dispara dag_model_training en Airflow (4 modelos piloto)
make airflow-drift     # Dispara dag_drift_monitoring en Airflow (Evidently + Pushgateway)
make serving-health    # Verifica el endpoint /health del Gateway multi-modelo
make smoke-test        # Ejecuta src/models/train_baseline.py dentro de JupyterLab

# Respaldos y pruebas
make backup            # Respalda PostgreSQL (mlflow_db, airflow_db) y los 3 buckets MinIO
make restore-drill     # Simulacro no destructivo de restauración sobre el último respaldo
make lint              # Revisa el estilo de código con Ruff
make test-unit         # Ejecuta pruebas unitarias
make test-integration  # Ejecuta pruebas de integración multi-modelo
make verify-phase1     # Verificación end-to-end del núcleo base (MLflow + MinIO + Jupyter)
make verify-phase5     # Verificación end-to-end completa de toda la plataforma
```

---

## Endpoints principales de la API (`http://127.0.0.1:8000`)

| Endpoint | Método | Qué hace |
| --- | --- | --- |
| `/v1/models` | `GET` | Lista los modelos habilitados en `models/catalog.yaml`. |
| `/v1/models/{model_name}/predict` | `POST` | Predicción individual (`200`, `404`, `422`, `503`, `504`). |
| `/v1/models/{model_name}/predict/batch` | `POST` | Predicción por lotes (hasta `max_batch_size`). |
| `/v1/predict/multi` | `POST` | Predicción en paralelo sobre varios modelos (`200` todos ok, `207` éxito parcial). |
| `/v1/models/{model_name}/reload` | `POST` | Fuerza la recarga del alias `@champion` en el runtime propietario. |
| `/health` / `/health/live` / `/metrics` | `GET` | Salud agregada, liveness y métricas Prometheus. |
