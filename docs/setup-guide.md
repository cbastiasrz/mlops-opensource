# Guía de Instalación y Operación desde Cero

Esta guía documenta paso a paso cómo instalar, configurar, desplegar, verificar y operar la plataforma **MLOps Open Source sobre Docker** desde un clon limpio del repositorio.

La plataforma implementa el ciclo de vida completo de Machine Learning multi-modelo en contenedores aislados sobre la red Docker `mlops-net`: experimentación opcional (**JupyterLab** bajo perfil `experimentation`), tracking y Model Registry (**MLflow** con proxy `--serve-artifacts`), almacenamiento (**PostgreSQL** + **MinIO**), versionado de datos (**DVC**), orquestación agnóstica (**Apache Airflow 2.10.5**), inferencia multi-modelo (**FastAPI Gateway** + **Golden Runtimes** `sklearn`/`gbdt`/`onnx` con caché LRU + *singleflight*), auditoría Parquet (**Audit Collector**), observabilidad (**Prometheus**, **Pushgateway**, **Grafana**, **cAdvisor**, **Node Exporter**), detección de drift (**Evidently AI** aislado) y respaldos verificables.

---

## 1. Requisitos Previos

### Sistema Operativo y Hardware

| Componente | Recomendación Mínima | Notas |
| --- | --- | --- |
| **Sistema Operativo** | Linux (Ubuntu 22.04/24.04, Debian 12 o equivalente) | Recomendado para soporte nativo de Docker, cAdvisor y Node Exporter (`/` y `/proc` montados en solo lectura). |
| **CPU** | 4 vCPU | Los límites combinados de `infra/docker-compose.yml` están calibrados para ejecución local estable. |
| **Memoria RAM** | 16 GB RAM | Calibrado para ejecutar la Fase 5 completa (PostgreSQL, MinIO, MLflow, Apache Airflow 2.10, Gateway, 3 Golden Runtimes, Audit Collector, Pushgateway y stack de observabilidad; Jupyter en perfil opcional `experimentation`). |
| **Almacenamiento** | 100 GB SSD | Espacio para las 10 imágenes CPU, volúmenes persistentes (`pg_data`, `minio_data`, `prometheus_data`, `grafana_data`) y respaldos. |

### Herramientas Requeridas en el Host

Asegúrate de contar con las siguientes utilidades instaladas y accesibles en tu `PATH`:

- **Docker Engine** (con el daemon activo y tu usuario en el grupo `docker` o permisos equivalentes) y **Docker Compose v2** (`docker compose version`).
- **Git** (`git --version`).
- **Python >= 3.11** (`python3 --version`, requerido para pruebas unitarias/integración locales y utilidades de verificación).
- **GNU Make** (`make --version`).
- **curl** (`curl --version`).
- **Opcional (desarrollo local)**: [`uv`](https://docs.astral.sh/uv/) para gestionar entornos Python locales, `pytest` para `make test-integration` y `ruff` para `make lint`.

Verificación rápida de prerrequisitos:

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

### 2.1 Clonar el repositorio

```bash
git clone https://github.com/cbastiasrz/mlops-opensource.git
cd mlops-opensource
```

### 2.2 Crear `infra/.env` desde la plantilla

Inicializa el archivo de variables de entorno usando el target del `Makefile`:

```bash
make env-init
```

Este comando copia `infra/.env.example` hacia `infra/.env` únicamente si todavía no existe (no sobrescribe un archivo ya configurado).

> **Seguridad — Nunca commitear secretos**: `infra/.env`, `.env` y `.dvc/config.local` están ignorados por Git y **nunca** deben subirse al repositorio. Todas las credenciales reales viven exclusivamente en `infra/.env` y se inyectan en tiempo de ejecución.

### 2.3 Personalizar variables críticas en `infra/.env`

Antes de levantar los contenedores, edita `infra/.env` y reemplaza todos los valores de ejemplo (`change_me_*`) por credenciales robustas:

| Variable | Valor por defecto en `.env.example` | Propósito y recomendaciones |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | `change_me_postgres_password` | Contraseña del usuario `POSTGRES_USER` (`mlops`) en PostgreSQL (`mlflow_db` y `prefect_db`). **Cambiar antes del primer arranque** (PostgreSQL solo la inicializa con volumen `pg_data` vacío). |
| `MINIO_ROOT_PASSWORD` | `change_me_minio_root_password` | Contraseña de administrador root de MinIO (`MINIO_ROOT_USER=minioadmin`). Usada solo por `minio`, `minio-init` y scripts de backup/restore. Mínimo 8 caracteres. |
| `MLFLOW_S3_SECRET_KEY` | `change_me_mlflow_s3_secret_key` | Secreto S3 de mínimos privilegios para el usuario `mlflow-service`, restringido únicamente al bucket `mlflow-artifacts` (`infra/scripts/mlflow-s3-policy.json`). |
| `DVC_S3_SECRET_KEY` | `change_me_dvc_s3_secret_key` | Secreto S3 de mínimos privilegios para el usuario `dvc-service`, restringido únicamente al bucket `dvc-storage` (`infra/scripts/dvc-s3-policy.json`). |
| `JUPYTER_TOKEN` | `change_me_jupyter_token` | Token de autenticación para acceder a JupyterLab en `http://127.0.0.1:8888`. |
| `GRAFANA_ADMIN_PASSWORD` | `change_me_grafana_password` | Contraseña del usuario administrador de Grafana (`GRAFANA_ADMIN_USER=admin`). |
| `DRIFT_MONITORING_CRON` | `"0 */6 * * *"` | Expresión cron del flujo de monitoreo de drift con Evidently AI en Prefect. **Mantener siempre entre comillas dobles** para evitar expansión de `*` cuando los scripts cargan `infra/.env` con `source`. |
| `ALERT_WEBHOOK_URL` | *(vacío — opcional)* | URL HTTP opcional (Slack, Discord, Teams o webhook interno) donde el flujo de drift enviará alertas JSON cuando detecte deriva significativa. Si se deja vacía, las alertas se registran únicamente en `monitoring_reports/alerts.jsonl`. |

Otras variables útiles disponibles en `infra/.env`:

- **Puertos locales** (`POSTGRES_PORT`, `MINIO_API_PORT`, `MINIO_CONSOLE_PORT`, `MLFLOW_PORT`, `JUPYTER_PORT`, `PREFECT_PORT`, `SERVING_PORT`, `PROMETHEUS_PORT`, `GRAFANA_PORT`): todos publicados estrictamente en `127.0.0.1`.
- **Serving**: `SERVING_MODEL_NAME=breast-cancer-classifier`, `SERVING_MODEL_ALIAS=champion`, `MODEL_LOAD_MAX_RETRIES=3`, `MODEL_LOAD_RETRY_DELAY_SECONDS=1`, `MODEL_RELOAD_INTERVAL_SECONDS=5`, `SERVING_LOG_LEVEL=INFO`.
- **Auditoría asíncrona y monitoreo**: `INFERENCE_LOG_ENABLED=true`, `INFERENCE_LOG_PATH`, `INFERENCE_LOG_QUEUE_SIZE=2048`, `MONITORING_REPORTS_DIR`, `DRIFT_STATUS_PATH`.

---

## 3. Primer Despliegue Paso a Paso

### Paso 1: Construir las imágenes y levantar el stack

```bash
make build
make up
```

`make build` construye las cuatro imágenes propias del repositorio con versiones fijadas (sin `:latest`):
- `docker/mlflow.Dockerfile` (MLflow Tracking Server)
- `docker/jupyter.Dockerfile` (JupyterLab)
- `docker/training.Dockerfile` (Prefect Worker / entrenamiento + DVC + Evidently)
- `docker/serving.Dockerfile` (FastAPI multi-stage ligero con `mlflow-skinny`)

`make up` levanta todos los servicios en segundo plano sobre la red interna `mlops-net`.

### Paso 2: Verificar el estado de los contenedores

```bash
make ps
```

Espera hasta confirmar que:
- `minio-init` finalizó con estado **`exited (0)`** (creó los buckets `mlflow-artifacts` y `dvc-storage` y los usuarios/políticas S3 de mínimos privilegios).
- `postgres`, `minio`, `mlflow`, `jupyter`, `prefect-server`, `prefect-worker`, `cadvisor`, `node-exporter`, `prometheus` y `grafana` muestran estado **`healthy`**.

> **Nota esperada en el primer arranque**: En una instalación completamente nueva (sin modelos entrenados todavía en MLflow), el servicio `serving` arrancará en **modo degradado** (`HTTP 503` en `/health`) y su healthcheck aparecerá como `unhealthy`/`starting` hasta que exista un modelo con el alias `champion` (Paso 4). Esto es intencional: el contenedor **no entra en crash-loop**, responde `200` en `/health/live` y cargará el modelo automáticamente apenas se promocione el primer `champion`.

### Paso 3: Inicializar los datos versionados con DVC en MinIO

En un clon limpio de Git solo existen los punteros `.dvc` (como `data/raw/breast_cancer.csv.dvc`), mientras que los archivos CSV crudos/procesados (`data/raw/breast_cancer.csv`, `data/processed/`) están excluidos del control de versiones.

Existen dos escenarios:

1. **Arranque en frío (MinIO nuevo y vacío — caso habitual al desplegar desde cero)**:
   Como el bucket `dvc-storage` todavía no contiene el dataset y `data/raw/breast_cancer.csv` no existe en el directorio de trabajo, genera deterministamente el dataset crudo dentro de `prefect-worker` y súbelo al remoto DVC en MinIO:

   ```bash
   docker compose --env-file infra/.env -f infra/docker-compose.yml \
     exec -T prefect-worker python -m src.data.prepare --export-raw

   make dvc-push
   ```

   Esto exporta `data/raw/breast_cancer.csv` (con el mismo hash MD5 registrado en `data/raw/breast_cancer.csv.dvc`), genera los splits iniciales en `data/processed/` y sincroniza los objetos en `s3://dvc-storage` usando exclusivamente las credenciales de mínimos privilegios `DVC_S3_*`.

2. **Entorno con MinIO ya poblado (o tras borrar `data/raw/` localmente)**:
   Si los datos ya fueron publicados previamente en el bucket `dvc-storage` de MinIO, basta descargarlos con:

   ```bash
   make dvc-pull
   ```

### Paso 4: Ejecutar el primer entrenamiento y promocionar el modelo `champion`

Dispara el deployment de entrenamiento registrado automáticamente por `prefect-worker` (`training-pipeline/breast-cancer-training`):

```bash
make prefect-run
```

También puedes dispararlo o seguir su ejecución paso a paso desde la interfaz web de Prefect en `http://127.0.0.1:4200` → **Deployments** → `breast-cancer-training` → **Run**.

El flujo ejecuta automáticamente 4 tareas:
1. `pull-versioned-data`: descarga `data/raw/breast_cancer.csv` desde MinIO vía DVC y extrae trazabilidad (`data_dvc_md5`, `data_sha256`).
2. `clean-and-validate-data`: valida esquema, nulos, finitud y balance de clases, y genera el split estratificado (`data/processed/train.csv` y `test.csv`).
3. `train-and-log-model`: entrena el clasificador, registra métricas (`accuracy`, `f1_macro`, `roc_auc`), firma y artefactos en MLflow vía `--serve-artifacts`, y crea una nueva versión de `breast-cancer-classifier`.
4. `evaluate-and-promote-model`: verifica umbrales mínimos de calidad, asigna el alias `staging` y promociona la versión a `champion` (en el primer entrenamiento inicializa el primer `champion`; en ejecuciones posteriores solo reemplaza `champion` si mejora estrictamente la métrica primaria).

Puedes comprobar el resultado en la UI de MLflow (`http://127.0.0.1:5000` → **Models** → `breast-cancer-classifier`).

### Paso 5: Confirmar salud del servicio de inferencia y probar `/predict` y `/metrics`

Una vez promocionado `breast-cancer-classifier@champion`, el servicio `serving` lo carga automáticamente en segundo plano cada `MODEL_RELOAD_INTERVAL_SECONDS` (5 s por defecto). Si deseas forzar la carga de inmediato:

```bash
curl -fsS -X POST http://127.0.0.1:8000/model/reload
```

Verifica el estado de salud del servicio:

```bash
make serving-health
```

Respuesta esperada (`HTTP 200`):

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "breast-cancer-classifier",
  "model_alias": "champion",
  "model_version": "1",
  "run_id": "...",
  "data_dvc_md5": "5afc23b9622f8f9ffa60824f4e97d0d5",
  "mlflow_tracking_uri": "http://mlflow:5000",
  "error": null
}
```

Prueba una inferencia real contra `POST /predict` (la API acepta tanto nombres canónicos con espacios como `snake_case`):

```bash
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "mean radius": 17.99,
      "mean texture": 10.38,
      "mean perimeter": 122.8,
      "mean area": 1001.0,
      "mean smoothness": 0.1184,
      "mean compactness": 0.2776,
      "mean concavity": 0.3001,
      "mean concave points": 0.1471,
      "mean symmetry": 0.2419,
      "mean fractal dimension": 0.07871,
      "radius error": 1.095,
      "texture error": 0.9053,
      "perimeter error": 8.589,
      "area error": 153.4,
      "smoothness error": 0.006399,
      "compactness error": 0.04904,
      "concavity error": 0.05373,
      "concave points error": 0.01587,
      "symmetry error": 0.03003,
      "fractal dimension error": 0.006193,
      "worst radius": 25.38,
      "worst texture": 17.33,
      "worst perimeter": 184.6,
      "worst area": 2019.0,
      "worst smoothness": 0.1622,
      "worst compactness": 0.6656,
      "worst concavity": 0.7119,
      "worst concave points": 0.2654,
      "worst symmetry": 0.4601,
      "worst fractal dimension": 0.1189
    }
  }'
```

Verifica las métricas expuestas para Prometheus en `GET /metrics`:

```bash
curl -fsS http://127.0.0.1:8000/metrics | head -n 40
```

También puedes explorar la documentación interactiva OpenAPI en `http://127.0.0.1:8000/docs`.

---

## 4. Mapa de Servicios y URLs Locales (`127.0.0.1`)

Por principio de seguridad, todos los puertos expuestos al host están enlazados estrictamente a `127.0.0.1`.

### Servicios Expuestos en el Host

| Servicio (`docker-compose`) | Puerto por defecto | Variable en `infra/.env` | URL / Endpoint Local | Propósito / Acceso |
| --- | --- | --- | --- | --- |
| `grafana` | `3000` | `GRAFANA_PORT` | `http://127.0.0.1:3000` | Dashboards de observabilidad (`mlops-observability`). Credenciales: `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`. |
| `prefect-server` | `4200` | `PREFECT_PORT` | `http://127.0.0.1:4200` | UI y API de Prefect (deployments de entrenamiento y monitoreo de drift). |
| `mlflow` | `5000` | `MLFLOW_PORT` | `http://127.0.0.1:5000` | UI, Tracking API, Model Registry y proxy `--serve-artifacts` hacia MinIO. |
| `postgres` | `5432` | `POSTGRES_PORT` | `127.0.0.1:5432` | Bases de datos `mlflow_db` y `prefect_db` (`POSTGRES_USER` / `POSTGRES_PASSWORD`). |
| `serving` | `8000` | `SERVING_PORT` | `http://127.0.0.1:8000` | API FastAPI (`/health`, `/health/live`, `/predict`, `/predict/batch`, `/model/reload`, `/metrics`, `/docs`). |
| `jupyter` | `8888` | `JUPYTER_PORT` | `http://127.0.0.1:8888` | JupyterLab de experimentación. Autenticación mediante `JUPYTER_TOKEN`. |
| `minio` (S3 API) | `9000` | `MINIO_API_PORT` | `http://127.0.0.1:9000` | API compatible con S3 (`mlflow-artifacts` y `dvc-storage`). |
| `minio` (Console) | `9001` | `MINIO_CONSOLE_PORT` | `http://127.0.0.1:9001` | Consola web de administración de MinIO (`MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD`). |
| `prometheus` | `9090` | `PROMETHEUS_PORT` | `http://127.0.0.1:9090` | Recolección de métricas (cada 10s), targets y reglas de alerta (`infra/prometheus/alert-rules.yml`). |

### Servicios Internos (Solo en la red `mlops-net`)

Estos contenedores no publican puertos al host y se comunican únicamente dentro de `mlops-net`:

| Servicio (`docker-compose`) | Dirección interna | Propósito |
| --- | --- | --- |
| `cadvisor` | `http://cadvisor:8080` | Exporta métricas de CPU, RAM y E/S de contenedores hacia Prometheus. |
| `node-exporter` | `http://node-exporter:9100` | Exporta métricas de CPU, memoria y disco del host hacia Prometheus. |
| `prefect-worker` | *(proceso worker)* | Ejecuta los flujos de entrenamiento y drift en el work pool `mlops-process-pool` como usuario non-root (`trainer`). |
| `minio-init` | *(one-shot, `exit 0`)* | Inicializa de forma idempotente los buckets (`mlflow-artifacts`, `dvc-storage`) y las cuentas/políticas S3 de mínimos privilegios. |

---

## 5. Verificación y Pruebas

### 5.1 Pruebas Rápidas Locales y Linter

Requieren Python >= 3.11 en el host (y las herramientas `ruff` / `pytest` instaladas en tu entorno local para `lint` y `test-integration`):

```bash
make lint              # Ejecuta ruff check sobre src/, pipelines/, monitoring/ y tests/
make test-unit         # Ejecuta pruebas unitarias locales (tests/unit/) con unittest
make test-integration  # Ejecuta pruebas de integración de la API FastAPI (tests/integration/) con pytest
make smoke-test        # Ejecuta src/models/train_baseline.py dentro del contenedor jupyter
```

### 5.2 Verificación End-to-End Incremental (Fases 1 a 4)

Cada fase dispone de un script autónomo de verificación en `infra/scripts/` que valida despliegue, seguridad, aislamiento de credenciales, funcionalidad real y persistencia tras reinicio:

```bash
make verify-phase1  # Infraestructura base, PostgreSQL, MinIO, MLflow proxy, Jupyter aislado y persistencia
make verify-phase2  # DVC push/pull en dvc-storage, Prefect deployment, promoción staging/champion y protección contra regresiones
make verify-phase3  # Imagen multi-stage non-root, /health, /predict, /predict/batch, validación 422, /metrics y resiliencia 503
make verify-phase4  # Prometheus + alertas, Grafana provisionado, logging asíncrono, Evidently drift, backup y restore-drill
```

> **Nota**: Los scripts `verify-phase*.sh` reinician el stack (`docker compose down` sin `-v` seguido de `up -d`) y en Fase 4 generan tráfico sintético para probar la detección de drift. Ejecútalos cuando no haya sesiones activas que necesiten mantenerse sin interrupción.

### 5.3 Comandos de Operación Diaria

```bash
make ps             # Ver estado y healthchecks de todos los servicios
make logs           # Seguir logs combinados en vivo (--tail=100)
make restart        # Reiniciar el stack completo (down + up conservando volúmenes)
make down           # Detener y eliminar contenedores conservando volúmenes persistentes
make serving-health # Consultar GET /health del servicio FastAPI
make dvc-push       # Subir cambios de datasets versionados con DVC a MinIO
make dvc-pull       # Descargar datasets versionados desde MinIO
make prefect-run    # Disparar manualmente una corrida de entrenamiento y promoción
make drift-run      # Disparar manualmente el flujo de monitoreo de drift con Evidently AI
make backup         # Crear respaldo verificado (pg_dump + buckets MinIO + manifest.sha256) en backups/
make restore-drill  # Ejecutar simulacro no destructivo de restauración sobre el último respaldo
```

Para consultar logs de un servicio específico:

```bash
docker compose --env-file infra/.env -f infra/docker-compose.yml logs -f --tail=100 serving
```

---

## 6. Solución de Problemas Frecuentes (Troubleshooting)

### 6.1 `serving` devuelve `HTTP 503` (`status: "degraded"`) en un stack nuevo

- **Causa**: En un despliegue nuevo todavía no existe ninguna versión registrada con el alias `champion` para `breast-cancer-classifier` en MLflow Model Registry (o MLflow estuvo temporalmente inaccesible al arrancar `serving`). Por diseño, `serving` no entra en crash-loop y expone `/health/live` en `200` mientras `/health` y `/predict` responden `503`.
- **Solución**:
  1. Asegúrate de que los datos estén en MinIO (Paso 3 de la sección 3) y ejecuta el entrenamiento inicial:
     ```bash
     make prefect-run
     ```
  2. Espera a que el flujo termine en estado `COMPLETED` (visible en `http://127.0.0.1:4200` o con `docker compose --env-file infra/.env -f infra/docker-compose.yml logs -f prefect-worker`).
  3. El bucle en segundo plano de `serving` recargará el modelo automáticamente cada `MODEL_RELOAD_INTERVAL_SECONDS` (5 s), o puedes forzar la recarga de inmediato:
     ```bash
     curl -fsS -X POST http://127.0.0.1:8000/model/reload
     make serving-health
     ```

### 6.2 Error al ejecutar `source infra/.env` por `DRIFT_MONITORING_CRON` sin comillas

- **Síntoma**: Al correr `make verify-phase*`, `make backup` o `source infra/.env` manualmente en Bash, aparece un error como `*/6: command not found` o expansión inesperada de archivos del directorio actual.
- **Causa**: Si en `infra/.env` la variable `DRIFT_MONITORING_CRON` fue editada sin comillas (por ejemplo `DRIFT_MONITORING_CRON=0 */6 * * *`), Bash interpreta los espacios como separación de comando y los asteriscos `*` como *globbing*.
- **Solución**: Mantén siempre la expresión cron entre comillas dobles en `infra/.env`:
  ```dotenv
  DRIFT_MONITORING_CRON="0 */6 * * *"
  ```

### 6.3 Conflictos de puertos locales en `127.0.0.1`

- **Síntoma**: `make up` falla con un mensaje similar a `Bind for 127.0.0.1:5432 failed: port is already allocated`.
- **Causa**: Otro servicio local (por ejemplo, una instancia de PostgreSQL, Grafana o Jupyter instalada en el host) ya está escuchando en el mismo puerto.
- **Solución**:
  1. Identifica el proceso que ocupa el puerto:
     ```bash
     ss -tulpn | grep -E '3000|4200|5000|5432|8000|8888|9000|9001|9090'
     ```
  2. Ajusta la variable de puerto correspondiente en `infra/.env` (por ejemplo `POSTGRES_PORT=5433`, `MLFLOW_PORT=5001` o `SERVING_PORT=8001`) y vuelve a ejecutar `make up`.
  3. Ten en cuenta que los servicios internos siguen comunicándose por sus puertos internos dentro de `mlops-net`, por lo que cambiar el puerto publicado al host no rompe la comunicación entre contenedores. Si cambias `SERVING_PORT`, pásalo al usar `make serving-health`:
     ```bash
     SERVING_PORT=8001 make serving-health
     ```

### 6.4 Permisos en volúmenes y contenedores non-root (UID `1000` / `10001`)

- **Síntoma**: Errores `Permission denied` al escribir en `data/`, `notebooks/` o en los volúmenes compartidos `inference_logs` / `monitoring_reports`.
- **Causa**: Por seguridad, los contenedores propios no corren como `root`:
  - `prefect-worker` corre como `trainer` (`UID=1000`, `GID=1000`, configurable en build con `TRAINER_UID` / `TRAINER_GID`).
  - `serving` corre como `appuser` (`UID=1000`, `GID=1000`, configurable en build con `APP_UID` / `APP_GID`).
  - `jupyter` (`jovyan`) y `mlflow` (`mlflow`) corren con `UID=10001`, `GID=10001`.
- **Solución**:
  1. Verifica el UID/GID de tu usuario local con `id -u` y `id -g`.
  2. Si tu usuario del host no usa UID `1000` y `prefect-worker` no puede escribir en `data/`, ajusta permisos del directorio montado o reconstruye con tus build-args (`--build-arg TRAINER_UID=$(id -u) --build-arg TRAINER_GID=$(id -g)`).
  3. Para `notebooks/` (montado en `jupyter` con UID `10001`), asegúrate de que el directorio tenga permisos de escritura adecuados si necesitas crear o guardar notebooks desde JupyterLab.
  4. Para los volúmenes nombrados `inference_logs` y `monitoring_reports`, ambos contenedores (`serving` y `prefect-worker`) comparten UID `1000` y crean los directorios con propietario correcto al construir la imagen; si fueron creados con permisos corruptos previamente, recréalos con limpieza controlada.

### 6.5 Limpieza controlada: conservar volúmenes vs. reinicio total desde cero

- **Detener el stack conservando todos los datos (recomendado en operación diaria)**:
  ```bash
  make down
  ```
  Conserva los 6 volúmenes nombrados (`pg_data`, `minio_data`, `prometheus_data`, `grafana_data`, `inference_logs`, `monitoring_reports`), manteniendo experimentos, modelos, datasets DVC, historial de Prefect y métricas.

- **Reinicio destructivo desde cero (elimina volúmenes y todos los datos persistentes)**:
  > **Advertencia**: El siguiente comando **borra irreversiblemente** todas las bases de datos PostgreSQL, artefactos/datasets de MinIO, dashboards guardados, logs de inferencia y series de Prometheus. Realiza un `make backup` antes si necesitas conservar datos.

  ```bash
  docker compose --env-file infra/.env -f infra/docker-compose.yml down -v
  ```

  Después de un `down -v`, repite los pasos de la [Sección 3](#3-primer-despliegue-paso-a-paso) (incluyendo la inicialización de datos en MinIO y el primer `make prefect-run`).

---

## 7. Referencias Cruzadas

- [README.md](../README.md): Visión general de la plataforma y detalle arquitectónico por fase (Fases 1 a 4).
- [Guía de Integración de Nuevos Modelos](model-integration-guide.md): Cómo adaptar datasets, pipelines de entrenamiento, reglas de promoción, esquemas Pydantic y monitoreo de drift para nuevos modelos.
- [Runbook de Respaldo y Restauración](backup-restore.md): Procedimientos de `backup.sh`, simulacros `--verify-drill` y recuperación ante desastres (DR).
- [Guía de Escalamiento (GPU y K3s)](scaling-guide.md): Habilitación de GPUs NVIDIA con `infra/docker-compose.gpu.yml` y escalamiento horizontal de `serving` en Kubernetes/K3s (`infra/k8s/`).
- [AGENTS.md](../AGENTS.md): Principios de arquitectura, convenciones de seguridad y reglas del repositorio.
