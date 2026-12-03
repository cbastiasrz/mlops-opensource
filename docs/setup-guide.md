# Guía de Instalación y Primer Uso (Desde Cero)

Esta guía te lleva paso a paso para instalar, arrancar y probar toda la plataforma MLOps en tu computadora o servidor Linux, incluso si es tu primera vez usando **Docker Compose**, **MLflow**, **DVC**, **Apache Airflow** o **Grafana**.

---

## 1. ¿Qué vas a levantar?

Al ejecutar un par de comandos, Docker creará una red privada (`mlops-net`) con todos los servicios conectados entre sí:
- **Almacenamiento**: PostgreSQL (metadatos) y MinIO (archivos tipo S3).
- **MLflow**: interfaz web para ver experimentos, métricas y modelos registrados.
- **Apache Airflow**: orquestador que entrena modelos y mide *data drift* automáticamente.
- **FastAPI Gateway + 3 Golden Runtimes**: una sola API HTTP (`:8000`) que enruta predicciones a motores aislados de `scikit-learn`, `XGBoost` y `ONNXRuntime`.
- **Auditoría y Observabilidad**: `audit-collector` (guarda predicciones en Parquet), `pushgateway`, `prometheus`, `grafana`, `cadvisor` y `node-exporter`.
- **JupyterLab** *(opcional)*: solo se enciende si lo pides explícitamente.

---

## 2. Requisitos previos

### Hardware recomendado
- **Sistema operativo**: Linux (Ubuntu 22.04/24.04, Debian 12 o equivalente).
- **CPU**: 4–8 vCPU.
- **RAM**: 16 GB recomendados para correr todo el stack a la vez.
- **Disco**: ~100 GB SSD (para las imágenes Docker, volúmenes persistentes y respaldos).

### Herramientas instaladas en tu máquina
Comprueba que estos comandos respondan correctamente:

```bash
docker --version
docker compose version
git --version
python3 --version
make --version
curl --version
```

---

## 3. Paso 1: Clonar el proyecto y crear `infra/.env`

```bash
git clone https://github.com/cbastiasrz/mlops-opensource.git
cd mlops-opensource
make env-init
```

¿Qué hace `make env-init`?
- Copia la plantilla `infra/.env.example` a `infra/.env` (que está ignorado por Git para no filtrar contraseñas).
- Genera automáticamente una clave segura `AIRFLOW_FERNET_KEY` (necesaria para que Airflow cifre sus conexiones en PostgreSQL).

> **Importante**: abre `infra/.env` antes del primer arranque y cambia las contraseñas de ejemplo (`change_me_*`) si vas a usar un servidor compartido. **Nunca subas `infra/.env` a Git.**

### Variables más útiles en `infra/.env`

| Variable | Qué controla | Valor por defecto |
| --- | --- | --- |
| `MLOPS_IMAGE_TAG` | Versión exacta de las imágenes construidas localmente (nunca `:latest`). | `0.5.0` |
| `GATEWAY_PORT` | Puerto local donde responde la API de predicciones. | `8000` |
| `AIRFLOW_PORT` / `MLFLOW_PORT` / `GRAFANA_PORT` | Puertos locales de las interfaces web. | `8080` / `5000` / `3000` |
| `WORKER_MAX_MODELS_IN_MEMORY` | Cuántos modelos mantiene en RAM cada runtime antes de liberar el menos usado (caché LRU). | `5` |
| `AIRFLOW_EXECUTION_BACKEND` | `docker` para tu PC/Compose o `kubernetes` para un clúster K3s/K8s. | `docker` |
| `DRIFT_MONITORING_CRON` | Cada cuánto corre el chequeo automático de drift (mantener entre comillas). | `"0 */6 * * *"` |
| `ALERT_WEBHOOK_URL` | URL opcional (ej. Slack) para recibir avisos cuando se detecta drift. | *(vacío)* |

---

## 4. Paso 2: Construir y levantar la plataforma

```bash
# 1. Construye las imágenes del stack y los contenedores de entrenamiento/monitoreo
make build

# 2. Inicia todos los servicios en segundo plano
make up

# 3. Revisa que todos estén "healthy" (puede tardar 30–60 s la primera vez)
make ps
```

*(Opcional)* Si quieres usar notebooks interactivos en **JupyterLab**:

```bash
docker compose --env-file infra/.env -f infra/docker-compose.yml --profile experimentation up -d jupyter
```

### ¿Dónde entro a ver cada interfaz web?

Por seguridad, todos los puertos se publican **solo en tu máquina local (`127.0.0.1`)**:

| Herramienta | Dirección en tu navegador | Usuario / Clave (definidos en `infra/.env`) |
| --- | --- | --- |
| **API Gateway (Swagger UI)** | `http://127.0.0.1:8000/docs` | Sin login local |
| **Apache Airflow** | `http://127.0.0.1:8080` | `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` |
| **MLflow** | `http://127.0.0.1:5000` | Sin login local |
| **Grafana** | `http://127.0.0.1:3000` | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` |
| **Prometheus** | `http://127.0.0.1:9090` | Sin login local |
| **MinIO Console** | `http://127.0.0.1:9001` | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` |
| **JupyterLab** *(si lo activaste)* | `http://127.0.0.1:8888` | `JUPYTER_TOKEN` |

*(Los servicios `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `audit-collector`, `pushgateway` y `docker-proxy` son internos: solo hablan entre sí dentro de `mlops-net`.)*

---

## 5. Paso 3: Tu primer flujo completo (entrenar, predecir y monitorear)

Ejecuta estos comandos en orden para ver toda la plataforma trabajando en conjunto:

```bash
# 1. Sube el dataset versionado con DVC al bucket dvc-storage de MinIO
make dvc-push

# 2. Entrena los 4 modelos piloto vía Apache Airflow y promueve los campeones en MLflow
make airflow-train
```

Abre Airflow en `http://127.0.0.1:8080` y espera a que el DAG `dag_model_training` termine en verde (verás 4 tareas: `breast-cancer-classifier`, `breast-cancer-logreg`, `breast-cancer-xgb` y `breast-cancer-mlp-onnx`).

Cuando termine, verifica el Gateway y lista los modelos activos:

```bash
make serving-health
curl -fsS http://127.0.0.1:8000/v1/models
```

Ahora prueba una **predicción real** (o hazlo visualmente desde `http://127.0.0.1:8000/docs`):

```bash
curl -fsS -X POST http://127.0.0.1:8000/v1/models/breast-cancer-classifier/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "mean radius": 17.99, "mean texture": 10.38, "mean perimeter": 122.8,
      "mean area": 1001.0, "mean smoothness": 0.1184, "mean compactness": 0.2776,
      "mean concavity": 0.3001, "mean concave points": 0.1471, "mean symmetry": 0.2419,
      "mean fractal dimension": 0.07871, "radius error": 1.095, "texture error": 0.9053,
      "perimeter error": 8.589, "area error": 153.4, "smoothness error": 0.006399,
      "compactness error": 0.04904, "concavity error": 0.05373, "concave points error": 0.01587,
      "symmetry error": 0.03003, "fractal dimension error": 0.006193, "worst radius": 25.38,
      "worst texture": 17.33, "worst perimeter": 184.6, "worst area": 2019.0,
      "worst smoothness": 0.1622, "worst compactness": 0.6656, "worst concavity": 0.7119,
      "worst concave points": 0.2654, "worst symmetry": 0.4601, "worst fractal dimension": 0.1189
    }
  }'
```

Por último, prueba el monitoreo de drift y un respaldo verificado:

```bash
# Ejecuta Evidently AI sobre las predicciones registradas en MinIO
make airflow-drift

# Crea un respaldo completo y comprueba que se puede restaurar sin tocar producción
make backup
make restore-drill
```

---

## 6. Verificación automática de punta a punta

Si quieres que un solo script pruebe toda la plataforma automáticamente (build, entrenamiento de los 4 modelos, predicción en paralelo, caché LRU, auditoría Parquet, drift, Prometheus/Grafana, backup/restore y reinicio con persistencia):

```bash
make verify-phase5
```

*(Nota: los atajos `make verify-phase2`, `verify-phase3` y `verify-phase4` se mantienen por compatibilidad y delegan automáticamente a `verify-phase5`.)*

Para correr solo las pruebas rápidas de código (sin levantar Docker):

```bash
make lint
make test-unit
make test-integration
```

---

## 7. Problemas frecuentes (Troubleshooting)

- **`airflow-init` falla por `AIRFLOW_FERNET_KEY`**: revisa `infra/.env`. Si aún dice `REPLACE_WITH_VALID_FERNET_KEY_VIA_MAKE_ENV_INIT`, genera una clave válida con:
  ```bash
  python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())'
  ```
  y pégala en `AIRFLOW_FERNET_KEY`.
- **La primera predicción tarda unos segundos y las siguientes son instantáneas**: es normal. En la primera llamada (*cold start*), el runtime descarga el modelo desde MLflow a su caché local; las llamadas posteriores usan el modelo ya cargado en memoria.
- **Un servicio no arranca o aparece `unhealthy`**: inspecciona sus logs en vivo:
  ```bash
  docker compose --env-file infra/.env -f infra/docker-compose.yml logs -f <nombre-del-servicio>
  ```
- **Quiero apagar todo sin perder datos**: usa `make down` (conserva PostgreSQL, MinIO, Prometheus y Grafana). **Evita** `docker compose down -v`, porque `-v` borra los volúmenes con tus datos.
