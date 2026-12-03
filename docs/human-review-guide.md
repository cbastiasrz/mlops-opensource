# Guía de Revisión Humana (Human-in-the-Loop)

Manual práctico de control de calidad, seguridad y arquitectura para revisar cambios hechos por personas o agentes de IA en esta plataforma MLOps.

---

## 1. Tu rol como revisor

Cuando trabajas con agentes de IA, tu mayor aporte no es teclear cada línea de YAML o Python, sino **definir las reglas de seguridad**, **validar las decisiones de arquitectura** y **comprobar que el sistema funcione de verdad** fuera de los tests simulados.

| Qué puedes delegar a un agente | Qué debes revisar tú siempre |
| --- | --- |
| Escribir `docker-compose.yml`, Dockerfiles, scripts y `Makefile`. | Puertos expuestos, aislamiento de red, límites de RAM/CPU y persistencia real. |
| Código repetitivo de FastAPI, esquemas Pydantic y pruebas unitarias. | Reglas de negocio, validación de entradas, manejo de errores y tests realistas. |
| Lectura de logs, diagnóstico inicial y flujos de CI/CD. | Secretos, permisos *non-root*, versiones fijadas y ausencia de atajos inseguros. |
| Plantillas base de Prometheus, Grafana y Evidently AI. | Umbrales de alerta con sentido de negocio, impacto en latencia y simulacros de respaldo. |

---

## 2. Checklist rápido antes de aprobar cualquier cambio

Revisa estos 4 puntos en cada *pull request* o iteración:

### A. Seguridad y red
- **Puertos solo locales**: ningún servicio en `infra/docker-compose.yml` debe exponerse a `0.0.0.0`. Todo puerto al host debe ir como `127.0.0.1:<puerto>:<puerto>`. Además, `runtime-*`, `audit-collector`, `pushgateway` y `docker-proxy` deben quedarse solo dentro de `mlops-net` (sin sección `ports:`).
- **Secretos fuera de Git**: nunca debe haber contraseñas ni claves S3 escritas en código, Dockerfiles, Compose o `.github/workflows/`. Todo sale de `infra/.env` (ignorado por Git) y se documenta sin valores reales en `infra/.env.example`.
- **Aislamiento de credenciales**:
  - `gateway`, `runtime-*` y `jupyter`: **cero** variables `AWS_*`, `MINIO_*`, `MLFLOW_S3_*`, `DVC_S3_*`, `AUDIT_S3_*` o `POSTGRES_*`.
  - `airflow-webserver` y `airflow-scheduler`: **nunca** reciben `MINIO_ROOT_*` ni `MLFLOW_S3_*`. Las claves de DVC y auditoría se pasan en tiempo de ejecución vía plantillas Jinja (`{{ conn.dvc_s3.* }}`, `{{ conn.audit_s3.* }}`) o Kubernetes `Secret`.
  - `audit-collector`: recibe solo `AUDIT_S3_*` con permiso restringido al bucket `inference-logs`.
- **Contenedores sin `root`**: todos los Dockerfiles propios deben terminar corriendo como `USER appuser` o `USER airflow`.
- **Licencias 100% open source (OSI)**: no introducir software *source-available* (por ejemplo, cero Redis).

### B. Reproducibilidad y versiones
- **Cero etiquetas `:latest`**: toda imagen en Dockerfiles, Compose, catálogo y Kubernetes debe tener versión exacta (ej. `postgres:16.6-bookworm`, `mlops-gateway:0.5.0`).
- **Dependencias fijadas**: todos los `docker/requirements-*.txt` y `docker/runtimes/requirements-*.txt` deben fijar versiones con `==`, y Airflow usa su archivo oficial de *constraints* (`2.10.5`).
- **APIs modernas**: usar *Aliases* en MLflow (`champion`, `staging`) en lugar de *Stages* deprecados, Pydantic v2 y `lifespan` en FastAPI (nunca `@app.on_event`).

### C. Estabilidad y recursos
- **Límites definidos**: todos los servicios en `infra/docker-compose.yml` deben declarar `deploy.resources.limits` calibrados para un equipo de 16 GB de RAM.
- **Healthchecks reales**: usar `healthcheck` con `condition: service_healthy` en `depends_on`, evitando esperas ciegas (`sleep 10`).
- **Volúmenes persistentes**: `pg_data`, `minio_data`, `prometheus_data` y `grafana_data` deben ser volúmenes nombrados para que `make down && make up` no borre datos.

### D. Pruebas reales
- No basta con mocks: además de `make lint`, `make test-unit` y `make test-integration`, ejecuta periódicamente `make verify-phase5` contra contenedores reales.

---

## 3. Qué revisar en cada capa de la plataforma

### Infraestructura base y tracking (PostgreSQL, MinIO, MLflow)
- **Persistencia**: ejecuta `make down && make up` (sin `-v`) y confirma en MLflow (`http://127.0.0.1:5000`) y MinIO (`http://127.0.0.1:9001`) que tus experimentos y modelos siguen intactos.
- **Proxy de artefactos**: verifica que MLflow corra con `--serve-artifacts` y que `jupyter`, `gateway` y `runtime-*` hablen solo con `http://mlflow:5000`, sin credenciales MinIO.

### Datos (DVC) y orquestación (Apache Airflow 2.10.5)
- **Higiene de Git vs. DVC**: revisa `git status` para confirmar que ningún `.csv` o `.parquet` pesado se haya colado en Git; solo deben versionarse los punteros `.dvc`, `dvc.yaml`, `dvc.lock` y `.dvc/config` (sin claves).
- **Airflow limpio**: confirma que `docker/airflow.Dockerfile` no instale librerías de ML (`scikit-learn`, `xgboost`, `torch`, `evidently`) y que los DAGs en `airflow/dags/` no llamen a `BaseHook.get_connection()` al importarse.
- **Compuerta de calidad**: verifica que `src/models/evaluate.py` solo promueva un nuevo modelo a `champion` si cumple los umbrales y supera al modelo vigente.

### Serving multi-modelo (Gateway + Golden Runtimes) y CI/CD
- **Imágenes livianas**: revisa con `docker images` que `mlops-gateway` no contenga librerías ML y que los targets `worker` sean más ligeros que los `trainer` (por ejemplo, `runtime-onnx` worker usa solo `onnxruntime`, sin `onnx` ni `pandas`).
- **Errores controlados**: enviar datos inválidos debe responder HTTP `422` y pedir un modelo inexistente debe responder `404` (nunca `500` ni reiniciar el contenedor).
- **Caché LRU y concurrencia**: comprobar que varios modelos puedan consultarse en paralelo (`/v1/predict/multi`) y que al alcanzar `WORKER_MAX_MODELS_IN_MEMORY` se libere memoria limpiamente.
- **CI/CD**: auditar `.github/workflows/ci-cd.yml` para confirmar que lint y tests corren **antes** de construir, que se valida usuario *non-root* y que las etiquetas publicadas en GHCR son inmutables (`latest=false`).

### Auditoría Parquet, observabilidad, drift y respaldos
- **Latencia protegida**: el envío de eventos hacia `audit-collector` debe ser asíncrono y *fail-open*; si `audit-collector` cae, `/predict` debe seguir respondiendo normal.
- **Drift con sentido de negocio**: revisa `drift_features` y `drift_thresholds` en `models/catalog.yaml` y comprueba con datos alterados que Evidently registre el reporte en MLflow y empuje `mlops_data_drift_detected == 1` a Pushgateway/Prometheus.
- **Respaldos verificados**: no asumas que un backup sirve solo porque se creó el archivo; corre `make backup` y luego `make restore-drill` para comprobar la restauración real en bases temporales.

---

## 4. Señales de alerta típicas de agentes de IA (Red Flags)

Detén el cambio y pide corrección inmediata si ves cualquiera de estos atajos:

- **`chmod 777`** en Dockerfiles o scripts para "arreglar" permisos: debe usarse `chown` con el UID correcto.
- **`network_mode: host`** en servicios de `docker-compose.yml`: rompe el aislamiento de red (solo se permite `build.network: host` en tiempo de compilación si el host lo requiere).
- **`verify=False` o `--insecure`** en peticiones HTTPS: desactiva validación de certificados TLS.
- **`except Exception: pass`**: oculta errores silenciosamente en lugar de registrarlos o fallar de forma controlada.
- **Archivos duplicados o muertos**: por ejemplo `docker-compose.v2.yml`, `train_new.py` o referencias viejas a Prefect/monolitos eliminados.
- **Debilitar tests**: modificar una aserción para que pase el test en vez de arreglar el fallo real en el código.

---

## 5. Checklist "Go / No-Go" antes de cerrar una iteración

Las 5 respuestas deben ser **Sí**:

1. **Arranque limpio**: ¿Puedo levantar todo desde cero con `make env-init && make build && make up` sin pasos ocultos?
2. **Pruebas en verde**: ¿Pasan `make lint`, `make test-unit`, `make test-integration` y (cuando aplica) `make verify-phase5`?
3. **Seguridad intacta**: ¿Revisé `.gitignore`, `infra/.env.example`, puertos en `127.0.0.1` y ausencia de secretos en el diff?
4. **Versiones fijadas**: ¿Cero `:latest` y todas las dependencias fijadas con `==`?
5. **Comprensión real**: ¿Entiendo cómo se conectan los contenedores que cambiaron para poder depurarlos si algo falla mañana?
