# AGENTS.md — Guía de Arquitectura y Convenciones del Repositorio

Este repositorio implementa una plataforma MLOps 100% open source sobre Docker siguiendo un enfoque modular, reproducible e incremental.

## Principios de Arquitectura

1. **Modularidad**: Cada servicio cumple una responsabilidad única y se comunica mediante APIs estándar a través de la red Docker dedicada (`mlops-net`).
2. **Reproducibilidad**:
   - Versiones exactas fijadas en todas las imágenes base de Docker (prohibido usar `:latest`).
   - Dependencias de Python fijadas con versiones exactas en `docker/requirements-*.txt` y `pyproject.toml` / `uv.lock`.
3. **Separación de entornos**:
   - Experimentación (`jupyter`) separada de tracking (`mlflow`), almacenamiento (`minio`, `postgres`) y futuros servicios de entrenamiento e inferencia (`serving`).
4. **Seguridad y manejo de secretos**:
   - Prohibido commitear archivos `.env`, `infra/.env` o credenciales reales en Git.
   - Documentar todas las variables requeridas en `infra/.env.example`.
   - Enlazar todos los puertos publicados al host estrictamente a `127.0.0.1`.
   - Ejecutar contenedores propios con usuarios sin privilegios de `root`.
5. **Proxy de artefactos en MLflow (`--serve-artifacts`)**:
   - MLflow actúa como proxy centralizado de artefactos hacia MinIO usando credenciales S3 dedicadas de mínimos privilegios (`MLFLOW_S3_ACCESS_KEY` / `MLFLOW_S3_SECRET_KEY`), nunca credenciales root.
   - El entorno de experimentación (`jupyter`) solo recibe `MLFLOW_TRACKING_URI=http://mlflow:5000` y **no** debe recibir credenciales `AWS_*` ni `MINIO_*`.
6. **Gestión de recursos y persistencia**:
   - Definir `deploy.resources.limits` en `infra/docker-compose.yml` para cada servicio.
   - Usar volúmenes persistentes nombrados (`pg_data`, `minio_data`) y healthchecks reales en todos los servicios.

## Flujo de Trabajo

- Usar el `Makefile` en la raíz para operar el stack (`make env-init`, `make build`, `make up`, `make down`, `make ps`, `make logs`, `make smoke-test`, `make verify-phase1`).
- Realizar commits pequeños, atómicos y verificables por cada punto completado.
