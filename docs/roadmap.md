# Roadmap de la Plataforma MLOps Open Source

Esta guía explica **qué es esta plataforma**, **para qué sirve cada herramienta** (en lenguaje simple), cómo evolucionó desde un prototipo básico hasta una arquitectura multi-modelo completa y qué mejoras quedan por delante.

---

## 1. ¿Qué problema resuelve esta plataforma?

Entrenar un modelo de Machine Learning en un notebook es solo el comienzo. Para usarlo de verdad en producción necesitas:
- Guardar experimentos, métricas y versiones del modelo sin perder nada.
- Versionar los datos de entrenamiento sin subir archivos pesados a Git.
- Automatizar el entrenamiento y decidir con reglas claras qué modelo pasa a producción.
- Servir varios modelos a la vez (incluso con librerías distintas) a través de una API rápida y estable.
- Vigilar si el sistema funciona bien y si los datos reales cambian con el tiempo (*data drift*).
- Hacer respaldos comprobados para no perder tu trabajo ante una falla.

Todo esto corre en **contenedores Docker** aislados usando **100% software open source** (licencias OSI, sin dependencias propietarias ni *source-available*).

### Principios clave del diseño
- **Una tarea por servicio**: cada herramienta hace un solo trabajo y se comunica por HTTP dentro de una red privada (`mlops-net`).
- **Todo reproducible**: las imágenes Docker y librerías de Python tienen versiones exactas fijadas (nunca `:latest`).
- **Entrenamiento separado de inferencia**: las imágenes que sirven predicciones son livianas y no cargan herramientas pesadas de entrenamiento.
- **Seguridad por defecto**: los contenedores propios corren sin privilegios de `root`, las contraseñas viven fuera de Git (`infra/.env`) y los servicios de predicción nunca reciben claves de base de datos ni de almacenamiento S3.

---

## 2. Mapa de herramientas (para qué sirve cada una)

Si estás conociendo estas tecnologías, esta tabla resume el rol de cada pieza:

| Capa | Herramienta | ¿Qué hace en palabras simples? |
| --- | --- | --- |
| **Almacenamiento de archivos (S3)** | **MinIO** | Un "disco en la nube" local compatible con AWS S3. Guarda modelos, datasets versionados y logs de predicciones en 3 *buckets* separados. |
| **Base de datos** | **PostgreSQL 16** | Guarda los metadatos estructurados: historial de experimentos de MLflow (`mlflow_db`) y estado de tareas de Airflow (`airflow_db`). |
| **Tracking y registro de modelos** | **MLflow** | Lleva la bitácora de entrenamientos (parámetros, métricas, artefactos) y gestiona el *Model Registry* con alias como `staging` y `champion`. |
| **Versionado de datos** | **DVC** | Funciona como "Git para datasets". Git guarda solo un puntero liviano (`.dvc`) y DVC sube/baja los archivos reales desde MinIO. |
| **Orquestación** | **Apache Airflow 2.10** | Programa y ejecuta flujos automáticos (entrenar modelos, medir drift) lanzando contenedores aislados, sin instalar librerías de ML dentro de Airflow. |
| **Puerta de entrada (API)** | **FastAPI Gateway** | Recibe las peticiones HTTP de los clientes, valida los datos de entrada contra el catálogo y reenvía cada consulta al runtime correcto. |
| **Motores de inferencia** | **Golden Runtimes** | Contenedores especializados por framework (`sklearn`, `xgboost`, `onnxruntime`, plantilla `torch-gpu`) con caché LRU para cargar modelos bajo demanda. |
| **Auditoría de predicciones** | **Audit Collector** | Recibe en segundo plano las predicciones realizadas y las guarda en archivos Parquet particionados en MinIO, sin frenar la respuesta al usuario. |
| **Detección de drift** | **Evidently AI** | Compara los datos de entrenamiento contra los datos recientes de producción para avisar si las distribuciones cambiaron. |
| **Métricas y dashboards** | **Prometheus + Pushgateway + Grafana** | Recolectan métricas de latencia, errores, caché, drift y uso de CPU/RAM (vía `cAdvisor` y `Node Exporter`) y las muestran en gráficos. |
| **Experimentación** *(opcional)* | **JupyterLab** | Entorno interactivo de notebooks para explorar datos y registrar pruebas en MLflow (se levanta solo cuando lo necesitas). |

---

## 3. Estructura actual del repositorio

```text
├── AGENTS.md                   # Reglas de arquitectura y seguridad del proyecto
├── Makefile                    # Atajos simples para operar todo (make up, make backup, etc.)
├── models/
│   └── catalog.yaml            # Catálogo declarativo de modelos, esquemas y umbrales
├── airflow/
│   └── dags/                   # Flujos automáticos (entrenamiento, drift, plantilla batch)
├── docker/
│   ├── *.Dockerfile            # Imágenes base (gateway, audit-collector, airflow, mlflow, jupyter)
│   └── runtimes/               # Golden Runtimes (targets worker y trainer) + monitoring-evidently
├── infra/
│   ├── docker-compose.yml      # Stack completo local (18 servicios/jobs)
│   ├── docker-compose.gpu.yml  # Extensión opcional para GPU NVIDIA
│   ├── .env.example            # Plantilla de variables de entorno (sin secretos reales)
│   ├── k8s/multimodel/         # Manifiestos Kubernetes/K3s para serving y observabilidad
│   ├── prometheus/             # Configuración de scraping y reglas de alerta
│   ├── grafana/                # Datasource y dashboard provisionados automáticamente
│   └── scripts/                # Inicialización, backup/restore y verificación end-to-end
├── monitoring/
│   ├── evidently/              # Detección de drift y envío de alertas/webhooks
│   └── dashboards/             # Dashboard JSON de Grafana
├── src/
│   ├── common/                 # Catálogo, contratos Pydantic y preprocesamiento compartido
│   ├── data/                   # Validación, limpieza y partición de datos
│   ├── models/                 # Entrenadores CLI (RF, LogReg, XGBoost, MLP-ONNX) y promoción
│   ├── gateway/                # API Gateway multi-modelo
│   ├── runtime/                # Worker genérico con caché LRU L1/L2 + singleflight
│   └── audit_collector/        # Escritor de auditoría Parquet hacia MinIO
├── tests/
│   ├── unit/                   # Pruebas unitarias rápidas (infra, catálogo, caché, DAGs)
│   └── integration/            # Pruebas de integración Gateway + Runtimes + Audit + Drift
└── docs/                       # Guías operativas y de arquitectura
```

---

## 4. Evolución completada (Fases 1 a 5)

| Fase | Estado | Qué se construyó |
| --- | --- | --- |
| **Fase 1: Base y Tracking** | Completada | PostgreSQL, MinIO con usuario de mínimos privilegios, MLflow con proxy `--serve-artifacts` y JupyterLab aislado en `mlops-net`. |
| **Fase 2: Datos y Orquestación** | Completada *(evolucionada en Fase 5)* | Versionado de datasets con DVC sobre `dvc-storage`, módulos limpios en `src/` y promoción automática `staging` / `champion` con compuerta de calidad. |
| **Fase 3: Serving y CI/CD** | Completada *(evolucionada en Fase 5)* | API FastAPI con validación estricta Pydantic v2, Dockerfiles *multi-stage* *non-root*, pruebas automatizadas y publicación en GHCR sin `:latest`. |
| **Fase 4: Observabilidad y Respaldos** | Completada *(evolucionada en Fase 5)* | Prometheus, Grafana, cAdvisor, Node Exporter, detección de drift con Evidently AI, respaldos verificables (`backup.sh` / `restore.sh --verify-drill`) y soporte GPU/K8s. |
| **Fase 5: Multi-Modelo + Airflow** | **Estado actual** | Gateway HTTP único + 3 Golden Runtimes CPU (4 modelos piloto con caché LRU + *singleflight*), reemplazo limpio de Prefect por Apache Airflow 2.10.5, Audit Collector Parquet, Pushgateway y CI/CD de 10 imágenes CPU. |

---

## 5. Limitaciones actuales y próximos pasos (Backlog)

Estas son las capacidades que todavía no están cubiertas y forman el roadmap futuro:

1. **Seguridad de borde para producción**: incorporar un *reverse proxy* / API Gateway (por ejemplo, Caddy, Nginx o Ingress en Kubernetes) con HTTPS, autenticación y *rate limiting* antes de exponer servicios fuera de `127.0.0.1` (especialmente Gateway, MLflow y Prometheus).
2. **Notificaciones operativas completas**: añadir **Alertmanager** conectado a Prometheus para enviar alertas de latencia, errores 5xx y caída de caché hacia Slack/correo/PagerDuty (hoy solo el job de drift envía webhook directo si defines `ALERT_WEBHOOK_URL`).
3. **Más tipos de modelos y datos**: extender `models/catalog.yaml` y los adaptadores para soportar regresión, variables categóricas, texto e imágenes (hoy está limitado a clasificación tabular numérica).
4. **Inferencia batch real**: completar la lógica real de lectura/escritura Parquet en `airflow/dags/dag_batch_inference.py` (actualmente es una plantilla base).
5. **Soporte GPU de punta a punta**: agregar target `trainer` y un modelo piloto en `runtime-dl-torch-gpu` e integrarlo en CI/CD con runners adecuados.
6. **Plano de control completo en Kubernetes**: complementar `infra/k8s/multimodel/` con manifiestos/Helm para PostgreSQL, MinIO, MLflow, Airflow, Secrets e Ingress, además de compactación periódica de archivos Parquet pequeños.
