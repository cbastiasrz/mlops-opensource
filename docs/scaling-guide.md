# Guía de Escalamiento: GPU y Kubernetes (K3s)

Cuando un solo servidor con CPU ya no alcanza —ya sea porque entrenas redes neuronales pesadas o porque recibes muchas peticiones por segundo— puedes escalar la plataforma en dos direcciones independientes:

1. **Escalamiento vertical con GPU NVIDIA** (Docker Compose + NVIDIA Container Toolkit).
2. **Escalamiento horizontal con varias réplicas** (Kubernetes / K3s + *HorizontalPodAutoscaler*).

---

## 1. Habilitar GPU NVIDIA en Docker Compose

### Requisitos previos en el servidor
1. GPU NVIDIA con el driver de Linux instalado (comprueba que `nvidia-smi` funcione en tu terminal).
2. **NVIDIA Container Toolkit** instalado y registrado como runtime en Docker:
   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

### Levantar el stack con soporte GPU
Combina el archivo base `infra/docker-compose.yml` con la extensión `infra/docker-compose.gpu.yml` y el perfil `gpu`:

```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml \
  --profile gpu up -d
```

Esto levanta el servicio `runtime-torch-gpu` con acceso a 1 GPU NVIDIA (y si agregas `--profile experimentation`, también habilita GPU en JupyterLab).

### Comprobar que el contenedor ve la GPU
```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml \
  --profile gpu exec -T runtime-torch-gpu nvidia-smi
```

> **Estado actual del soporte GPU (importante)**: `runtime-torch-gpu` se incluye hoy como **plantilla lista para extender** (solo target `worker` en `docker/runtimes/runtime-dl-torch-gpu.Dockerfile`, sin target `trainer`, sin modelo piloto en `models/catalog.yaml` y fuera de la matriz CPU de CI/CD). Si tienes varias GPUs, elige cuál usar definiendo `NVIDIA_VISIBLE_DEVICES=0` en `infra/.env`.

---

## 2. Escalamiento horizontal en Kubernetes / K3s

### ¿Por qué es fácil escalar la capa de inferencia?
El **FastAPI Gateway** y los **Golden Runtimes** no guardan estado permanente: descargan los modelos bajo demanda desde MLflow (`--serve-artifacts`) hacia un disco temporal (`emptyDir`) y envían las auditorías a `audit-collector`. Esto permite levantar múltiples réplicas automáticamente según el uso de CPU sin compartir credenciales S3 ni de PostgreSQL en los pods de inferencia.

### Qué manifiestos incluye `infra/k8s/multimodel/`

| Archivo | Qué despliega |
| --- | --- |
| `gateway-deployment.yaml`, `gateway-service.yaml`, `gateway-hpa.yaml` | Gateway FastAPI multi-modelo (`minReplicas: 2`, `maxReplicas: 6`, sin librerías ML ni secretos S3/DB). |
| `runtime-sklearn-deployment.yaml` | Runtime `sklearn` + Service + HPA (`1` a `5` réplicas, caché en `emptyDir`). |
| `runtime-gbdt-deployment.yaml` | Runtime `xgboost` + Service + HPA (`1` a `5` réplicas). |
| `runtime-onnx-deployment.yaml` | Runtime `onnxruntime` + Service + HPA (`1` a `5` réplicas). |
| `runtime-torch-gpu-deployment.yaml` | Plantilla GPU con solicitud `nvidia.com/gpu: "1"`. |
| `audit-collector-deployment.yaml` | Recolector Parquet con credenciales S3 inyectadas mediante `Secret`. |
| `pushgateway-deployment.yaml` | Prometheus Pushgateway (`v1.11.0`) para métricas de drift de pods efímeros. |

Todos los pods cumplen buenas prácticas de seguridad: `runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, límites de CPU/RAM y sondas `readinessProbe` / `livenessProbe`.

### Requisitos previos en tu clúster K3s / Kubernetes
1. **Clúster operativo con `metrics-server`** (K3s lo incluye por defecto; es obligatorio para que funcione el HPA).
2. **Plano de datos/control disponible**: `infra/k8s/multimodel/` cubre la capa de inferencia, auditoría y Pushgateway. PostgreSQL, MinIO, MLflow, Airflow (con `AIRFLOW_EXECUTION_BACKEND=kubernetes`), Prometheus/Grafana y un Ingress con HTTPS/autenticación deben desplegarse en el namespace `mlops` (o ajustando las URLs en los manifiestos).
3. **Crear los `Secret` de S3** (nunca en texto plano dentro de los YAML):
   ```bash
   kubectl create namespace mlops --dry-run=client -o yaml | kubectl apply -f -

   kubectl -n mlops create secret generic mlops-audit-s3-secret \
     --from-literal=AUDIT_S3_ACCESS_KEY="<tu-audit-key>" \
     --from-literal=AUDIT_S3_SECRET_KEY="<tu-audit-secret>"

   kubectl -n mlops create secret generic mlops-dvc-s3-secret \
     --from-literal=DVC_S3_ACCESS_KEY="<tu-dvc-key>" \
     --from-literal=DVC_S3_SECRET_KEY="<tu-dvc-secret>"
   ```
4. *(Solo si tu registro GHCR es privado)* Crear un `imagePullSecret` con un token de solo lectura (`read:packages`):
   ```bash
   kubectl -n mlops create secret docker-registry ghcr-pull-secret \
     --docker-server=ghcr.io \
     --docker-username="<tu-usuario-github>" \
     --docker-password="<token-read-packages>"
   ```
   y añadir `imagePullSecrets: [{ name: ghcr-pull-secret }]` en los `Deployment`.

### Desplegar y verificar en K3s

```bash
# Aplicar todos los manifiestos de serving/auditoría/pushgateway
kubectl -n mlops apply -f infra/k8s/multimodel/

# Ver el estado de pods, servicios y autoescaladores (HPA)
kubectl -n mlops get deploy,svc,hpa,pods -l app.kubernetes.io/part-of=mlops-platform

# Abrir un túnel local temporal hacia el Gateway para probarlo
kubectl -n mlops port-forward svc/gateway 8080:8000
# En otra terminal:
curl -fsS http://127.0.0.1:8080/health
```

### Actualizar a una nueva versión (sin `:latest`)
Usa siempre el tag inmutable (versión semántica o `sha-...`) publicado por GitHub Actions:

```bash
kubectl -n mlops set image deployment/mlops-gateway \
  gateway=ghcr.io/cbastiasrz/mlops-gateway:<semver-o-sha>
kubectl -n mlops rollout status deployment/mlops-gateway
```
