# Guía de Escalamiento: Entrenamiento con GPU y Serving Horizontal en K3s

Esta guía explica cómo escalar la plataforma MLOps en dos dimensiones independientes:

1. **Escalamiento Vertical / Aceleración por Hardware (GPU)** para el runtime Deep Learning (`runtime-torch-gpu`, perfil `gpu`) y experimentación (`jupyter`, perfil `experimentation`) mediante Docker Compose + NVIDIA Container Toolkit.
2. **Escalamiento Horizontal (K3s / Kubernetes)** para la arquitectura multi-modelo (`gateway`, `runtime-sklearn`, `runtime-gbdt`, `runtime-onnx`, `runtime-torch-gpu`, `audit-collector`, `pushgateway`) en `infra/k8s/multimodel/` mediante `Deployment`, `Service` y `HorizontalPodAutoscaler`.

---

## 1. Habilitar Soporte de GPU NVIDIA (Docker Compose)

### Requisitos Previos

1. Servidor Linux con GPU NVIDIA compatible y driver instalado (`nvidia-smi` operativo en el host).
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) instalado y configurado para Docker:
   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

### Levantar el Stack con Reserva de GPU

Aplica el archivo override `infra/docker-compose.gpu.yml` sobre el `infra/docker-compose.yml` base:

```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml \
  --profile gpu up -d
```

Esto habilita `runtime-torch-gpu` con 1 GPU NVIDIA (`driver: nvidia`, `capabilities: [gpu]`) y opcionalmente `jupyter` bajo `--profile experimentation`, manteniendo intactas todas las reglas base de seguridad, aislamiento en `mlops-net` y límites de recursos.

### Verificar Acceso a GPU dentro de los Contenedores

```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml \
  --profile gpu exec -T runtime-torch-gpu nvidia-smi
```

> **Nota**: en servidores con múltiples GPUs puedes seleccionar una GPU específica sobrescribiendo `NVIDIA_VISIBLE_DEVICES` (por ejemplo `NVIDIA_VISIBLE_DEVICES=0`). Al añadir dependencias CUDA/PyTorch, nunca utilices etiquetas `:latest`: fija versiones exactas compatibles con CUDA en `docker/runtimes/requirements-runtime-torch-gpu.txt` y `docker/runtimes/runtime-dl-torch-gpu.Dockerfile`.

---

## 2. Escalamiento Horizontal de Serving en K3s / Kubernetes

La capa de inferencia FastAPI (`mlops-serving`) es *stateless* y carga su modelo `champion` a través del proxy HTTP `--serve-artifacts` de MLflow, lo que permite escalarla horizontalmente de forma segura sin exponer credenciales de S3/MinIO ni PostgreSQL en los pods de inferencia.

### Resumen de Manifiestos (`infra/k8s/multimodel/`)

- `gateway-deployment.yaml`, `gateway-service.yaml`, `gateway-hpa.yaml`: Gateway FastAPI multi-modelo (`minReplicas: 2`, `maxReplicas: 6`, cero dependencias ML/DL, cero credenciales S3/DB).
- `runtime-sklearn-deployment.yaml`, `runtime-gbdt-deployment.yaml`, `runtime-onnx-deployment.yaml`: Golden Runtimes CPU con `Deployment` + `Service` + `HorizontalPodAutoscaler` (`minReplicas: 1`, `emptyDir` en `/var/lib/mlops/model_cache`, `runAsNonRoot: true`, `capabilities.drop: [ALL]`).
- `runtime-torch-gpu-deployment.yaml`: plantilla GPU con reserva `nvidia.com/gpu: "1"`.
- `audit-collector-deployment.yaml`: recolector Parquet con credenciales vía `secretKeyRef` (`mlops-audit-s3-secret`).
- `pushgateway-deployment.yaml`: `prom/pushgateway:v1.11.0` para métricas de drift de contenedores efímeros `monitoring-evidently`.

### Requisitos Previos en K3s

- Clúster K3s instalado (incluye `metrics-server` por defecto, necesario para HPA).
- MLflow accesible desde el clúster en `http://mlflow.mlops.svc.cluster.local:5000` (ajusta `MLFLOW_TRACKING_URI` en `infra/k8s/multimodel/runtime-*-deployment.yaml` o vía Kustomize/Helm si lo despliegas en otro namespace).
- Crea el Kubernetes `Secret` `mlops-audit-s3-secret` con `AUDIT_S3_ACCESS_KEY` y `AUDIT_S3_SECRET_KEY` para `audit-collector` (y `mlops-dvc-s3-secret` para `KubernetesPodOperator` en Airflow).
- Si el repositorio de imágenes en GHCR es privado, crea un `imagePullSecret` usando un PAT de solo lectura (`read:packages`) y nunca incrustes credenciales en los manifiestos:
  ```bash
  kubectl -n mlops create secret docker-registry ghcr-pull-secret \
    --docker-server=ghcr.io \
    --docker-username="<usuario-github>" \
    --docker-password="<token-read-packages>"
  ```
  Luego referencia `imagePullSecrets: [{ name: ghcr-pull-secret }]` en la especificación del pod.

### Despliegue en K3s

```bash
kubectl create namespace mlops --dry-run=client -o yaml | kubectl apply -f -

kubectl -n mlops apply -f infra/k8s/multimodel/
```

### Actualización a una Nueva Versión Inmutable

Despliega siempre etiquetas inmutables (versión semántica o hash SHA de commit) generadas por `.github/workflows/ci-cd.yml`, nunca `:latest`:

```bash
kubectl -n mlops set image deployment/mlops-gateway \
  gateway=ghcr.io/cbastiasrz/mlops-gateway:<semver-o-sha>
kubectl -n mlops rollout status deployment/mlops-gateway
```

### Comandos de Verificación

```bash
kubectl -n mlops get deploy,svc,hpa,pods -l app.kubernetes.io/part-of=mlops-platform
kubectl -n mlops describe hpa mlops-gateway-hpa
kubectl -n mlops port-forward svc/gateway 8080:8000
# En otra terminal:
curl -fsS http://127.0.0.1:8080/health
```
