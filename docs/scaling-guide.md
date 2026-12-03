# Guía de Escalamiento: Entrenamiento con GPU y Serving Horizontal en K3s

Esta guía explica cómo escalar la plataforma MLOps en dos dimensiones independientes:

1. **Escalamiento Vertical / Aceleración por Hardware (GPU)** para experimentación (`jupyter`) y entrenamiento automatizado (`prefect-worker`) mediante Docker Compose + NVIDIA Container Toolkit.
2. **Escalamiento Horizontal (K3s / Kubernetes)** para inferencia *stateless* (`mlops-serving`) mediante manifiestos `Deployment`, `Service` y `HorizontalPodAutoscaler`.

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
  -f infra/docker-compose.gpu.yml up -d
```

Esto reserva 1 GPU NVIDIA (`driver: nvidia`, `capabilities: [gpu]`) tanto para `prefect-worker` como para `jupyter`, manteniendo intactas todas las reglas base de seguridad, aislamiento en `mlops-net` y límites de recursos.

### Verificar Acceso a GPU dentro de los Contenedores

```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml \
  exec -T prefect-worker nvidia-smi
```

> **Nota**: en servidores con múltiples GPUs puedes seleccionar una GPU específica sobrescribiendo `NVIDIA_VISIBLE_DEVICES` (por ejemplo `NVIDIA_VISIBLE_DEVICES=0`). Al añadir dependencias CUDA/PyTorch, nunca utilices etiquetas `:latest`: fija versiones exactas compatibles con CUDA en `docker/requirements-training.txt` y `docker/training.Dockerfile`.

---

## 2. Escalamiento Horizontal de Serving en K3s / Kubernetes

La capa de inferencia FastAPI (`mlops-serving`) es *stateless* y carga su modelo `champion` a través del proxy HTTP `--serve-artifacts` de MLflow, lo que permite escalarla horizontalmente de forma segura sin exponer credenciales de S3/MinIO ni PostgreSQL en los pods de inferencia.

### Resumen de Manifiestos

- `infra/k8s/serving-deployment.yaml`: ejecuta `mlops-serving` con `replicas: 2`, imagen GHCR fijada (`ghcr.io/cbastiasrz/mlops-serving:0.3.0`), `securityContext` non-root (`uid=1000`, `allowPrivilegeEscalation: false`, capabilities de Linux descartadas), sondas de readiness (`/health`) y liveness (`/health/live`), `requests`/`limits` de CPU y memoria, y anotaciones de scrape para Prometheus.
- `infra/k8s/serving-service.yaml`: expone el Service `ClusterIP` `mlops-serving` en el puerto `80` → puerto `8000` del contenedor.
- `infra/k8s/serving-hpa.yaml`: `HorizontalPodAutoscaler` (`autoscaling/v2`) que escala entre `2` y `6` réplicas con objetivos de `70%` de uso promedio de CPU y `80%` de memoria.

### Requisitos Previos en K3s

- Clúster K3s instalado (incluye `metrics-server` por defecto, necesario para HPA).
- MLflow accesible desde el clúster en `http://mlflow.mlops.svc.cluster.local:5000` (ajusta `MLFLOW_TRACKING_URI` en `serving-deployment.yaml` o vía Kustomize/Helm si lo despliegas en otro namespace).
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

kubectl -n mlops apply \
  -f infra/k8s/serving-deployment.yaml \
  -f infra/k8s/serving-service.yaml \
  -f infra/k8s/serving-hpa.yaml
```

### Actualización a una Nueva Versión Inmutable

Despliega siempre etiquetas inmutables (versión semántica o hash SHA de commit) generadas por `.github/workflows/ci-cd.yml`, nunca `:latest`:

```bash
kubectl -n mlops set image deployment/mlops-serving \
  serving=ghcr.io/cbastiasrz/mlops-serving:<semver-o-sha>
kubectl -n mlops rollout status deployment/mlops-serving
```

### Comandos de Verificación

```bash
kubectl -n mlops get deploy,svc,hpa,pods -l app.kubernetes.io/name=mlops-serving
kubectl -n mlops describe hpa mlops-serving
kubectl -n mlops port-forward svc/mlops-serving 8080:80
# En otra terminal:
curl -fsS http://127.0.0.1:8080/health
```
