# Scaling Guide: GPU Training & K3s Horizontal Serving

This guide explains how to scale the MLOps platform along two independent dimensions:

1. **Vertical / Accelerator Scaling (GPU)** for experimentation (`jupyter`) and automated training (`prefect-worker`) using Docker Compose + NVIDIA Container Toolkit.
2. **Horizontal Scaling (K3s / Kubernetes)** for stateless inference (`mlops-serving`) with `Deployment`, `Service`, and `HorizontalPodAutoscaler` manifests.

---

## 1. Enabling NVIDIA GPU Support (Docker Compose)

### Prerequisites

1. A Linux host with a supported NVIDIA GPU and NVIDIA driver installed (`nvidia-smi` works on the host).
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed and configured for Docker:
   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

### Launching the Stack with GPU Reservations

Layer `infra/docker-compose.gpu.yml` on top of the base `infra/docker-compose.yml`:

```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml up -d
```

This reserves 1 NVIDIA GPU (`driver: nvidia`, `capabilities: [gpu]`) for both `prefect-worker` and `jupyter` while preserving all base security, network isolation (`mlops-net`), and resource limit settings.

### Verifying GPU Access Inside Containers

```bash
docker compose --env-file infra/.env \
  -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml \
  exec -T prefect-worker nvidia-smi
```

> **Note**: To target specific GPUs on multi-GPU hosts, override `NVIDIA_VISIBLE_DEVICES` (for example `NVIDIA_VISIBLE_DEVICES=0`). Never use `:latest` base images when adding CUDA/PyTorch dependencies—pin exact CUDA-compatible versions in `docker/requirements-training.txt` and `docker/training.Dockerfile`.

---

## 2. Horizontal Serving Scaling on K3s / Kubernetes

The FastAPI serving tier (`mlops-serving`) is stateless and loads its `champion` model via MLflow's `--serve-artifacts` HTTP proxy, allowing safe horizontal scaling without exposing S3/MinIO or PostgreSQL credentials to inference pods.

### Manifests Overview

- `infra/k8s/serving-deployment.yaml`: Runs `mlops-serving` with `replicas: 2`, pinned GHCR image (`ghcr.io/cbastiasrz/mlops-serving:0.3.0`), non-root `securityContext` (`uid=1000`, `allowPrivilegeEscalation: false`, dropped Linux capabilities), `/health` readiness and `/health/live` liveness probes, CPU/memory requests & limits, and Prometheus scrape annotations.
- `infra/k8s/serving-service.yaml`: Exposes `ClusterIP` Service `mlops-serving` on port `80` -> container port `8000`.
- `infra/k8s/serving-hpa.yaml`: `autoscaling/v2` `HorizontalPodAutoscaler` scaling between `2` and `6` replicas targeting `70%` average CPU utilization and `80%` average memory utilization.

### Prerequisites on K3s

- K3s cluster installed (includes `metrics-server` by default, required for HPA).
- MLflow reachable from the cluster at `http://mlflow.mlops.svc.cluster.local:5000` (update `MLFLOW_TRACKING_URI` in `serving-deployment.yaml` or via Kustomize/Helm if deployed in a different namespace).
- If the GHCR image repository is private, create an `imagePullSecret` using a scoped read-only PAT (never hardcode credentials in manifests):
  ```bash
  kubectl -n mlops create secret docker-registry ghcr-pull-secret \
    --docker-server=ghcr.io \
    --docker-username="<github-user>" \
    --docker-password="<read-packages-token>"
  ```
  Then reference `imagePullSecrets: [{ name: ghcr-pull-secret }]` in the pod spec.

### Deploying to K3s

```bash
kubectl create namespace mlops --dry-run=client -o yaml | kubectl apply -f -

kubectl -n mlops apply \
  -f infra/k8s/serving-deployment.yaml \
  -f infra/k8s/serving-service.yaml \
  -f infra/k8s/serving-hpa.yaml
```

### Updating to a New Immutable Release

Always roll out immutable semver or commit-SHA tags built by `.github/workflows/ci-cd.yml` (never `:latest`):

```bash
kubectl -n mlops set image deployment/mlops-serving \
  serving=ghcr.io/cbastiasrz/mlops-serving:<semver-or-sha>
kubectl -n mlops rollout status deployment/mlops-serving
```

### Verification Commands

```bash
kubectl -n mlops get deploy,svc,hpa,pods -l app.kubernetes.io/name=mlops-serving
kubectl -n mlops describe hpa mlops-serving
kubectl -n mlops port-forward svc/mlops-serving 8080:80
# In another terminal:
curl -fsS http://127.0.0.1:8080/health
```
