from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from src.common.catalog import resolve_image_reference

VALID_EXECUTION_BACKENDS: frozenset[str] = frozenset({"docker", "kubernetes"})

DEFAULT_EXECUTION_BACKEND = "docker"
DEFAULT_DOCKER_HOST = "tcp://docker-proxy:2375"
DEFAULT_DOCKER_NETWORK = "mlops-net"
DEFAULT_K8S_NAMESPACE = "mlops"
DEFAULT_DVC_K8S_SECRET = "mlops-dvc-s3-secret"
DEFAULT_AUDIT_K8S_SECRET = "mlops-audit-s3-secret"
DEFAULT_MLFLOW_TRACKING_URI = "http://mlflow:5000"
DEFAULT_PUSHGATEWAY_URL = "http://pushgateway:9091"
DEFAULT_IMAGE_TAG = "0.5.0"


def get_execution_backend(backend: str | None = None) -> str:
    raw = (
        backend
        if backend is not None
        else os.getenv("AIRFLOW_EXECUTION_BACKEND", DEFAULT_EXECUTION_BACKEND)
    )
    resolved = raw.strip().lower()
    if resolved not in VALID_EXECUTION_BACKENDS:
        raise ValueError(
            f"Unsupported AIRFLOW_EXECUTION_BACKEND={raw!r}; "
            f"expected one of {sorted(VALID_EXECUTION_BACKENDS)}."
        )
    return resolved


def resolve_runtime_image(base_image: str) -> str:
    """Apply optional IMAGE_REGISTRY / MLOPS_IMAGE_TAG overrides without ever using :latest."""
    registry = os.getenv("IMAGE_REGISTRY", "").strip() or None
    tag = os.getenv("MLOPS_IMAGE_TAG", "").strip() or None
    return resolve_image_reference(base_image, image_registry=registry, image_tag=tag)


def build_s3_docker_env_templates(
    *,
    include_dvc_s3: bool = False,
    include_audit_s3: bool = False,
) -> dict[str, str]:
    """Return Airflow Jinja template env vars for S3 credentials.

    Never resolves secrets via BaseHook.get_connection() at DAG parse time.
    Airflow masks conn.*.password automatically in UI and task logs.
    """
    env: dict[str, str] = {}
    if include_dvc_s3:
        env.update(
            {
                "DVC_S3_ACCESS_KEY": "{{ conn.dvc_s3.login }}",
                "DVC_S3_SECRET_KEY": "{{ conn.dvc_s3.password }}",
                "DVC_S3_ENDPOINT_URL": "{{ conn.dvc_s3.extra_dejson.get('endpoint_url', 'http://minio:9000') }}",
                "MINIO_DVC_BUCKET": "{{ conn.dvc_s3.extra_dejson.get('bucket', 'dvc-storage') }}",
            }
        )
    if include_audit_s3:
        env.update(
            {
                "AUDIT_S3_ACCESS_KEY": "{{ conn.audit_s3.login }}",
                "AUDIT_S3_SECRET_KEY": "{{ conn.audit_s3.password }}",
                "AUDIT_S3_ENDPOINT_URL": "{{ conn.audit_s3.extra_dejson.get('endpoint_url', 'http://minio:9000') }}",
                "MINIO_AUDIT_BUCKET": "{{ conn.audit_s3.extra_dejson.get('bucket', 'inference-logs') }}",
            }
        )
    return env


def _build_k8s_secret_refs(
    *,
    include_dvc_s3: bool = False,
    include_audit_s3: bool = False,
) -> list[Any]:
    from airflow.providers.cncf.kubernetes.secret import Secret

    secrets: list[Any] = []
    if include_dvc_s3:
        secrets.append(
            Secret(
                deploy_type="env",
                deploy_target=None,
                secret=os.getenv("AIRFLOW_DVC_K8S_SECRET", DEFAULT_DVC_K8S_SECRET),
            )
        )
    if include_audit_s3:
        secrets.append(
            Secret(
                deploy_type="env",
                deploy_target=None,
                secret=os.getenv("AIRFLOW_AUDIT_K8S_SECRET", DEFAULT_AUDIT_K8S_SECRET),
            )
        )
    return secrets


def build_container_task(
    *,
    task_id: str,
    image: str,
    command: list[str],
    environment: dict[str, str] | None = None,
    include_dvc_s3: bool = False,
    include_audit_s3: bool = False,
    pool: str | None = None,
    backend: str | None = None,
    dag: Any | None = None,
) -> Any:
    """Create a portable container execution operator (DockerOperator or KubernetesPodOperator)."""
    resolved_backend = get_execution_backend(backend)
    resolved_image = resolve_runtime_image(image)
    base_env = dict(environment or {})

    if resolved_backend == "docker":
        from airflow.providers.docker.operators.docker import DockerOperator

        docker_env = {
            **base_env,
            **build_s3_docker_env_templates(
                include_dvc_s3=include_dvc_s3,
                include_audit_s3=include_audit_s3,
            ),
        }
        kwargs: dict[str, Any] = {
            "task_id": task_id,
            "image": resolved_image,
            "command": command,
            "docker_url": os.getenv("DOCKER_HOST", DEFAULT_DOCKER_HOST),
            "network_mode": os.getenv("DOCKER_NETWORK", DEFAULT_DOCKER_NETWORK),
            "auto_remove": "success",
            "mount_tmp_dir": False,
            "force_pull": False,
            "environment": docker_env,
        }
        if pool is not None:
            kwargs["pool"] = pool
        if dag is not None:
            kwargs["dag"] = dag
        return DockerOperator(**kwargs)

    from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator

    pod_name = f"mlops-{task_id.replace('_', '-').lower()}"[:52]
    k8s_kwargs: dict[str, Any] = {
        "task_id": task_id,
        "name": pod_name,
        "namespace": os.getenv("AIRFLOW_K8S_NAMESPACE", DEFAULT_K8S_NAMESPACE),
        "image": resolved_image,
        "cmds": [command[0]],
        "arguments": command[1:],
        "env_vars": base_env,
        "secrets": _build_k8s_secret_refs(
            include_dvc_s3=include_dvc_s3,
            include_audit_s3=include_audit_s3,
        ),
        "random_name_suffix": True,
        "is_delete_operator_pod": True,
        "get_logs": True,
    }
    if pool is not None:
        k8s_kwargs["pool"] = pool
    if dag is not None:
        k8s_kwargs["dag"] = dag
    return KubernetesPodOperator(**k8s_kwargs)


def build_mapped_container_task(
    *,
    task_id: str,
    image: str,
    commands: Sequence[list[str]],
    environment: dict[str, str] | None = None,
    include_dvc_s3: bool = False,
    include_audit_s3: bool = False,
    pool: str | None = None,
    backend: str | None = None,
    dag: Any | None = None,
) -> Any:
    """Create a Dynamic Task Mapping (.expand) container task with unique container/pod names."""
    resolved_backend = get_execution_backend(backend)
    resolved_image = resolve_runtime_image(image)
    base_env = dict(environment or {})

    if resolved_backend == "docker":
        from airflow.providers.docker.operators.docker import DockerOperator

        docker_env = {
            **base_env,
            **build_s3_docker_env_templates(
                include_dvc_s3=include_dvc_s3,
                include_audit_s3=include_audit_s3,
            ),
        }
        partial_kwargs: dict[str, Any] = {
            "task_id": task_id,
            "image": resolved_image,
            "docker_url": os.getenv("DOCKER_HOST", DEFAULT_DOCKER_HOST),
            "network_mode": os.getenv("DOCKER_NETWORK", DEFAULT_DOCKER_NETWORK),
            "auto_remove": "success",
            "mount_tmp_dir": False,
            "force_pull": False,
            "container_name": None,
            "environment": docker_env,
        }
        if pool is not None:
            partial_kwargs["pool"] = pool
        if dag is not None:
            partial_kwargs["dag"] = dag
        return DockerOperator.partial(**partial_kwargs).expand(command=list(commands))

    from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator

    pod_name = f"mlops-{task_id.replace('_', '-').lower()}"[:48]
    partial_k8s: dict[str, Any] = {
        "task_id": task_id,
        "name": pod_name,
        "namespace": os.getenv("AIRFLOW_K8S_NAMESPACE", DEFAULT_K8S_NAMESPACE),
        "image": resolved_image,
        "cmds": [commands[0][0]] if commands else ["python"],
        "env_vars": base_env,
        "secrets": _build_k8s_secret_refs(
            include_dvc_s3=include_dvc_s3,
            include_audit_s3=include_audit_s3,
        ),
        "random_name_suffix": True,
        "is_delete_operator_pod": True,
        "get_logs": True,
    }
    if pool is not None:
        partial_k8s["pool"] = pool
    if dag is not None:
        partial_k8s["dag"] = dag
    return KubernetesPodOperator.partial(**partial_k8s).expand(
        arguments=[cmd[1:] for cmd in commands]
    )
