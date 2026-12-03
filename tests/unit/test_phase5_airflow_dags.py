from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
AIRFLOW_HOME_DIR = Path("/opt/airflow")
if (REPO_ROOT / "airflow" / "dags").is_dir():
    DAGS_DIR = REPO_ROOT / "airflow" / "dags"
    CATALOG_FILE = REPO_ROOT / "models" / "catalog.yaml"
else:
    DAGS_DIR = AIRFLOW_HOME_DIR / "dags"
    CATALOG_FILE = AIRFLOW_HOME_DIR / "models" / "catalog.yaml"

for _p in (REPO_ROOT, AIRFLOW_HOME_DIR, DAGS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

def _has_real_airflow() -> bool:
    try:
        return importlib.util.find_spec("airflow.models.dag") is not None
    except ModuleNotFoundError:
        return False


HAS_REAL_AIRFLOW = _has_real_airflow()
HAS_YAML = importlib.util.find_spec("yaml") is not None
HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None

FORBIDDEN_ML_IMPORTS: frozenset[str] = frozenset(
    {
        "sklearn",
        "scikit-learn",
        "xgboost",
        "lightgbm",
        "torch",
        "tensorflow",
        "onnx",
        "onnxruntime",
        "evidently",
        "pandas",
        "numpy",
        "scipy",
    }
)


class _StubDAG:
    def __init__(self, dag_id: str, **kwargs: Any) -> None:
        self.dag_id = dag_id
        self.kwargs = kwargs
        self.is_paused_upon_creation = kwargs.get("is_paused_upon_creation", True)
        self.catchup = kwargs.get("catchup", True)
        self.tasks: list[Any] = []

    def __enter__(self) -> _StubDAG:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None


class _StubOperator:
    def __init__(self, operator_kind: str, **kwargs: Any) -> None:
        self.operator_kind = operator_kind
        self.kwargs = kwargs
        self.task_id = kwargs.get("task_id", "")
        self.pool = kwargs.get("pool")
        self.image = kwargs.get("image")
        self.mount_tmp_dir = kwargs.get("mount_tmp_dir")
        self.random_name_suffix = kwargs.get("random_name_suffix")
        self.container_name = kwargs.get("container_name")
        self.environment = kwargs.get("environment", {})
        self.env_vars = kwargs.get("env_vars", {})
        self.secrets = kwargs.get("secrets", [])
        dag = kwargs.get("dag")
        if dag is not None and hasattr(dag, "tasks"):
            dag.tasks.append(self)

    @classmethod
    def partial(cls, **partial_kwargs: Any) -> _StubPartial:
        return _StubPartial(cls.__name__, partial_kwargs)


class _StubPartial:
    def __init__(self, operator_kind: str, partial_kwargs: dict[str, Any]) -> None:
        self.operator_kind = operator_kind
        self.partial_kwargs = partial_kwargs

    def expand(self, **expand_kwargs: Any) -> _StubOperator:
        merged = {**self.partial_kwargs, "expanded": expand_kwargs}
        return _StubOperator(self.operator_kind, **merged)


class _StubDockerOperator(_StubOperator):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("DockerOperator", **kwargs)


class _StubK8sOperator(_StubOperator):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("KubernetesPodOperator", **kwargs)


class _StubSecret:
    def __init__(self, deploy_type: str, deploy_target: Any, secret: str) -> None:
        self.deploy_type = deploy_type
        self.deploy_target = deploy_target
        self.secret = secret


@contextmanager
def _airflow_environment():
    if HAS_REAL_AIRFLOW:
        yield False
        return

    stubbed: dict[str, types.ModuleType] = {}
    airflow_mod = types.ModuleType("airflow")
    airflow_mod.DAG = _StubDAG

    providers_mod = types.ModuleType("airflow.providers")
    docker_pkg = types.ModuleType("airflow.providers.docker")
    docker_ops = types.ModuleType("airflow.providers.docker.operators")
    docker_mod = types.ModuleType("airflow.providers.docker.operators.docker")
    docker_mod.DockerOperator = _StubDockerOperator

    cncf_pkg = types.ModuleType("airflow.providers.cncf")
    k8s_pkg = types.ModuleType("airflow.providers.cncf.kubernetes")
    k8s_ops = types.ModuleType("airflow.providers.cncf.kubernetes.operators")
    k8s_pod = types.ModuleType("airflow.providers.cncf.kubernetes.operators.pod")
    k8s_secret = types.ModuleType("airflow.providers.cncf.kubernetes.secret")
    k8s_pod.KubernetesPodOperator = _StubK8sOperator
    k8s_secret.Secret = _StubSecret

    stubbed.update(
        {
            "airflow": airflow_mod,
            "airflow.providers": providers_mod,
            "airflow.providers.docker": docker_pkg,
            "airflow.providers.docker.operators": docker_ops,
            "airflow.providers.docker.operators.docker": docker_mod,
            "airflow.providers.cncf": cncf_pkg,
            "airflow.providers.cncf.kubernetes": k8s_pkg,
            "airflow.providers.cncf.kubernetes.operators": k8s_ops,
            "airflow.providers.cncf.kubernetes.operators.pod": k8s_pod,
            "airflow.providers.cncf.kubernetes.secret": k8s_secret,
        }
    )

    for name, mod in stubbed.items():
        sys.modules[name] = mod
    try:
        yield True
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
        for mod_name in (
            "dag_model_training",
            "dag_drift_monitoring",
            "dag_batch_inference",
            "common.runtime_runner",
        ):
            sys.modules.pop(mod_name, None)


class TestAirflowDAGStaticAudit(unittest.TestCase):
    def test_airflow_dags_have_zero_ml_imports_and_no_parse_time_secret_fetch(self) -> None:
        py_files = sorted(DAGS_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 4)

        for py_file in py_files:
            content = py_file.read_text(encoding="utf-8")
            with self.subTest(file=py_file.name):
                self.assertNotIn(
                    "MINIO_ROOT_",
                    content,
                    f"Airflow DAGs must never reference MINIO_ROOT_* in {py_file}",
                )
                self.assertNotIn(
                    "MLFLOW_S3_",
                    content,
                    f"Airflow DAGs must never reference MLFLOW_S3_* in {py_file}",
                )
                tree = ast.parse(content, filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and node.attr == "get_connection":
                        self.fail(
                            f"Must not call get_connection() at DAG parse time in {py_file}:{node.lineno}"
                        )
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top_pkg = alias.name.split(".", 1)[0]
                            self.assertNotIn(
                                top_pkg,
                                FORBIDDEN_ML_IMPORTS,
                                f"Forbidden ML import '{alias.name}' in Airflow DAG {py_file}",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top_pkg = node.module.split(".", 1)[0]
                        self.assertNotIn(
                            top_pkg,
                            FORBIDDEN_ML_IMPORTS,
                            f"Forbidden ML import 'from {node.module}' in Airflow DAG {py_file}",
                        )


@unittest.skipUnless(HAS_YAML and HAS_PYDANTIC, "PyYAML and pydantic are required")
class TestAirflowDAGsIntegrityAndPortability(unittest.TestCase):
    def test_training_drift_and_batch_dags_docker_backend(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "AIRFLOW_EXECUTION_BACKEND": "docker",
                    "MODEL_CATALOG_PATH": str(CATALOG_FILE),
                },
                clear=False,
            ),
            _airflow_environment(),
        ):
            train_mod = importlib.import_module("dag_model_training")
            drift_mod = importlib.import_module("dag_drift_monitoring")
            batch_mod = importlib.import_module("dag_batch_inference")

            train_dag = train_mod.build_training_dag()
            self.assertEqual(train_dag.dag_id, "dag_model_training")
            self.assertFalse(train_dag.is_paused_upon_creation)
            self.assertEqual(len(train_dag.tasks), 4)

            for task in train_dag.tasks:
                self.assertEqual(task.pool, "cpu_training_pool")
                self.assertFalse(task.mount_tmp_dir)
                self.assertFalse(str(task.image).endswith(":latest"))
                env_map = getattr(task, "environment", {})
                self.assertEqual(env_map.get("DVC_S3_ACCESS_KEY"), "{{ conn.dvc_s3.login }}")
                self.assertEqual(env_map.get("DVC_S3_SECRET_KEY"), "{{ conn.dvc_s3.password }}")
                self.assertNotIn("AUDIT_S3_ACCESS_KEY", env_map)

            drift_dag = drift_mod.build_drift_monitoring_dag()
            self.assertEqual(drift_dag.dag_id, "dag_drift_monitoring")
            self.assertFalse(drift_dag.is_paused_upon_creation)
            self.assertEqual(len(drift_dag.tasks), 1)
            mapped_task = drift_dag.tasks[0]
            self.assertIsNone(getattr(mapped_task, "container_name", None))

            batch_dag = batch_mod.build_batch_inference_dag()
            self.assertEqual(batch_dag.dag_id, "dag_batch_inference")
            self.assertFalse(batch_dag.is_paused_upon_creation)
            self.assertEqual(len(batch_dag.tasks), 1)

    def test_runner_switches_cleanly_to_kubernetes_pod_operator_with_secrets(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "AIRFLOW_EXECUTION_BACKEND": "kubernetes",
                    "AIRFLOW_K8S_NAMESPACE": "mlops-prod",
                    "IMAGE_REGISTRY": "ghcr.io/example",
                    "MLOPS_IMAGE_TAG": "0.5.0",
                    "MODEL_CATALOG_PATH": str(CATALOG_FILE),
                },
                clear=False,
            ),
            _airflow_environment(),
        ):
            runner_mod = importlib.import_module("common.runtime_runner")
            task = runner_mod.build_container_task(
                task_id="train_xgb",
                image="mlops-runtime-gbdt-trainer:0.5.0",
                command=["python", "-m", "src.models.train_xgb", "--pull-dvc"],
                include_dvc_s3=True,
                include_audit_s3=True,
                pool="cpu_training_pool",
            )
            self.assertTrue(task.random_name_suffix)
            self.assertEqual(task.image, "ghcr.io/example/mlops-runtime-gbdt-trainer:0.5.0")
            self.assertEqual(len(task.secrets), 2)
            secret_names = {s.secret for s in task.secrets}
            self.assertEqual(secret_names, {"mlops-dvc-s3-secret", "mlops-audit-s3-secret"})


if __name__ == "__main__":
    unittest.main()
