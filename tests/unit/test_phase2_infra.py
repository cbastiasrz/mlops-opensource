from __future__ import annotations

import importlib
import json
import os
import re
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.yml"
ENV_EXAMPLE_FILE = REPO_ROOT / "infra" / ".env.example"
TRAINING_DOCKERFILE = REPO_ROOT / "docker" / "training.Dockerfile"
TRAINING_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-training.txt"
SCRIPTS_DIR = REPO_ROOT / "infra" / "scripts"
DVC_CONFIG_FILE = REPO_ROOT / ".dvc" / "config"
GITIGNORE_FILE = REPO_ROOT / ".gitignore"
DVC_YAML_FILE = REPO_ROOT / "dvc.yaml"
RAW_DVC_POINTER = REPO_ROOT / "data" / "raw" / "breast_cancer.csv.dvc"
MAKEFILE = REPO_ROOT / "Makefile"
TRAINING_FLOW_FILE = REPO_ROOT / "pipelines" / "flows" / "training_flow.py"

from tests.unit.test_phase1_infra import (  # noqa: E402
    _extract_service_blocks,
    _extract_service_image,
)


@contextmanager
def _load_training_flow_with_stubs():
    stubbed: dict[str, types.ModuleType] = {}

    if "prefect" not in sys.modules:
        prefect_mod = types.ModuleType("prefect")

        def _identity_decorator(*args, **kwargs):
            def _wrap(fn):
                return fn

            return _wrap

        prefect_mod.flow = _identity_decorator
        prefect_mod.task = _identity_decorator
        stubbed["prefect"] = prefect_mod

    if "mlflow" not in sys.modules:
        mlflow_mod = types.ModuleType("mlflow")
        mlflow_sklearn_mod = types.ModuleType("mlflow.sklearn")
        mlflow_models_mod = types.ModuleType("mlflow.models")
        mlflow_tracking_mod = types.ModuleType("mlflow.tracking")
        mlflow_models_mod.infer_signature = MagicMock()
        mlflow_tracking_mod.MlflowClient = MagicMock()
        mlflow_sklearn_mod.log_model = MagicMock()
        mlflow_mod.sklearn = mlflow_sklearn_mod
        mlflow_mod.models = mlflow_models_mod
        mlflow_mod.tracking = mlflow_tracking_mod
        stubbed.update(
            {
                "mlflow": mlflow_mod,
                "mlflow.sklearn": mlflow_sklearn_mod,
                "mlflow.models": mlflow_models_mod,
                "mlflow.tracking": mlflow_tracking_mod,
            }
        )

    if "pandas" not in sys.modules:
        pandas_mod = types.ModuleType("pandas")
        pandas_mod.read_csv = MagicMock()
        stubbed["pandas"] = pandas_mod

    if "sklearn" not in sys.modules:
        sklearn_mod = types.ModuleType("sklearn")
        ensemble_mod = types.ModuleType("sklearn.ensemble")
        metrics_mod = types.ModuleType("sklearn.metrics")
        ensemble_mod.RandomForestClassifier = MagicMock()
        metrics_mod.accuracy_score = MagicMock()
        metrics_mod.f1_score = MagicMock()
        metrics_mod.roc_auc_score = MagicMock()
        stubbed.update(
            {
                "sklearn": sklearn_mod,
                "sklearn.ensemble": ensemble_mod,
                "sklearn.metrics": metrics_mod,
            }
        )

    module_name = "pipelines.flows.training_flow"
    saved_module = sys.modules.get(module_name)
    for name, mod in stubbed.items():
        sys.modules[name] = mod

    try:
        if module_name in sys.modules:
            yield importlib.reload(sys.modules[module_name])
        else:
            yield importlib.import_module(module_name)
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
        if saved_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = saved_module


class TestPhase2Infrastructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
        cls.services = _extract_service_blocks(cls.compose_text)

    def test_training_dockerfile_pinned_non_root_and_pinned_requirements(self) -> None:
        self.assertTrue(TRAINING_DOCKERFILE.is_file())
        content = TRAINING_DOCKERFILE.read_text(encoding="utf-8")

        from_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip().upper().startswith("FROM ")
        ]
        self.assertTrue(from_lines)
        for from_line in from_lines:
            image_ref = from_line.split()[1]
            self.assertIn(":", image_ref)
            self.assertFalse(image_ref.endswith(":latest"))

        user_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip().upper().startswith("USER ")
        ]
        self.assertTrue(user_lines)
        final_user = user_lines[-1].split(None, 1)[1].strip()
        self.assertNotIn(final_user.lower(), ("root", "0", "0:0"))

        self.assertTrue(TRAINING_REQUIREMENTS.is_file())
        req_lines = [
            line.strip()
            for line in TRAINING_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertTrue(req_lines)
        for req in req_lines:
            self.assertIn("==", req, f"Training dependency must pin exact version: {req}")

    def test_prefect_services_configured_with_isolation_limits_and_healthchecks(self) -> None:
        for svc_name in ("prefect-server", "prefect-worker"):
            self.assertIn(svc_name, self.services)
            svc_block = self.services[svc_name]
            with self.subTest(service=svc_name):
                self.assertRegex(svc_block, r"(?m)^\s+deploy:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+resources:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+limits:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+healthcheck:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+-\s+mlops-net\s*$")

        server_block = self.services["prefect-server"]
        server_image = _extract_service_image(server_block)
        self.assertIsNotNone(server_image)
        assert server_image is not None
        self.assertFalse(server_image.endswith(":latest"))
        self.assertIn("${PREFECT_DB}", server_block)
        self.assertIn("127.0.0.1:${PREFECT_PORT:-4200}:4200", server_block)
        self.assertNotRegex(
            server_block,
            r"\b(?:AWS|MINIO|DVC_S3|MLFLOW_S3)_[A-Z0-9_]+\b",
            "prefect-server must not receive MinIO/AWS/S3 credentials",
        )

        worker_block = self.services["prefect-worker"]
        self.assertIn("docker/training.Dockerfile", worker_block)
        self.assertIn("PREFECT_API_URL", worker_block)
        self.assertIn("MLFLOW_TRACKING_URI", worker_block)
        self.assertIn("DVC_S3_ACCESS_KEY", worker_block)
        self.assertIn("DVC_S3_SECRET_KEY", worker_block)
        self.assertNotRegex(
            worker_block,
            r"\b(?:MINIO_ROOT|MLFLOW_S3|POSTGRES)_[A-Z0-9_]+\b",
            "prefect-worker must not receive MINIO_ROOT_*, MLFLOW_S3_*, or POSTGRES_*",
        )

        minio_init_block = self.services["minio-init"]
        self.assertIn("MINIO_DVC_BUCKET", minio_init_block)
        self.assertIn("DVC_S3_ACCESS_KEY", minio_init_block)
        self.assertIn("DVC_S3_SECRET_KEY", minio_init_block)
        self.assertIn("dvc-s3-policy.json", minio_init_block)

    def test_dvc_s3_policy_is_least_privilege_and_scoped_to_dvc_storage(self) -> None:
        policy_path = SCRIPTS_DIR / "dvc-s3-policy.json"
        self.assertTrue(policy_path.is_file())
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        statements = policy.get("Statement", [])
        self.assertTrue(statements)

        for stmt in statements:
            actions = stmt.get("Action", [])
            if isinstance(actions, str):
                actions = [actions]
            self.assertNotIn("s3:*", actions)
            resources = stmt.get("Resource", [])
            if isinstance(resources, str):
                resources = [resources]
            for resource in resources:
                self.assertIn("dvc-storage", resource)
                self.assertNotIn("mlflow-artifacts", resource)

    def test_env_example_documents_phase2_variables(self) -> None:
        content = ENV_EXAMPLE_FILE.read_text(encoding="utf-8")
        defined_keys = {
            line.split("=", 1)[0].strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#") and "=" in line
        }
        required_phase2_keys = {
            "MINIO_DVC_BUCKET",
            "DVC_S3_ACCESS_KEY",
            "DVC_S3_SECRET_KEY",
            "DVC_S3_ENDPOINT_URL",
            "PREFECT_PORT",
            "PREFECT_API_URL",
            "PREFECT_WORK_POOL",
        }
        missing = sorted(required_phase2_keys - defined_keys)
        self.assertFalse(missing, f"Missing Phase 2 keys in infra/.env.example: {missing}")

    def test_dvc_config_and_git_hygiene(self) -> None:
        self.assertTrue(DVC_CONFIG_FILE.is_file())
        dvc_cfg = DVC_CONFIG_FILE.read_text(encoding="utf-8")
        self.assertIn("remote = minio", dvc_cfg)
        self.assertIn("s3://dvc-storage", dvc_cfg)
        self.assertIn("http://minio:9000", dvc_cfg)
        self.assertNotIn("access_key_id", dvc_cfg.lower())
        self.assertNotIn("secret_access_key", dvc_cfg.lower())

        gitignore = GITIGNORE_FILE.read_text(encoding="utf-8")
        for expected in (
            ".dvc/config.local",
            ".dvc/cache/",
            "data/raw/",
            "!data/raw/*.dvc",
            "data/processed/",
            "!data/processed/*.dvc",
        ):
            self.assertIn(expected, gitignore)

        self.assertTrue(DVC_YAML_FILE.is_file())
        dvc_yaml = DVC_YAML_FILE.read_text(encoding="utf-8")
        self.assertIn("src.data.prepare", dvc_yaml)
        self.assertIn("data/processed/train.csv", dvc_yaml)
        self.assertIn("data/processed/test.csv", dvc_yaml)

        self.assertTrue(RAW_DVC_POINTER.is_file())
        self.assertRegex(
            RAW_DVC_POINTER.read_text(encoding="utf-8"),
            r"(?m)^\s*-?\s*md5:\s*[0-9a-f]{32}\s*$",
        )

    def test_phase2_scripts_and_makefile_targets_exist(self) -> None:
        for script_name in ("start-prefect-worker.sh", "verify-phase2.sh"):
            script_path = SCRIPTS_DIR / script_name
            self.assertTrue(script_path.is_file(), f"Missing {script_path}")
            self.assertGreater(script_path.stat().st_size, 0)

        makefile_text = MAKEFILE.read_text(encoding="utf-8")
        for target in ("dvc-push:", "dvc-pull:", "prefect-run:", "verify-phase2:"):
            self.assertIn(target, makefile_text)


class TestPhase2TrainingFlow(unittest.TestCase):
    def test_no_hardcoded_local_paths_or_root_creds_in_pipeline_and_src(self) -> None:
        python_files = list((REPO_ROOT / "src").rglob("*.py")) + list(
            (REPO_ROOT / "pipelines").rglob("*.py")
        )
        self.assertTrue(python_files)
        for py_file in python_files:
            content = py_file.read_text(encoding="utf-8")
            self.assertNotRegex(
                content,
                r"/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+",
                f"Found hardcoded local host path in {py_file}",
            )
            for forbidden in ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD", "MLFLOW_S3_"):
                self.assertNotIn(forbidden, content, f"Forbidden secret ref in {py_file}")

    def test_build_dvc_subprocess_env_uses_only_dvc_s3_credentials(self) -> None:
        with _load_training_flow_with_stubs() as mod:
            with patch.dict(
                os.environ,
                {
                    "DVC_S3_ACCESS_KEY": "dvc-service",
                    "DVC_S3_SECRET_KEY": "dvc-secret",
                },
                clear=True,
            ):
                env = mod._build_dvc_subprocess_env()
                self.assertEqual(env["AWS_ACCESS_KEY_ID"], "dvc-service")
                self.assertEqual(env["AWS_SECRET_ACCESS_KEY"], "dvc-secret")
                self.assertEqual(env["AWS_EC2_METADATA_DISABLED"], "true")

            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    mod._build_dvc_subprocess_env()

    def test_training_pipeline_flow_orchestrates_four_tasks_with_dvc_traceability(self) -> None:
        with _load_training_flow_with_stubs() as mod:
            call_order: list[str] = []

            def fake_pull(**kwargs):
                call_order.append("pull")
                return {
                    "raw_path": "/workspace/data/raw/breast_cancer.csv",
                    "data_dvc_md5": "5afc23b9622f8f9ffa60824f4e97d0d5",
                    "data_sha256": "abc123",
                    "row_count": 569,
                }

            def fake_prepare(**kwargs):
                call_order.append("prepare")
                return {
                    "train_path": "data/processed/train.csv",
                    "test_path": "data/processed/test.csv",
                    "train_rows": 455,
                    "test_rows": 114,
                }

            def fake_train(**kwargs):
                call_order.append("train")
                self.assertEqual(
                    kwargs["data_dvc_md5"], "5afc23b9622f8f9ffa60824f4e97d0d5"
                )
                return {
                    "run_id": "run-123",
                    "registered_model_name": "breast-cancer-classifier",
                    "model_version": "1",
                    "metrics": {"accuracy": 0.96, "f1_macro": 0.95, "roc_auc": 0.99},
                }

            def fake_evaluate(**kwargs):
                call_order.append("evaluate")
                self.assertEqual(kwargs["model_version"], "1")
                return {
                    "promotion_decision": "promoted_initial_champion",
                    "promoted_to_staging": True,
                    "promoted_to_champion": True,
                }

            with (
                patch.object(mod, "pull_versioned_data_task", side_effect=fake_pull),
                patch.object(
                    mod, "clean_and_validate_data_task", side_effect=fake_prepare
                ),
                patch.object(mod, "train_and_log_model_task", side_effect=fake_train),
                patch.object(
                    mod, "evaluate_and_promote_model_task", side_effect=fake_evaluate
                ),
            ):
                result = mod.training_pipeline_flow(
                    tracking_uri="http://mlflow:5000",
                    n_estimators=50,
                    max_depth=4,
                )

            self.assertEqual(call_order, ["pull", "prepare", "train", "evaluate"])
            self.assertEqual(result["training"]["run_id"], "run-123")
            self.assertEqual(
                result["evaluation"]["promotion_decision"], "promoted_initial_champion"
            )


if __name__ == "__main__":
    unittest.main()
