from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.yml"
ENV_EXAMPLE_FILE = REPO_ROOT / "infra" / ".env.example"
RUNTIMES_DIR = REPO_ROOT / "docker" / "runtimes"
AIRFLOW_DOCKERFILE = REPO_ROOT / "docker" / "airflow.Dockerfile"
SCRIPTS_DIR = REPO_ROOT / "infra" / "scripts"
DVC_CONFIG_FILE = REPO_ROOT / ".dvc" / "config"
GITIGNORE_FILE = REPO_ROOT / ".gitignore"
DVC_YAML_FILE = REPO_ROOT / "dvc.yaml"
RAW_DVC_POINTER = REPO_ROOT / "data" / "raw" / "breast_cancer.csv.dvc"
MAKEFILE = REPO_ROOT / "Makefile"

from tests.unit.test_phase1_infra import (  # noqa: E402
    _extract_service_blocks,
)


class TestPhase2Infrastructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
        cls.services = _extract_service_blocks(cls.compose_text)

    def test_trainer_dockerfiles_and_requirements_pinned_and_non_root(self) -> None:
        for dockerfile in (
            RUNTIMES_DIR / "runtime-ml-sklearn.Dockerfile",
            RUNTIMES_DIR / "runtime-ml-gbdt.Dockerfile",
            RUNTIMES_DIR / "runtime-dl-onnx.Dockerfile",
            AIRFLOW_DOCKERFILE,
        ):
            with self.subTest(dockerfile=str(dockerfile.relative_to(REPO_ROOT))):
                self.assertTrue(dockerfile.is_file())
                content = dockerfile.read_text(encoding="utf-8")

                from_lines = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip().upper().startswith("FROM ")
                ]
                self.assertTrue(from_lines)
                for from_line in from_lines:
                    image_ref = from_line.split()[1]
                    if image_ref in ("worker-builder", "builder"):
                        continue
                    self.assertIn(":", image_ref)
                    self.assertFalse(image_ref.endswith(":latest"))

                user_lines = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip().upper().startswith("USER ")
                ]
                self.assertTrue(user_lines)
                for user_line in user_lines:
                    final_user = user_line.split(None, 1)[1].strip()
                    self.assertNotIn(final_user.lower(), ("root", "0", "0:0"))

        for req_file in sorted(RUNTIMES_DIR.glob("requirements-runtime-*-trainer.txt")):
            with self.subTest(req_file=req_file.name):
                req_lines = [
                    line.strip()
                    for line in req_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
                self.assertTrue(req_lines)
                for req in req_lines:
                    self.assertIn("==", req, f"Training dependency must pin exact version: {req}")

    def test_airflow_orchestrator_services_configured_with_isolation_limits_and_healthchecks(self) -> None:
        for svc_name in ("airflow-webserver", "airflow-scheduler"):
            self.assertIn(svc_name, self.services)
            svc_block = self.services[svc_name]
            with self.subTest(service=svc_name):
                self.assertRegex(svc_block, r"(?m)^\s+deploy:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+resources:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+limits:\s*$")
                self.assertRegex(svc_block, r"(?m)^\s+healthcheck:\s*$")
                self.assertNotRegex(
                    svc_block,
                    r"\b(?:MINIO_ROOT|MLFLOW_S3)_[A-Z0-9_]+\b",
                    f"{svc_name} must never receive MINIO_ROOT_* or MLFLOW_S3_* credentials",
                )

        self.assertIn("127.0.0.1:${AIRFLOW_PORT:-8080}:8080", self.services["airflow-webserver"])

    def test_dvc_s3_policy_is_least_privilege_and_scoped_to_dvc_storage(self) -> None:
        policy_path = SCRIPTS_DIR / "dvc-s3-policy.json"
        self.assertTrue(policy_path.is_file(), f"Missing {policy_path}")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        resources: list[str] = []
        for stmt in policy.get("Statement", []):
            self.assertEqual(stmt.get("Effect"), "Allow")
            resources.extend(stmt.get("Resource", []))
        self.assertEqual(
            set(resources),
            {"arn:aws:s3:::dvc-storage", "arn:aws:s3:::dvc-storage/*"},
        )

    def test_dvc_config_and_git_hygiene(self) -> None:
        self.assertTrue(DVC_CONFIG_FILE.is_file())
        dvc_cfg = DVC_CONFIG_FILE.read_text(encoding="utf-8")
        self.assertIn("s3://dvc-storage", dvc_cfg)
        self.assertIn("http://minio:9000", dvc_cfg)
        self.assertNotIn("access_key_id", dvc_cfg.lower())
        self.assertNotIn("secret_access_key", dvc_cfg.lower())

        self.assertTrue(DVC_YAML_FILE.is_file())
        self.assertTrue(RAW_DVC_POINTER.is_file())

        gitignore = GITIGNORE_FILE.read_text(encoding="utf-8")
        for expected in (".dvc/config.local", "data/raw/*", "data/processed/"):
            self.assertIn(expected, gitignore)

    def test_env_example_documents_dvc_and_orchestrator_variables(self) -> None:
        defined_keys = {
            line.split("=", 1)[0].strip()
            for line in ENV_EXAMPLE_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#") and "=" in line
        }
        for key in (
            "MINIO_DVC_BUCKET",
            "DVC_S3_ACCESS_KEY",
            "DVC_S3_SECRET_KEY",
            "DVC_S3_ENDPOINT_URL",
            "AIRFLOW_DB",
            "AIRFLOW_PORT",
            "AIRFLOW_ADMIN_USER",
            "AIRFLOW_ADMIN_PASSWORD",
            "AIRFLOW_FERNET_KEY",
            "AIRFLOW_EXECUTION_BACKEND",
        ):
            self.assertIn(key, defined_keys, f"Missing key '{key}' in infra/.env.example")

    def test_phase2_scripts_and_makefile_targets_exist(self) -> None:
        makefile_text = MAKEFILE.read_text(encoding="utf-8")
        for target in ("dvc-push:", "dvc-pull:", "airflow-train:", "verify-phase2:"):
            self.assertIn(target, makefile_text)
        self.assertTrue((SCRIPTS_DIR / "verify-phase2.sh").is_file())
        self.assertTrue((SCRIPTS_DIR / "init-airflow.sh").is_file())

    def test_no_hardcoded_local_paths_or_root_creds_in_airflow_and_src(self) -> None:
        for base_dir in (REPO_ROOT / "src", REPO_ROOT / "airflow"):
            for py_file in sorted(base_dir.rglob("*.py")):
                content = py_file.read_text(encoding="utf-8")
                with self.subTest(file=str(py_file.relative_to(REPO_ROOT))):
                    self.assertNotRegex(
                        content,
                        r"/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+",
                    )
                    self.assertNotIn("MINIO_ROOT_PASSWORD", content)
                    self.assertNotIn("MINIO_ROOT_USER", content)


if __name__ == "__main__":
    unittest.main()
