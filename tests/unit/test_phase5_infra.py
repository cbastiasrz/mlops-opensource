from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.unit.test_phase1_infra import (  # noqa: E402
    _extract_service_blocks,
    _extract_service_image,
    _strip_yaml_comment,
)

COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.yml"
GPU_COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.gpu.yml"
ENV_EXAMPLE_FILE = REPO_ROOT / "infra" / ".env.example"
AUDIT_POLICY_FILE = REPO_ROOT / "infra" / "scripts" / "audit-s3-policy.json"
AIRFLOW_DOCKERFILE = REPO_ROOT / "docker" / "airflow.Dockerfile"
INIT_AIRFLOW_SCRIPT = REPO_ROOT / "infra" / "scripts" / "init-airflow.sh"
BACKUP_SCRIPT = REPO_ROOT / "infra" / "scripts" / "backup.sh"
RESTORE_SCRIPT = REPO_ROOT / "infra" / "scripts" / "restore.sh"
VERIFY_PHASE5_SCRIPT = REPO_ROOT / "infra" / "scripts" / "verify-phase5.sh"
CI_WORKFLOW_FILE = REPO_ROOT / ".github" / "workflows" / "ci-cd.yml"
K8S_MULTIMODEL_DIR = REPO_ROOT / "infra" / "k8s" / "multimodel"
MAKEFILE = REPO_ROOT / "Makefile"


def _strip_all_yaml_comments(text: str) -> str:
    return "\n".join(_strip_yaml_comment(line) for line in text.splitlines())


class TestPhase5InfrastructureAndSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
        cls.services = _extract_service_blocks(cls.compose_text)

    def test_100_percent_osi_no_redis_no_prefect_and_explicit_network(self) -> None:
        clean_compose = _strip_all_yaml_comments(self.compose_text).lower()
        self.assertNotIn("redis", clean_compose, "Redis (source-available) must not be present.")
        self.assertNotIn("prefect", clean_compose, "Legacy Prefect services must be removed in Phase 5B.")
        self.assertFalse((REPO_ROOT / "pipelines").exists(), "Legacy pipelines/ directory must be removed.")
        self.assertIn("name: mlops-net", self.compose_text)

    def test_airflow_docker_proxy_pushgateway_and_audit_services_hardened(self) -> None:
        for svc_name in (
            "docker-proxy",
            "airflow-init",
            "airflow-webserver",
            "airflow-scheduler",
            "gateway",
            "runtime-sklearn",
            "runtime-gbdt",
            "runtime-onnx",
            "audit-collector",
            "pushgateway",
        ):
            with self.subTest(service=svc_name):
                self.assertIn(svc_name, self.services)
                svc_block = self.services[svc_name]
                self.assertRegex(svc_block, r"(?m)^\s+limits:\s*$")
                img = _extract_service_image(svc_block)
                self.assertIsNotNone(img)
                assert img is not None
                self.assertFalse(img.endswith(":latest"))

        # docker-proxy pinned and internal-only
        proxy_block = self.services["docker-proxy"]
        self.assertIn("tecnativa/docker-socket-proxy:0.3.0", proxy_block)
        self.assertNotRegex(proxy_block, r"(?m)^\s+ports:\s*$")

        # pushgateway pinned and internal-only
        pgw_block = self.services["pushgateway"]
        self.assertIn("prom/pushgateway:v1.11.0", pgw_block)
        self.assertNotRegex(pgw_block, r"(?m)^\s+ports:\s*$")

        # airflow webserver/scheduler never receive MINIO_ROOT_* or MLFLOW_S3_*
        for af_svc in ("airflow-webserver", "airflow-scheduler"):
            af_block = _strip_all_yaml_comments(self.services[af_svc])
            self.assertNotRegex(
                af_block,
                r"\b(?:MINIO_ROOT|MLFLOW_S3|DVC_S3|AUDIT_S3)_[A-Z0-9_]+\b",
                f"{af_svc} must not receive raw S3/MinIO credentials in environment",
            )
            self.assertRegex(af_block, r"(?m)^\s+healthcheck:\s*$")

        # Airflow port bound strictly to 127.0.0.1
        self.assertIn("127.0.0.1:${AIRFLOW_PORT:-8080}:8080", self.services["airflow-webserver"])

    def test_airflow_dockerfile_is_pinned_non_root_and_ml_free(self) -> None:
        self.assertTrue(AIRFLOW_DOCKERFILE.is_file())
        content = AIRFLOW_DOCKERFILE.read_text(encoding="utf-8")
        self.assertIn("FROM apache/airflow:2.10.5-python3.11", content)
        self.assertIn("constraints-2.10.5", content)
        self.assertIn("apache-airflow-providers-docker", content)
        self.assertIn("apache-airflow-providers-cncf-kubernetes", content)
        self.assertRegex(content, r"(?m)^USER\s+airflow\s*$")
        for forbidden in ("scikit-learn", "xgboost", "torch", "onnxruntime", "evidently"):
            self.assertNotIn(forbidden, content)

        self.assertTrue(INIT_AIRFLOW_SCRIPT.is_file())
        init_text = INIT_AIRFLOW_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("airflow db migrate", init_text)
        self.assertIn("cpu_training_pool", init_text)
        self.assertIn("gpu_training_pool", init_text)

    def test_audit_s3_policy_is_least_privilege_for_inference_logs(self) -> None:
        self.assertTrue(AUDIT_POLICY_FILE.is_file())
        policy = json.loads(AUDIT_POLICY_FILE.read_text(encoding="utf-8"))
        resources: list[str] = []
        for stmt in policy.get("Statement", []):
            self.assertEqual(stmt.get("Effect"), "Allow")
            resources.extend(stmt.get("Resource", []))
        self.assertEqual(
            set(resources),
            {"arn:aws:s3:::inference-logs", "arn:aws:s3:::inference-logs/*"},
        )

    def test_k8s_multimodel_manifests_are_hardened_and_complete(self) -> None:
        expected_files = (
            "gateway-deployment.yaml",
            "gateway-service.yaml",
            "gateway-hpa.yaml",
            "runtime-sklearn-deployment.yaml",
            "runtime-gbdt-deployment.yaml",
            "runtime-onnx-deployment.yaml",
            "runtime-torch-gpu-deployment.yaml",
            "audit-collector-deployment.yaml",
            "pushgateway-deployment.yaml",
        )
        for filename in expected_files:
            path = K8S_MULTIMODEL_DIR / filename
            with self.subTest(manifest=filename):
                self.assertTrue(path.is_file(), f"Missing K8s manifest {path}")
                text = _strip_all_yaml_comments(path.read_text(encoding="utf-8"))
                self.assertNotIn(":latest", text)
                if re.search(r"(?m)^kind:\s*Deployment\s*$", text):
                    self.assertRegex(text, r"(?m)^\s*runAsNonRoot:\s*true\s*$")
                    self.assertRegex(text, r"(?m)^\s*allowPrivilegeEscalation:\s*false\s*$")
                    self.assertIn("drop:\n                - ALL", text)
                    self.assertRegex(text, r"(?m)^\s*readinessProbe:\s*$")
                    self.assertRegex(text, r"(?m)^\s*livenessProbe:\s*$")
                if filename.startswith(("gateway-", "runtime-")):
                    self.assertNotRegex(
                        text,
                        r"\b(?:AWS|MINIO|MLFLOW_S3|DVC_S3|AUDIT_S3|POSTGRES)_[A-Z0-9_]+\b",
                    )
                if filename.startswith("runtime-"):
                    self.assertIn("emptyDir:", text)
                    self.assertIn("/var/lib/mlops/model_cache", text)
                if re.search(r"(?m)^kind:\s*HorizontalPodAutoscaler\s*$", text):
                    match = re.search(r"(?m)^\s*minReplicas:\s*(\d+)\s*$", text)
                    self.assertIsNotNone(match)
                    assert match is not None
                    self.assertGreaterEqual(int(match.group(1)), 1)

    def test_ci_cd_publishes_all_10_cpu_images_and_runs_airflow_dag_tests(self) -> None:
        ci_text = CI_WORKFLOW_FILE.read_text(encoding="utf-8")
        expected_images = (
            "mlops-gateway",
            "mlops-audit-collector",
            "mlops-runtime-sklearn-worker",
            "mlops-runtime-sklearn-trainer",
            "mlops-runtime-gbdt-worker",
            "mlops-runtime-gbdt-trainer",
            "mlops-runtime-onnx-worker",
            "mlops-runtime-onnx-trainer",
            "mlops-monitoring-evidently",
            "mlops-airflow",
        )
        for img_name in expected_images:
            self.assertIn(f"name: {img_name}", ci_text)
        self.assertIn("test_phase5_airflow_dags.py", ci_text)
        self.assertIn("latest=false", ci_text)

    def test_backup_restore_makefile_and_verify_phase5_script(self) -> None:
        backup_text = BACKUP_SCRIPT.read_text(encoding="utf-8")
        restore_text = RESTORE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("AIRFLOW_DB", backup_text)
        self.assertIn("MINIO_AUDIT_BUCKET", backup_text)
        self.assertIn("airflow_db_restore_drill", restore_text)
        self.assertIn("dag slot_pool alembic_version", restore_text)
        self.assertIn(".parquet", restore_text)

        makefile_text = MAKEFILE.read_text(encoding="utf-8")
        for target in ("airflow-train:", "airflow-drift:", "verify-phase5:", "dvc-push:", "dvc-pull:"):
            self.assertIn(target, makefile_text)
        self.assertIn("ruff check src monitoring airflow tests", makefile_text)

        self.assertTrue(VERIFY_PHASE5_SCRIPT.is_file())
        self.assertGreater(VERIFY_PHASE5_SCRIPT.stat().st_size, 0)

        for legacy_name in ("verify-phase2.sh", "verify-phase3.sh", "verify-phase4.sh"):
            legacy_script = REPO_ROOT / "infra" / "scripts" / legacy_name
            with self.subTest(script=legacy_name):
                self.assertTrue(legacy_script.is_file())
                legacy_text = legacy_script.read_text(encoding="utf-8")
                self.assertIn("verify-phase5.sh", legacy_text)
                self.assertNotIn("prefect-worker", legacy_text)
                self.assertNotIn("PREFECT_PORT", legacy_text)

        gpu_text = _strip_all_yaml_comments(GPU_COMPOSE_FILE.read_text(encoding="utf-8"))
        self.assertIn("runtime-torch-gpu", gpu_text)
        self.assertIn("driver: nvidia", gpu_text)


if __name__ == "__main__":
    unittest.main()
