from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.yml"
ENV_EXAMPLE_FILE = REPO_ROOT / "infra" / ".env.example"
GATEWAY_DOCKERFILE = REPO_ROOT / "docker" / "gateway.Dockerfile"
GATEWAY_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-gateway.txt"
AUDIT_DOCKERFILE = REPO_ROOT / "docker" / "audit-collector.Dockerfile"
AUDIT_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-audit-collector.txt"
RUNTIMES_DIR = REPO_ROOT / "docker" / "runtimes"
CI_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-ci.txt"
CI_WORKFLOW_FILE = REPO_ROOT / ".github" / "workflows" / "ci-cd.yml"
MAKEFILE = REPO_ROOT / "Makefile"
VERIFY_PHASE3_SCRIPT = REPO_ROOT / "infra" / "scripts" / "verify-phase3.sh"

from tests.unit.test_phase1_infra import (  # noqa: E402
    _extract_service_blocks,
    _strip_yaml_comment,
)


def _parse_pinned_requirements(req_path: Path) -> dict[str, str]:
    packages: dict[str, str] = {}
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise AssertionError(f"Dependency in {req_path} must pin exact version (==): {line}")
        name_part, version_part = line.split("==", 1)
        pkg_name = name_part.split("[", 1)[0].strip().lower()
        packages[pkg_name] = version_part.strip()
    return packages


class TestPhase3Infrastructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
        cls.services = _extract_service_blocks(cls.compose_text)

    def test_gateway_audit_and_runtime_dockerfiles_are_multistage_pinned_and_non_root(self) -> None:
        dockerfiles = [
            GATEWAY_DOCKERFILE,
            AUDIT_DOCKERFILE,
            RUNTIMES_DIR / "runtime-ml-sklearn.Dockerfile",
            RUNTIMES_DIR / "runtime-ml-gbdt.Dockerfile",
            RUNTIMES_DIR / "runtime-dl-onnx.Dockerfile",
            RUNTIMES_DIR / "monitoring-evidently.Dockerfile",
        ]
        for dockerfile in dockerfiles:
            with self.subTest(dockerfile=str(dockerfile.relative_to(REPO_ROOT))):
                self.assertTrue(dockerfile.is_file(), f"Missing {dockerfile}")
                content = dockerfile.read_text(encoding="utf-8")
                self.assertGreater(len(content.strip()), 0)

                from_lines = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip().upper().startswith("FROM ")
                ]
                self.assertGreaterEqual(
                    len(from_lines),
                    2,
                    f"{dockerfile.name} must use a multi-stage build (>=2 FROM), found {len(from_lines)}",
                )
                for from_line in from_lines:
                    image_ref = from_line.split()[1]
                    if image_ref in ("worker-builder", "builder"):
                        continue
                    self.assertIn(
                        ":",
                        image_ref,
                        f"Base image must specify a pinned tag: {from_line}",
                    )
                    self.assertFalse(
                        image_ref.endswith(":latest"),
                        f"Base image must not use :latest: {from_line}",
                    )

                self.assertRegex(
                    content,
                    r"(?im)^\s*COPY\s+--from=\S+",
                    f"Multi-stage {dockerfile.name} must copy build artifacts using COPY --from=",
                )

                user_lines = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip().upper().startswith("USER ")
                ]
                self.assertTrue(user_lines, f"{dockerfile.name} must declare a USER instruction")
                for user_line in user_lines:
                    final_user = user_line.split(None, 1)[1].strip()
                    self.assertNotIn(
                        final_user.lower(),
                        ("root", "0", "0:0"),
                        f"{dockerfile.name} must run as non-root user, found: {final_user}",
                    )

                self.assertNotRegex(
                    content,
                    r"(?i)chmod\s+(?:-[a-zA-Z]+\s+)*0?777\b",
                    f"{dockerfile.name} must never use chmod 777",
                )

    def test_gateway_runtime_and_ci_requirements_are_pinned_and_scoped(self) -> None:
        all_reqs = [
            GATEWAY_REQUIREMENTS,
            AUDIT_REQUIREMENTS,
            CI_REQUIREMENTS,
            *sorted(RUNTIMES_DIR.glob("requirements-*.txt")),
        ]
        for req_file in all_reqs:
            with self.subTest(requirements=str(req_file.relative_to(REPO_ROOT))):
                self.assertTrue(req_file.is_file(), f"Missing {req_file}")
                pkgs = _parse_pinned_requirements(req_file)
                self.assertTrue(pkgs)

        gw_pkgs = _parse_pinned_requirements(GATEWAY_REQUIREMENTS)
        for required_pkg in ("fastapi", "uvicorn", "pydantic", "httpx", "prometheus-client", "pyyaml"):
            self.assertIn(required_pkg, gw_pkgs)
        for forbidden_pkg in ("scikit-learn", "xgboost", "torch", "onnxruntime", "pandas", "boto3", "mlflow", "mlflow-skinny"):
            self.assertNotIn(
                forbidden_pkg,
                gw_pkgs,
                f"Gateway must have zero ML/DL/S3 deps, found '{forbidden_pkg}'",
            )

        onnx_worker_pkgs = _parse_pinned_requirements(
            RUNTIMES_DIR / "requirements-runtime-onnx-worker.txt"
        )
        self.assertIn("onnxruntime", onnx_worker_pkgs)
        for forbidden_pkg in ("torch", "scikit-learn", "pandas", "onnx", "boto3"):
            self.assertNotIn(
                forbidden_pkg,
                onnx_worker_pkgs,
                f"ONNX worker must stay pure onnxruntime, found '{forbidden_pkg}'",
            )

    def test_gateway_and_runtimes_in_compose_are_isolated_hardened_and_healthy(self) -> None:
        self.assertIn("gateway", self.services, "Missing 'gateway' service in docker-compose.yml")
        gw_block = self.services["gateway"]
        self.assertIn("docker/gateway.Dockerfile", gw_block)
        self.assertRegex(gw_block, r"(?m)^\s+restart:\s*unless-stopped\s*$")
        self.assertIn("127.0.0.1:${GATEWAY_PORT:-8000}:8000", gw_block)
        self.assertRegex(gw_block, r"(?m)^\s+healthcheck:\s*$")
        self.assertRegex(gw_block, r"(?m)^\s+limits:\s*$")
        self.assertRegex(gw_block, r"(?m)^\s+-\s+mlops-net\s*$")
        self.assertNotRegex(
            gw_block,
            r"\b(?:AWS|MINIO|MLFLOW_S3|DVC_S3|AUDIT_S3|POSTGRES)_[A-Z0-9_]+\b",
            "gateway must never receive S3, MinIO, AWS, or PostgreSQL credentials",
        )

        for rt_svc in ("runtime-sklearn", "runtime-gbdt", "runtime-onnx"):
            with self.subTest(service=rt_svc):
                self.assertIn(rt_svc, self.services, f"Missing '{rt_svc}' in docker-compose.yml")
                rt_block = self.services[rt_svc]
                self.assertRegex(rt_block, r"(?m)^\s+restart:\s*unless-stopped\s*$")
                self.assertRegex(
                    rt_block,
                    r"(?s)depends_on:.*?mlflow:.*?condition:\s*service_healthy",
                )
                self.assertIn("MLFLOW_TRACKING_URI", rt_block)
                self.assertIn("AUDIT_COLLECTOR_URL", rt_block)
                self.assertRegex(rt_block, r"(?m)^\s+healthcheck:\s*$")
                self.assertRegex(rt_block, r"(?m)^\s+limits:\s*$")
                self.assertNotRegex(
                    rt_block,
                    r"(?m)^\s+ports:\s*$",
                    f"Runtime '{rt_svc}' must stay internal to mlops-net (no published host ports)",
                )
                self.assertNotRegex(
                    rt_block,
                    r"\b(?:AWS|MINIO|MLFLOW_S3|DVC_S3|AUDIT_S3|POSTGRES)_[A-Z0-9_]+\b",
                    f"Runtime '{rt_svc}' must never receive S3/MinIO/AWS/Postgres credentials",
                )

    def test_env_example_documents_multimodel_serving_variables(self) -> None:
        self.assertTrue(ENV_EXAMPLE_FILE.is_file(), "Missing infra/.env.example")
        content = ENV_EXAMPLE_FILE.read_text(encoding="utf-8")
        defined_keys = {
            line.split("=", 1)[0].strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#") and "=" in line
        }
        required_keys = {
            "MLOPS_IMAGE_TAG",
            "GATEWAY_PORT",
            "GATEWAY_LOG_LEVEL",
            "RUNTIME_LOG_LEVEL",
            "WORKER_MAX_MODELS_IN_MEMORY",
            "WORKER_MAX_DISK_MODELS",
            "ALIAS_REFRESH_TTL_SECONDS",
            "AUDIT_COLLECTOR_URL",
            "AUDIT_S3_ACCESS_KEY",
            "AUDIT_S3_SECRET_KEY",
            "PUSHGATEWAY_URL",
        }
        missing = sorted(required_keys - defined_keys)
        self.assertFalse(missing, f"Missing Phase 5A serving keys in infra/.env.example: {missing}")

    def test_ci_cd_workflow_gates_build_on_lint_and_tests_and_publishes_securely(self) -> None:
        self.assertTrue(CI_WORKFLOW_FILE.is_file(), f"Missing {CI_WORKFLOW_FILE}")
        content = CI_WORKFLOW_FILE.read_text(encoding="utf-8")
        self.assertGreater(len(content.strip()), 0)

        self.assertRegex(content, r"(?m)^\s+push:")
        self.assertRegex(content, r"(?m)^\s+pull_request:")

        self.assertIn("ruff check", content)
        self.assertIn("unittest", content)
        self.assertIn("pytest", content)

        self.assertRegex(
            content,
            r"(?m)^\s+needs:\s*(?:\[\s*lint-and-test\s*\]|lint-and-test)\s*$",
            "Build/publish job must depend on lint-and-test via needs:",
        )

        self.assertIn("ghcr.io", content)
        self.assertIn("secrets.GITHUB_TOKEN", content)
        self.assertNotRegex(
            content,
            r"(?:ghp_|github_pat_|gho_|ghs_)[A-Za-z0-9_]+",
            "CI workflow must not contain hardcoded GitHub tokens",
        )
        for raw_line in content.splitlines():
            clean = _strip_yaml_comment(raw_line).strip()
            if clean.lower().startswith("password:"):
                val = clean.split(":", 1)[1].strip()
                self.assertIn(
                    "secrets.",
                    val,
                    f"CI workflow password must reference GitHub secrets, found: {clean}",
                )

        self.assertIn("latest=false", content)
        self.assertIn("type=sha", content)
        self.assertIn("type=semver", content)

        self.assertRegex(content, r"(?m)^permissions:\s*$")
        self.assertRegex(content, r"(?m)^\s+contents:\s*read\s*$")
        self.assertNotIn("write-all", content)

    def test_makefile_and_verify_phase3_script_exist(self) -> None:
        makefile_text = MAKEFILE.read_text(encoding="utf-8")
        for target in ("lint:", "test-integration:", "serving-health:", "verify-phase3:"):
            self.assertIn(target, makefile_text, f"Missing Makefile target '{target}'")

        self.assertTrue(VERIFY_PHASE3_SCRIPT.is_file())
        self.assertGreater(VERIFY_PHASE3_SCRIPT.stat().st_size, 0)

    def test_gateway_and_runtime_static_security_and_modernity_audit(self) -> None:
        for pkg_dir in (REPO_ROOT / "src" / "gateway", REPO_ROOT / "src" / "runtime"):
            self.assertTrue(pkg_dir.is_dir(), f"Missing {pkg_dir}")
            py_files = sorted(pkg_dir.rglob("*.py"))
            self.assertTrue(py_files, f"No Python files found under {pkg_dir}")

            for py_file in py_files:
                content = py_file.read_text(encoding="utf-8")
                with self.subTest(file=str(py_file.relative_to(REPO_ROOT))):
                    self.assertNotRegex(
                        content,
                        r"\bboto3\b",
                        f"{pkg_dir.name} must not import or reference boto3: {py_file}",
                    )
                    self.assertNotRegex(
                        content,
                        r"\b(?:MINIO|AWS|MLFLOW_S3|DVC_S3|AUDIT_S3)_[A-Z0-9_]+\b",
                        f"{pkg_dir.name} must not reference S3/MinIO/AWS credentials: {py_file}",
                    )
                    self.assertNotRegex(
                        content,
                        r"/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+",
                        f"Found hardcoded local host path in {py_file}",
                    )
                    self.assertNotRegex(
                        content,
                        r"\.on_event\s*\(",
                        f"Deprecated FastAPI @app.on_event is forbidden in {py_file}",
                    )
                    self.assertNotIn("transition_model_version_stage", content)
                    self.assertNotRegex(content, r"\bStages\b")

                    tree = ast.parse(content, filename=str(py_file))
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ExceptHandler):
                            is_silent_pass = len(node.body) == 1 and isinstance(
                                node.body[0], ast.Pass
                            )
                            if is_silent_pass and (
                                node.type is None
                                or (
                                    isinstance(node.type, ast.Name)
                                    and node.type.id in ("Exception", "BaseException")
                                )
                            ):
                                self.fail(
                                    f"Silent 'except Exception: pass' found in {py_file}:{node.lineno}"
                                )


if __name__ == "__main__":
    unittest.main()
