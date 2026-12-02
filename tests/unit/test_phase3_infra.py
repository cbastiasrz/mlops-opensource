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
SERVING_DOCKERFILE = REPO_ROOT / "docker" / "serving.Dockerfile"
SERVING_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-serving.txt"
CI_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-ci.txt"
CI_WORKFLOW_FILE = REPO_ROOT / ".github" / "workflows" / "ci-cd.yml"
MAKEFILE = REPO_ROOT / "Makefile"
VERIFY_PHASE3_SCRIPT = REPO_ROOT / "infra" / "scripts" / "verify-phase3.sh"
SRC_API_DIR = REPO_ROOT / "src" / "api"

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

    def test_serving_dockerfile_is_multistage_pinned_non_root_and_minimal(self) -> None:
        self.assertTrue(SERVING_DOCKERFILE.is_file(), f"Missing {SERVING_DOCKERFILE}")
        content = SERVING_DOCKERFILE.read_text(encoding="utf-8")
        self.assertGreater(len(content.strip()), 0)

        from_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip().upper().startswith("FROM ")
        ]
        self.assertGreaterEqual(
            len(from_lines),
            2,
            f"serving.Dockerfile must use a multi-stage build (>=2 FROM), found {len(from_lines)}",
        )
        for from_line in from_lines:
            image_ref = from_line.split()[1]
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
            "Multi-stage serving.Dockerfile must copy build artifacts using COPY --from=",
        )

        user_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip().upper().startswith("USER ")
        ]
        self.assertTrue(user_lines, "serving.Dockerfile must declare a USER instruction")
        final_user = user_lines[-1].split(None, 1)[1].strip()
        self.assertNotIn(
            final_user.lower(),
            ("root", "0", "0:0"),
            f"serving.Dockerfile must run as non-root user, found: {final_user}",
        )

        self.assertNotRegex(
            content,
            r"(?i)chmod\s+(?:-[a-zA-Z]+\s+)*0?777\b",
            "serving.Dockerfile must never use chmod 777",
        )

        copy_or_add_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip().upper().startswith(("COPY ", "ADD "))
        ]
        for line in copy_or_add_lines:
            for forbidden_dir in ("notebooks", "data", "pipelines"):
                self.assertNotRegex(
                    line,
                    rf"(?:^|\s|\./){forbidden_dir}(?:/|\s|$)",
                    f"serving.Dockerfile must not copy '{forbidden_dir}/': {line}",
                )

    def test_serving_and_ci_requirements_are_pinned_and_scoped(self) -> None:
        for req_file in (SERVING_REQUIREMENTS, CI_REQUIREMENTS):
            with self.subTest(requirements=str(req_file)):
                self.assertTrue(req_file.is_file(), f"Missing {req_file}")
                self.assertGreater(req_file.stat().st_size, 0, f"Empty {req_file}")

        serving_pkgs = _parse_pinned_requirements(SERVING_REQUIREMENTS)
        ci_pkgs = _parse_pinned_requirements(CI_REQUIREMENTS)

        self.assertTrue(serving_pkgs)
        self.assertTrue(ci_pkgs)

        required_serving = {
            "fastapi",
            "uvicorn",
            "pydantic",
            "prometheus-client",
            "mlflow-skinny",
            "scikit-learn",
        }
        missing_serving = sorted(required_serving - set(serving_pkgs))
        self.assertFalse(
            missing_serving,
            f"requirements-serving.txt missing required packages: {missing_serving}",
        )

        forbidden_serving = {"jupyter", "jupyterlab", "prefect", "dvc", "boto3"}
        present_forbidden = sorted(forbidden_serving & set(serving_pkgs))
        self.assertFalse(
            present_forbidden,
            f"requirements-serving.txt must not include non-serving packages: {present_forbidden}",
        )

    def test_serving_service_in_compose_is_isolated_hardened_and_healthy(self) -> None:
        self.assertIn("serving", self.services, "Missing 'serving' service in docker-compose.yml")
        serving_block = self.services["serving"]

        self.assertIn("docker/serving.Dockerfile", serving_block)
        self.assertRegex(serving_block, r"(?m)^\s+restart:\s*unless-stopped\s*$")
        self.assertRegex(
            serving_block,
            r"(?s)depends_on:.*?mlflow:.*?condition:\s*service_healthy",
            "serving service must depend on mlflow with condition: service_healthy",
        )
        self.assertIn("127.0.0.1:${SERVING_PORT:-8000}:8000", serving_block)
        self.assertRegex(serving_block, r"(?m)^\s+healthcheck:\s*$")
        self.assertRegex(serving_block, r"(?m)^\s+deploy:\s*$")
        self.assertRegex(serving_block, r"(?m)^\s+resources:\s*$")
        self.assertRegex(serving_block, r"(?m)^\s+limits:\s*$")
        self.assertRegex(serving_block, r"(?m)^\s+-\s+mlops-net\s*$")

        for required_var in (
            "MLFLOW_TRACKING_URI",
            "SERVING_MODEL_NAME",
            "SERVING_MODEL_ALIAS",
        ):
            self.assertIn(
                required_var,
                serving_block,
                f"serving service must define {required_var}",
            )

        self.assertNotRegex(
            serving_block,
            r"\b(?:AWS|MINIO|MLFLOW_S3|DVC_S3|POSTGRES)_[A-Z0-9_]+\b",
            "serving service must never receive AWS_*, MINIO_*, MLFLOW_S3_*, DVC_S3_*, or POSTGRES_* variables",
        )

    def test_env_example_documents_phase3_serving_variables(self) -> None:
        self.assertTrue(ENV_EXAMPLE_FILE.is_file(), "Missing infra/.env.example")
        content = ENV_EXAMPLE_FILE.read_text(encoding="utf-8")
        defined_keys = {
            line.split("=", 1)[0].strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#") and "=" in line
        }
        required_phase3_keys = {
            "SERVING_PORT",
            "SERVING_MODEL_NAME",
            "SERVING_MODEL_ALIAS",
            "MODEL_LOAD_MAX_RETRIES",
            "MODEL_LOAD_RETRY_DELAY_SECONDS",
            "MODEL_RELOAD_INTERVAL_SECONDS",
            "SERVING_LOG_LEVEL",
        }
        missing = sorted(required_phase3_keys - defined_keys)
        self.assertFalse(
            missing,
            f"Missing Phase 3 serving keys in infra/.env.example: {missing}",
        )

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
        for target in (
            "lint:",
            "test-integration:",
            "serving-health:",
            "verify-phase3:",
        ):
            self.assertIn(target, makefile_text, f"Missing Makefile target '{target}'")

        self.assertTrue(
            VERIFY_PHASE3_SCRIPT.is_file(),
            f"Missing verification script: {VERIFY_PHASE3_SCRIPT}",
        )
        self.assertGreater(
            VERIFY_PHASE3_SCRIPT.stat().st_size,
            0,
            f"Empty verification script: {VERIFY_PHASE3_SCRIPT}",
        )

    def test_src_api_static_security_and_modernity_audit(self) -> None:
        self.assertTrue(SRC_API_DIR.is_dir(), f"Missing {SRC_API_DIR}")
        py_files = sorted(SRC_API_DIR.rglob("*.py"))
        self.assertTrue(py_files, "No Python files found under src/api/")

        for py_file in py_files:
            content = py_file.read_text(encoding="utf-8")
            with self.subTest(file=str(py_file.relative_to(REPO_ROOT))):
                self.assertNotRegex(
                    content,
                    r"\bboto3\b",
                    f"src/api must not import or reference boto3: {py_file}",
                )
                self.assertNotRegex(
                    content,
                    r"\b(?:MINIO|AWS|MLFLOW_S3|DVC_S3)_[A-Z0-9_]+\b",
                    f"src/api must not reference S3/MinIO/AWS credentials: {py_file}",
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
                self.assertNotIn(
                    "transition_model_version_stage",
                    content,
                    f"Deprecated MLflow stage transition API found in {py_file}",
                )
                self.assertNotRegex(
                    content,
                    r"\bStages\b",
                    f"Deprecated MLflow Stages reference found in {py_file}",
                )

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
