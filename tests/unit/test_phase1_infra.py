from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.yml"
ENV_EXAMPLE_FILE = REPO_ROOT / "infra" / ".env.example"
MLFLOW_DOCKERFILE = REPO_ROOT / "docker" / "mlflow.Dockerfile"
JUPYTER_DOCKERFILE = REPO_ROOT / "docker" / "jupyter.Dockerfile"
SCRIPTS_DIR = REPO_ROOT / "infra" / "scripts"

EXPECTED_SERVICES = ("postgres", "minio", "minio-init", "mlflow", "jupyter")


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _extract_top_level_block(text: str, section_name: str) -> str:
    lines = text.splitlines()
    captured: list[str] = []
    in_section = False
    header_re = re.compile(rf"^{re.escape(section_name)}:\s*(?:#.*)?$")
    top_level_re = re.compile(r"^[A-Za-z0-9_-]+:\s*(?:#.*)?$")

    for line in lines:
        if not in_section:
            if header_re.match(line):
                in_section = True
            continue
        if line.strip() == "" or line.lstrip().startswith("#"):
            captured.append(line)
            continue
        if top_level_re.match(line):
            break
        captured.append(line)

    return "\n".join(captured)


def _extract_service_blocks(compose_text: str) -> dict[str, str]:
    services_block = _extract_top_level_block(compose_text, "services")
    lines = services_block.splitlines()

    service_indent: int | None = None
    for line in lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        service_indent = len(line) - len(stripped)
        break

    if service_indent is None:
        return {}

    blocks: dict[str, list[str]] = {}
    current_service: str | None = None
    svc_header_re = re.compile(rf"^ {{{service_indent}}}([A-Za-z0-9_-]+):\s*(?:#.*)?$")

    for line in lines:
        match = svc_header_re.match(line)
        if match:
            current_service = match.group(1)
            blocks[current_service] = []
            continue
        if current_service is not None:
            blocks[current_service].append(line)

    return {name: "\n".join(content) for name, content in blocks.items()}


def _extract_service_image(svc_block: str) -> str | None:
    for raw_line in svc_block.splitlines():
        clean = _strip_yaml_comment(raw_line).strip()
        if clean.startswith("image:"):
            return clean.split(":", 1)[1].strip().strip("\"'")
    return None


class TestPhase1DockerfilesAndScripts(unittest.TestCase):
    def test_dockerfiles_pin_base_images_and_use_non_root_user(self) -> None:
        for dockerfile in (MLFLOW_DOCKERFILE, JUPYTER_DOCKERFILE):
            with self.subTest(dockerfile=str(dockerfile)):
                self.assertTrue(dockerfile.is_file(), f"Missing {dockerfile}")
                content = dockerfile.read_text(encoding="utf-8")

                from_lines = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip().upper().startswith("FROM ")
                ]
                self.assertTrue(from_lines, f"No FROM instruction in {dockerfile}")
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

                user_lines = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip().upper().startswith("USER ")
                ]
                self.assertTrue(user_lines, f"No USER instruction in {dockerfile}")
                final_user = user_lines[-1].split(None, 1)[1].strip()
                self.assertNotIn(
                    final_user.lower(),
                    ("root", "0", "0:0"),
                    f"Dockerfile must run as non-root user, found: {final_user}",
                )

    def test_env_example_documents_required_variables(self) -> None:
        self.assertTrue(ENV_EXAMPLE_FILE.is_file(), "Missing infra/.env.example")
        content = ENV_EXAMPLE_FILE.read_text(encoding="utf-8")
        defined_keys: set[str] = set()
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key = line.split("=", 1)[0].strip()
            defined_keys.add(key)

        required_keys = {
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_DB",
            "POSTGRES_PORT",
            "MLFLOW_DB",
            "AIRFLOW_DB",
            "MINIO_ROOT_USER",
            "MINIO_ROOT_PASSWORD",
            "MINIO_API_PORT",
            "MINIO_CONSOLE_PORT",
            "MINIO_MLFLOW_BUCKET",
            "MLFLOW_S3_ACCESS_KEY",
            "MLFLOW_S3_SECRET_KEY",
            "MLFLOW_S3_ENDPOINT_URL",
            "MLFLOW_PORT",
            "MLFLOW_TRACKING_URI",
            "JUPYTER_PORT",
            "JUPYTER_TOKEN",
        }
        missing = sorted(required_keys - defined_keys)
        self.assertFalse(missing, f"Missing keys in infra/.env.example: {missing}")

    def test_scripts_exist_and_s3_policy_is_least_privilege(self) -> None:
        for script_name in (
            "init-minio.sh",
            "init-postgres.sh",
            "verify-phase1.sh",
            "mlflow-s3-policy.json",
        ):
            script_path = SCRIPTS_DIR / script_name
            self.assertTrue(script_path.is_file(), f"Missing {script_path}")
            self.assertGreater(
                script_path.stat().st_size, 0, f"Empty file: {script_path}"
            )

        policy_data = json.loads(
            (SCRIPTS_DIR / "mlflow-s3-policy.json").read_text(encoding="utf-8")
        )
        statements = policy_data.get("Statement", [])
        self.assertTrue(statements, "S3 policy must contain at least one Statement")
        for stmt in statements:
            actions = stmt.get("Action", [])
            if isinstance(actions, str):
                actions = [actions]
            self.assertNotIn("s3:*", actions, "Wildcard s3:* action is forbidden")
            resources = stmt.get("Resource", [])
            if isinstance(resources, str):
                resources = [resources]
            for res in resources:
                self.assertIn(
                    "mlflow-artifacts",
                    res,
                    f"Policy resource must be scoped to mlflow-artifacts: {res}",
                )


class TestPhase1DockerCompose(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not COMPOSE_FILE.is_file():
            raise AssertionError(f"Missing required compose file: {COMPOSE_FILE}")
        cls.compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
        cls.services = _extract_service_blocks(cls.compose_text)

    def test_required_services_network_and_volumes_present(self) -> None:
        for svc in EXPECTED_SERVICES:
            self.assertIn(svc, self.services, f"Missing service '{svc}' in compose")

        networks_block = _extract_top_level_block(self.compose_text, "networks")
        self.assertRegex(
            networks_block,
            r"(?m)^\s+mlops-net:",
            "Dedicated network 'mlops-net' must be defined",
        )

        volumes_block = _extract_top_level_block(self.compose_text, "volumes")
        for vol in ("pg_data", "minio_data"):
            self.assertRegex(
                volumes_block,
                rf"(?m)^\s+{re.escape(vol)}:",
                f"Persistent volume '{vol}' must be defined",
            )

    def test_no_latest_image_tags(self) -> None:
        for raw_line in self.compose_text.splitlines():
            clean = _strip_yaml_comment(raw_line).strip()
            if clean.startswith("image:"):
                image_val = clean.split(":", 1)[1].strip().strip("\"'")
                self.assertFalse(
                    image_val.endswith(":latest"),
                    f"Image must not use :latest tag: {image_val}",
                )
                self.assertTrue(
                    ":" in image_val or "@" in image_val,
                    f"Image must be pinned with explicit tag or digest: {image_val}",
                )

        for svc_name in ("postgres", "minio", "minio-init"):
            with self.subTest(service=svc_name):
                image_val = _extract_service_image(self.services[svc_name])
                self.assertIsNotNone(
                    image_val,
                    f"Service '{svc_name}' must declare a pinned image",
                )
                assert image_val is not None
                self.assertFalse(
                    image_val.endswith(":latest"),
                    f"Service '{svc_name}' must not use :latest: {image_val}",
                )
                self.assertRegex(
                    image_val,
                    r"(:[^:/\s]+|@sha256:[0-9a-f]+)$",
                    f"Service '{svc_name}' must pin an explicit tag or digest: {image_val}",
                )

    def test_all_published_ports_bound_to_localhost(self) -> None:
        for svc_name, svc_block in self.services.items():
            lines = svc_block.splitlines()
            in_ports = False
            ports_indent = 0
            for raw_line in lines:
                clean = _strip_yaml_comment(raw_line)
                stripped = clean.strip()
                if not stripped:
                    continue
                indent = len(clean) - len(clean.lstrip())
                if re.match(r"^ports:\s*$", stripped):
                    in_ports = True
                    ports_indent = indent
                    continue
                if in_ports:
                    if indent <= ports_indent and not stripped.startswith("-"):
                        in_ports = False
                        continue
                    if stripped.startswith("-"):
                        port_spec = stripped[1:].strip().strip("\"'")
                        self.assertTrue(
                            port_spec.startswith("127.0.0.1:"),
                            f"Service '{svc_name}' publishes port not bound to 127.0.0.1: {port_spec}",
                        )

    def test_all_services_define_resource_limits(self) -> None:
        for svc_name in EXPECTED_SERVICES:
            svc_block = self.services[svc_name]
            with self.subTest(service=svc_name):
                self.assertRegex(
                    svc_block,
                    r"(?m)^\s+deploy:\s*$",
                    f"Service '{svc_name}' missing deploy section",
                )
                self.assertRegex(
                    svc_block,
                    r"(?m)^\s+resources:\s*$",
                    f"Service '{svc_name}' missing resources section",
                )
                self.assertRegex(
                    svc_block,
                    r"(?m)^\s+limits:\s*$",
                    f"Service '{svc_name}' missing resource limits",
                )

    def test_mlflow_uses_serve_artifacts_and_least_privilege_s3_creds(self) -> None:
        mlflow_block = self.services["mlflow"]
        self.assertIn(
            "--serve-artifacts",
            mlflow_block,
            "mlflow service must enable --serve-artifacts proxy",
        )
        self.assertIn(
            "MLFLOW_S3_ACCESS_KEY",
            mlflow_block,
            "mlflow service must use dedicated MLFLOW_S3_ACCESS_KEY",
        )
        self.assertIn(
            "MLFLOW_S3_SECRET_KEY",
            mlflow_block,
            "mlflow service must use dedicated MLFLOW_S3_SECRET_KEY",
        )
        self.assertNotIn(
            "MINIO_ROOT_USER",
            mlflow_block,
            "mlflow service must never receive MINIO_ROOT_USER",
        )
        self.assertNotIn(
            "MINIO_ROOT_PASSWORD",
            mlflow_block,
            "mlflow service must never receive MINIO_ROOT_PASSWORD",
        )

    def test_jupyter_isolation_no_aws_or_minio_credentials(self) -> None:
        jupyter_block = self.services["jupyter"]
        self.assertIn(
            "MLFLOW_TRACKING_URI",
            jupyter_block,
            "jupyter service must define MLFLOW_TRACKING_URI",
        )
        self.assertNotRegex(
            jupyter_block,
            r"\b(?:AWS|MINIO|MLFLOW_S3|POSTGRES)_[A-Z0-9_]+\b",
            "jupyter service must not expose AWS_*, MINIO_*, MLFLOW_S3_* or POSTGRES_* variables",
        )

    def test_no_host_network_and_healthchecks_present(self) -> None:
        self.assertNotRegex(
            self.compose_text,
            r"(?m)^\s*network_mode:\s*host\b",
            "Runtime host networking (network_mode: host) must not be used in docker-compose.yml",
        )
        for svc_name in ("postgres", "minio", "mlflow", "jupyter"):
            with self.subTest(service=svc_name):
                self.assertRegex(
                    self.services[svc_name],
                    r"(?m)^\s+healthcheck:\s*$",
                    f"Service '{svc_name}' must define a real healthcheck",
                )


if __name__ == "__main__":
    unittest.main()
