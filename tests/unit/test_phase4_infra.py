from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.yml"
GPU_COMPOSE_FILE = REPO_ROOT / "infra" / "docker-compose.gpu.yml"
ENV_EXAMPLE_FILE = REPO_ROOT / "infra" / ".env.example"
TRAINING_REQUIREMENTS = REPO_ROOT / "docker" / "requirements-training.txt"
START_WORKER_SCRIPT = REPO_ROOT / "infra" / "scripts" / "start-prefect-worker.sh"
BACKUP_SCRIPT = REPO_ROOT / "infra" / "scripts" / "backup.sh"
RESTORE_SCRIPT = REPO_ROOT / "infra" / "scripts" / "restore.sh"
VERIFY_PHASE4_SCRIPT = REPO_ROOT / "infra" / "scripts" / "verify-phase4.sh"
PROMETHEUS_CONFIG_FILE = REPO_ROOT / "infra" / "prometheus" / "prometheus.yml"
ALERT_RULES_FILE = REPO_ROOT / "infra" / "prometheus" / "alert-rules.yml"
GRAFANA_DATASOURCE_FILE = (
    REPO_ROOT / "infra" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
)
GRAFANA_DASHBOARDS_PROVISIONING_FILE = (
    REPO_ROOT / "infra" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
)
GRAFANA_DASHBOARD_JSON = (
    REPO_ROOT / "monitoring" / "dashboards" / "mlops-observability.json"
)
K8S_DEPLOYMENT_FILE = REPO_ROOT / "infra" / "k8s" / "serving-deployment.yaml"
K8S_SERVICE_FILE = REPO_ROOT / "infra" / "k8s" / "serving-service.yaml"
K8S_HPA_FILE = REPO_ROOT / "infra" / "k8s" / "serving-hpa.yaml"
BACKUP_RESTORE_DOC = REPO_ROOT / "docs" / "backup-restore.md"
SCALING_GUIDE_DOC = REPO_ROOT / "docs" / "scaling-guide.md"
MAKEFILE = REPO_ROOT / "Makefile"
MONITORING_DIR = REPO_ROOT / "monitoring"
DRIFT_FLOW_FILE = REPO_ROOT / "pipelines" / "flows" / "drift_monitoring_flow.py"

PHASE4_MONITORING_SERVICES = (
    "prometheus",
    "grafana",
    "cadvisor",
    "node-exporter",
)

from tests.unit.test_phase1_infra import (  # noqa: E402
    _extract_service_blocks,
    _extract_service_image,
    _extract_top_level_block,
    _strip_yaml_comment,
)


def _extract_published_ports(svc_block: str) -> list[str]:
    ports: list[str] = []
    in_ports = False
    ports_indent = 0
    for raw_line in svc_block.splitlines():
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
                ports.append(stripped[1:].strip().strip("\"'"))
    return ports


def _strip_all_yaml_comments(text: str) -> str:
    return "\n".join(_strip_yaml_comment(line) for line in text.splitlines())


class TestPhase4Infrastructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
        cls.services = _extract_service_blocks(cls.compose_text)

    def test_monitoring_services_in_compose_are_pinned_hardened_and_bounded(self) -> None:
        self.assertNotRegex(
            self.compose_text,
            r"(?m)^\s*network_mode:\s*host\b",
            "network_mode: host must never be used in infra/docker-compose.yml",
        )

        for svc_name in PHASE4_MONITORING_SERVICES:
            with self.subTest(service=svc_name):
                self.assertIn(
                    svc_name,
                    self.services,
                    f"Missing Phase 4 service '{svc_name}' in docker-compose.yml",
                )
                svc_block = self.services[svc_name]
                image = _extract_service_image(svc_block)
                self.assertIsNotNone(
                    image,
                    f"Service '{svc_name}' must declare a pinned image",
                )
                assert image is not None
                self.assertFalse(
                    image.endswith(":latest"),
                    f"Service '{svc_name}' must not use :latest: {image}",
                )
                self.assertRegex(
                    image,
                    r"(:[^:/\s]+|@sha256:[0-9a-f]+)$",
                    f"Service '{svc_name}' must pin an explicit tag or digest: {image}",
                )
                self.assertRegex(
                    svc_block,
                    r"(?m)^\s+restart:\s*unless-stopped\s*$",
                    f"Service '{svc_name}' must set restart: unless-stopped",
                )
                self.assertRegex(
                    svc_block,
                    r"(?m)^\s+healthcheck:\s*$",
                    f"Service '{svc_name}' must define a healthcheck",
                )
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
                    f"Service '{svc_name}' missing deploy.resources.limits",
                )
                self.assertRegex(
                    svc_block,
                    r"(?m)^\s+-\s+mlops-net\s*$",
                    f"Service '{svc_name}' must attach to mlops-net",
                )

        for svc_name in ("prometheus", "grafana"):
            with self.subTest(ports_service=svc_name):
                ports = _extract_published_ports(self.services[svc_name])
                self.assertTrue(
                    ports,
                    f"Service '{svc_name}' must publish a localhost-bound port",
                )
                for port_spec in ports:
                    self.assertTrue(
                        port_spec.startswith("127.0.0.1:"),
                        f"Service '{svc_name}' port must bind strictly to 127.0.0.1: {port_spec}",
                    )

    def test_grafana_configuration_volumes_and_serving_secret_isolation(self) -> None:
        grafana_block = self.services["grafana"]
        self.assertRegex(
            grafana_block,
            r"(?s)depends_on:.*?prometheus:.*?condition:\s*service_healthy",
            "grafana must depend on prometheus with condition: service_healthy",
        )
        self.assertRegex(
            grafana_block,
            r"(?m)^\s+GF_SECURITY_ADMIN_USER:\s*\$\{GRAFANA_ADMIN_USER\}\s*$",
            "grafana must reference ${GRAFANA_ADMIN_USER} without hardcoded credentials",
        )
        self.assertRegex(
            grafana_block,
            r"(?m)^\s+GF_SECURITY_ADMIN_PASSWORD:\s*\$\{GRAFANA_ADMIN_PASSWORD\}\s*$",
            "grafana must reference ${GRAFANA_ADMIN_PASSWORD} without hardcoded credentials",
        )
        self.assertRegex(
            grafana_block,
            r'(?m)^\s+GF_USERS_ALLOW_SIGN_UP:\s*"?false"?\s*$',
            "grafana must disable self sign-up (GF_USERS_ALLOW_SIGN_UP: 'false')",
        )

        volumes_block = _extract_top_level_block(self.compose_text, "volumes")
        for vol_name in (
            "prometheus_data",
            "grafana_data",
            "inference_logs",
            "monitoring_reports",
        ):
            self.assertRegex(
                volumes_block,
                rf"(?m)^\s+{re.escape(vol_name)}:\s*$",
                f"Named volume '{vol_name}' must be declared in top-level volumes:",
            )

        for svc_name in ("gateway", "runtime-sklearn", "runtime-gbdt", "runtime-onnx"):
            svc_block = self.services[svc_name]
            self.assertNotRegex(
                _strip_all_yaml_comments(svc_block),
                r"\b(?:AWS|MINIO|MLFLOW_S3|DVC_S3|AUDIT_S3|POSTGRES)_[A-Z0-9_]+\b",
                f"{svc_name} must keep zero S3/MinIO/AWS/Postgres env vars",
            )

    def test_prometheus_config_and_alert_rules(self) -> None:
        self.assertTrue(PROMETHEUS_CONFIG_FILE.is_file(), f"Missing {PROMETHEUS_CONFIG_FILE}")
        prom_cfg = _strip_all_yaml_comments(
            PROMETHEUS_CONFIG_FILE.read_text(encoding="utf-8")
        )
        for target in (
            "gateway:8000",
            "runtime-sklearn:8001",
            "runtime-gbdt:8001",
            "runtime-onnx:8001",
            "audit-collector:8090",
            "pushgateway:9091",
            "cadvisor:8080",
            "node-exporter:9100",
        ):
            self.assertIn(
                target,
                prom_cfg,
                f"Prometheus config must scrape target '{target}'",
            )
        self.assertIn(
            "honor_labels: true",
            prom_cfg,
            "Prometheus pushgateway scrape job must enable honor_labels: true",
        )
        self.assertIn(
            "alert-rules.yml",
            prom_cfg,
            "Prometheus config must load alert-rules.yml in rule_files",
        )

        self.assertTrue(ALERT_RULES_FILE.is_file(), f"Missing {ALERT_RULES_FILE}")
        alert_rules = _strip_all_yaml_comments(
            ALERT_RULES_FILE.read_text(encoding="utf-8")
        )
        for alert_name in (
            "HighInferenceLatencyP95",
            "LowModelCacheHitRatio",
            "HighGatewayErrorRate",
            "SignificantDataDriftDetected",
        ):
            self.assertRegex(
                alert_rules,
                rf"(?m)^\s*-\s*alert:\s*{re.escape(alert_name)}\s*$",
                f"Missing Prometheus alert rule '{alert_name}'",
            )

    def test_grafana_provisioning_and_dashboard_json(self) -> None:
        self.assertTrue(GRAFANA_DATASOURCE_FILE.is_file(), f"Missing {GRAFANA_DATASOURCE_FILE}")
        ds_text = _strip_all_yaml_comments(
            GRAFANA_DATASOURCE_FILE.read_text(encoding="utf-8")
        )
        self.assertIn("type: prometheus", ds_text)
        self.assertIn("http://prometheus:9090", ds_text)

        self.assertTrue(
            GRAFANA_DASHBOARDS_PROVISIONING_FILE.is_file(),
            f"Missing {GRAFANA_DASHBOARDS_PROVISIONING_FILE}",
        )
        dash_prov = _strip_all_yaml_comments(
            GRAFANA_DASHBOARDS_PROVISIONING_FILE.read_text(encoding="utf-8")
        )
        self.assertIn("/var/lib/grafana/dashboards", dash_prov)

        self.assertTrue(GRAFANA_DASHBOARD_JSON.is_file(), f"Missing {GRAFANA_DASHBOARD_JSON}")
        dashboard = json.loads(GRAFANA_DASHBOARD_JSON.read_text(encoding="utf-8"))
        self.assertEqual(dashboard.get("uid"), "mlops-observability")
        panels = dashboard.get("panels")
        self.assertIsInstance(panels, list)
        self.assertGreater(len(panels), 0, "Grafana dashboard must define non-empty panels")

        expressions: list[str] = []
        for panel in panels:
            for target in panel.get("targets", []):
                expr = target.get("expr")
                if isinstance(expr, str):
                    expressions.append(expr)

        combined_exprs = "\n".join(expressions)
        self.assertIn(
            "histogram_quantile",
            combined_exprs,
            "Dashboard must include latency quantile queries (histogram_quantile)",
        )
        self.assertRegex(
            combined_exprs,
            r"http_requests_total\{[^}]*status_code",
            "Dashboard must include HTTP error rate queries",
        )
        self.assertIn(
            "mlops_data_drift_detected",
            combined_exprs,
            "Dashboard must query mlops_data_drift_detected",
        )
        self.assertRegex(
            combined_exprs,
            r"container_(?:cpu|memory)_",
            "Dashboard must include cAdvisor container resource queries",
        )
        self.assertRegex(
            combined_exprs,
            r"node_(?:cpu|memory)_",
            "Dashboard must include Node Exporter host resource queries",
        )

    def test_training_requirements_and_worker_startup_register_drift_monitoring(self) -> None:
        self.assertTrue(TRAINING_REQUIREMENTS.is_file(), f"Missing {TRAINING_REQUIREMENTS}")
        reqs = TRAINING_REQUIREMENTS.read_text(encoding="utf-8")
        self.assertRegex(
            reqs,
            r"(?m)^evidently==[^\s#]+$",
            "docker/requirements-training.txt must pin evidently==<version>",
        )

        self.assertTrue(START_WORKER_SCRIPT.is_file(), f"Missing {START_WORKER_SCRIPT}")
        worker_script = START_WORKER_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(
            "drift_monitoring_flow.py",
            worker_script,
            "start-prefect-worker.sh must register drift_monitoring_flow.py",
        )

    def test_backup_restore_and_verify_phase4_scripts(self) -> None:
        for script_path in (BACKUP_SCRIPT, RESTORE_SCRIPT, VERIFY_PHASE4_SCRIPT):
            with self.subTest(script=str(script_path.relative_to(REPO_ROOT))):
                self.assertTrue(script_path.is_file(), f"Missing {script_path}")
                self.assertGreater(
                    script_path.stat().st_size,
                    0,
                    f"Empty script: {script_path}",
                )

        for script_path in (BACKUP_SCRIPT, RESTORE_SCRIPT):
            content = script_path.read_text(encoding="utf-8")
            with self.subTest(hardening=str(script_path.relative_to(REPO_ROOT))):
                self.assertNotRegex(
                    content,
                    r"(?i)chmod\s+(?:-[a-zA-Z]+\s+)*0?777\b",
                    f"{script_path.name} must never use chmod 777",
                )
                self.assertNotRegex(
                    content,
                    r"[a-zA-Z0-9._/-]+:latest\b",
                    f"{script_path.name} must not reference any :latest image tag",
                )

    def test_scaling_assets_and_phase4_docs(self) -> None:
        self.assertTrue(GPU_COMPOSE_FILE.is_file(), f"Missing {GPU_COMPOSE_FILE}")
        gpu_text = _strip_all_yaml_comments(GPU_COMPOSE_FILE.read_text(encoding="utf-8"))
        self.assertRegex(gpu_text, r"(?m)^\s*-\s*driver:\s*nvidia\s*$")
        self.assertRegex(
            gpu_text,
            r"(?s)capabilities:\s*(?:\[\s*gpu\s*\]|\n\s*-\s*gpu\b)",
            "infra/docker-compose.gpu.yml must declare GPU capabilities",
        )
        self.assertNotIn(":latest", gpu_text)

        self.assertTrue(K8S_DEPLOYMENT_FILE.is_file(), f"Missing {K8S_DEPLOYMENT_FILE}")
        deploy_text = _strip_all_yaml_comments(
            K8S_DEPLOYMENT_FILE.read_text(encoding="utf-8")
        )
        self.assertNotIn(":latest", deploy_text)
        self.assertRegex(
            deploy_text,
            r"(?m)^\s*image:\s*\S+:\S+\s*$",
            "serving-deployment.yaml must specify a pinned image tag",
        )
        self.assertRegex(deploy_text, r"(?m)^\s*runAsNonRoot:\s*true\s*$")
        self.assertRegex(deploy_text, r"(?m)^\s*allowPrivilegeEscalation:\s*false\s*$")
        self.assertIn("path: /health\n", deploy_text)
        self.assertIn("path: /health/live", deploy_text)
        self.assertRegex(deploy_text, r"(?m)^\s*resources:\s*$")
        self.assertNotRegex(
            deploy_text,
            r"\b(?:AWS|MINIO|MLFLOW_S3|DVC_S3|POSTGRES)_[A-Z0-9_]+\b",
            "serving-deployment.yaml must not inject S3/MinIO/AWS/Postgres credentials",
        )

        self.assertTrue(K8S_SERVICE_FILE.is_file(), f"Missing {K8S_SERVICE_FILE}")
        self.assertGreater(K8S_SERVICE_FILE.stat().st_size, 0)
        self.assertIn("kind: Service", K8S_SERVICE_FILE.read_text(encoding="utf-8"))

        self.assertTrue(K8S_HPA_FILE.is_file(), f"Missing {K8S_HPA_FILE}")
        self.assertGreater(K8S_HPA_FILE.stat().st_size, 0)
        self.assertIn(
            "HorizontalPodAutoscaler",
            K8S_HPA_FILE.read_text(encoding="utf-8"),
        )

        for doc_path in (BACKUP_RESTORE_DOC, SCALING_GUIDE_DOC):
            with self.subTest(doc=str(doc_path.relative_to(REPO_ROOT))):
                self.assertTrue(doc_path.is_file(), f"Missing {doc_path}")
                self.assertGreater(doc_path.stat().st_size, 0, f"Empty {doc_path}")

    def test_env_example_and_makefile_phase4_targets(self) -> None:
        self.assertTrue(ENV_EXAMPLE_FILE.is_file(), "Missing infra/.env.example")
        defined_keys = {
            line.split("=", 1)[0].strip()
            for line in ENV_EXAMPLE_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#") and "=" in line
        }
        required_phase4_keys = {
            "PROMETHEUS_PORT",
            "GRAFANA_PORT",
            "GRAFANA_ADMIN_USER",
            "GRAFANA_ADMIN_PASSWORD",
            "AUDIT_ENABLED",
            "AUDIT_COLLECTOR_URL",
            "PUSHGATEWAY_URL",
            "MONITORING_REPORTS_DIR",
            "DRIFT_STATUS_PATH",
            "DRIFT_MONITORING_CRON",
            "ALERT_WEBHOOK_URL",
        }
        missing = sorted(required_phase4_keys - defined_keys)
        self.assertFalse(
            missing,
            f"Missing Phase 4 keys in infra/.env.example: {missing}",
        )

        makefile_text = MAKEFILE.read_text(encoding="utf-8")
        for target in ("drift-run:", "backup:", "restore-drill:", "verify-phase4:"):
            self.assertIn(
                target,
                makefile_text,
                f"Missing Makefile target '{target}'",
            )

    def test_phase4_python_static_security_audit(self) -> None:
        py_files = sorted(MONITORING_DIR.rglob("*.py"))
        self.assertTrue(py_files, "No Python files found under monitoring/")
        self.assertTrue(DRIFT_FLOW_FILE.is_file(), f"Missing {DRIFT_FLOW_FILE}")
        py_files.append(DRIFT_FLOW_FILE)

        for py_file in py_files:
            content = py_file.read_text(encoding="utf-8")
            with self.subTest(file=str(py_file.relative_to(REPO_ROOT))):
                self.assertNotRegex(
                    content,
                    r"/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+",
                    f"Found hardcoded local host path in {py_file}",
                )
                self.assertNotRegex(
                    content,
                    r"verify\s*=\s*False",
                    f"TLS verification must never be disabled (verify=False) in {py_file}",
                )
                self.assertNotRegex(
                    content,
                    r"\b(?:MINIO_ROOT|MLFLOW_S3)_[A-Z0-9_]+\b",
                    f"Forbidden MINIO_ROOT_* or MLFLOW_S3_* reference in {py_file}",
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
