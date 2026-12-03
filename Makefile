COMPOSE := docker compose --env-file infra/.env -f infra/docker-compose.yml

.PHONY: env-init build up down restart ps logs smoke-test lint test-unit test-integration verify-phase1 dvc-push dvc-pull airflow-train airflow-drift verify-phase2 serving-health verify-phase3 drift-run backup restore-drill verify-phase4 verify-phase5

env-init:
	@if [ ! -f infra/.env ]; then \
		cp infra/.env.example infra/.env; \
		FERNET_KEY=$$(python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())'); \
		python3 -c "from pathlib import Path; p = Path('infra/.env'); p.write_text(p.read_text().replace('REPLACE_WITH_VALID_FERNET_KEY_VIA_MAKE_ENV_INIT', '$${FERNET_KEY}'))"; \
		echo "Created infra/.env from infra/.env.example with a generated AIRFLOW_FERNET_KEY"; \
	else \
		echo "infra/.env already exists"; \
	fi

build:
	$(COMPOSE) build
	$(COMPOSE) --profile jobs build

up:
	$(COMPOSE) up -d --remove-orphans

down:
	$(COMPOSE) down

restart:
	$(COMPOSE) down
	$(COMPOSE) up -d

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f --tail=100

smoke-test:
	$(COMPOSE) --profile experimentation up -d jupyter
	$(COMPOSE) --profile experimentation exec -T jupyter python /workspace/src/models/train_baseline.py

lint:
	ruff check src monitoring airflow tests

test-unit:
	python3 -m unittest discover -s tests/unit -v

test-integration:
	python3 -m pytest tests/integration -v

verify-phase1:
	bash infra/scripts/verify-phase1.sh

dvc-push:
	@set -a && . ./infra/.env && set +a && \
	$(COMPOSE) --profile jobs run --rm --no-deps \
		-v "$(CURDIR):/workspace" -w /workspace \
		-e AWS_ACCESS_KEY_ID="$$DVC_S3_ACCESS_KEY" \
		-e AWS_SECRET_ACCESS_KEY="$$DVC_S3_SECRET_KEY" \
		runtime-sklearn-trainer dvc push

dvc-pull:
	@set -a && . ./infra/.env && set +a && \
	$(COMPOSE) --profile jobs run --rm --no-deps \
		-v "$(CURDIR):/workspace" -w /workspace \
		-e AWS_ACCESS_KEY_ID="$$DVC_S3_ACCESS_KEY" \
		-e AWS_SECRET_ACCESS_KEY="$$DVC_S3_SECRET_KEY" \
		runtime-sklearn-trainer dvc pull

airflow-train:
	$(COMPOSE) exec -T airflow-scheduler airflow dags trigger dag_model_training

airflow-drift:
	$(COMPOSE) exec -T airflow-scheduler airflow dags trigger dag_drift_monitoring

drift-run: airflow-drift

verify-phase2:
	bash infra/scripts/verify-phase2.sh

serving-health:
	curl -fsS "http://127.0.0.1:$${GATEWAY_PORT:-8000}/health"

verify-phase3:
	bash infra/scripts/verify-phase3.sh

backup:
	bash infra/scripts/backup.sh

restore-drill:
	@latest=$$(ls -1dt backups/*/ 2>/dev/null | head -n 1); \
	if [ -z "$$latest" ]; then \
		echo "No backup found in backups/. Run 'make backup' first." >&2; \
		exit 1; \
	fi; \
	bash infra/scripts/restore.sh --backup-dir "$$latest" --verify-drill

verify-phase4:
	bash infra/scripts/verify-phase4.sh

verify-phase5:
	bash infra/scripts/verify-phase5.sh
