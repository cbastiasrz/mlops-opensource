COMPOSE := docker compose --env-file infra/.env -f infra/docker-compose.yml

.PHONY: env-init build up down restart ps logs smoke-test lint test-unit test-integration verify-phase1 dvc-push dvc-pull prefect-run verify-phase2 serving-health verify-phase3 drift-run backup restore-drill verify-phase4

env-init:
	@if [ ! -f infra/.env ]; then \
		cp infra/.env.example infra/.env; \
		echo "Created infra/.env from infra/.env.example"; \
	else \
		echo "infra/.env already exists"; \
	fi

build:
	$(COMPOSE) build
	$(COMPOSE) --profile jobs build

up:
	$(COMPOSE) up -d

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
	ruff check src pipelines monitoring tests

test-unit:
	python3 -m unittest discover -s tests/unit -v

test-integration:
	python3 -m pytest tests/integration -v

verify-phase1:
	bash infra/scripts/verify-phase1.sh

dvc-push:
	$(COMPOSE) exec -T prefect-worker sh -c 'AWS_ACCESS_KEY_ID="$$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$$DVC_S3_SECRET_KEY" dvc push'

dvc-pull:
	$(COMPOSE) exec -T prefect-worker sh -c 'AWS_ACCESS_KEY_ID="$$DVC_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$$DVC_S3_SECRET_KEY" dvc pull'

prefect-run:
	$(COMPOSE) exec -T prefect-worker prefect deployment run "training-pipeline/breast-cancer-training"

verify-phase2:
	bash infra/scripts/verify-phase2.sh

serving-health:
	curl -fsS "http://127.0.0.1:$${GATEWAY_PORT:-8000}/health"

verify-phase3:
	bash infra/scripts/verify-phase3.sh

drift-run:
	$(COMPOSE) exec -T prefect-worker prefect deployment run "drift-monitoring-pipeline/breast-cancer-drift-monitoring"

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
