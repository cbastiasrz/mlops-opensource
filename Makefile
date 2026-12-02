COMPOSE := docker compose --env-file infra/.env -f infra/docker-compose.yml

.PHONY: env-init build up down restart ps logs smoke-test test-unit verify-phase1

env-init:
	@if [ ! -f infra/.env ]; then \
		cp infra/.env.example infra/.env; \
		echo "Created infra/.env from infra/.env.example"; \
	else \
		echo "infra/.env already exists"; \
	fi

build:
	$(COMPOSE) build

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
	$(COMPOSE) exec -T jupyter python /workspace/src/models/train_baseline.py

test-unit:
	python3 -m unittest discover -s tests/unit -v

verify-phase1:
	bash infra/scripts/verify-phase1.sh
