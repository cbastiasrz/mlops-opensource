COMPOSE := docker compose --env-file infra/.env -f infra/docker-compose.yml

.PHONY: smoke-test test-unit

smoke-test:
	$(COMPOSE) exec -T jupyter python /workspace/src/models/train_baseline.py

test-unit:
	python3 -m unittest discover -s tests/unit -v
