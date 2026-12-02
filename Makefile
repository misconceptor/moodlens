PY := .venv/bin/python
PIP := .venv/bin/pip
PORT ?= 8000

.PHONY: help venv install run dev test lint fmt docker-build docker-up docker-down clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv: ## create the virtualenv
	python3 -m venv .venv

install: venv ## install runtime + dev dependencies
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e ".[dev]"

run: ## run the API (no reload) on $(PORT)
	$(PY) -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $(PORT)

dev: ## run the API with reload
	$(PY) -m uvicorn app.main:app --app-dir backend --reload --port $(PORT)

test: ## run the test suite
	$(PY) -m pytest

data: ## download GoEmotions and build training/data/*.jsonl
	$(PY) training/prepare_data.py

baseline: data ## fit B2 (tf-idf + logreg), tune thresholds on dev
	$(PY) training/baselines.py

eval: baseline ## write eval/reports/baselines.{md,json}
	$(PY) eval/evaluate.py

lint: ## ruff check
	.venv/bin/ruff check backend eval training

fmt: ## ruff format + fix
	.venv/bin/ruff check --fix backend eval training
	.venv/bin/ruff format backend eval training

docker-build: ## build the image
	docker build -f docker/Dockerfile -t moodlens:dev .

docker-up: ## docker compose up --build
	docker compose -f docker/docker-compose.yml up --build

docker-down: ## docker compose down
	docker compose -f docker/docker-compose.yml down

clean: ## remove caches and the local database
	rm -rf .pytest_cache **/__pycache__ moodlens.db .ruff_cache
