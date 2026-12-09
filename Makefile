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

test: ## run the test suite (backend + eval)
	$(PY) -m pytest

test-web: ## run the frontend tests (vitest)
	cd frontend && npm test

data: ## download GoEmotions and build training/data/*.jsonl
	$(PY) training/prepare_data.py

smoke: ## 2-minute end-to-end check of the training chain, in a scratch dir
	$(PY) training/train.py --artifacts-dir /tmp/moodlens-smoke --backbone prajjwal1/bert-tiny --limit 200 --epochs 1 --batch-size 8
	$(PY) training/calibrate.py --artifacts-dir /tmp/moodlens-smoke --limit 200 --device cpu
	$(PY) training/export_onnx.py --artifacts-dir /tmp/moodlens-smoke --samples 8

bundle: ## build dist/moodlens-code.zip + the Colab notebook
	python3 colab/build_notebook.py
	mkdir -p dist
	rm -f dist/moodlens-code.zip
	zip -qr dist/moodlens-code.zip . \
		-x '.venv/*' 'node_modules/*' 'frontend/node_modules/*' 'frontend/dist/*' \
		   'training/data/*' 'training/artifacts/*' '.git/*' '*.db' \
		   'study/*' 'dist/*' \
		   '*/__pycache__/*' '.pytest_cache/*' '.ruff_cache/*'
	@du -h dist/moodlens-code.zip

baseline: data ## fit B2 (tf-idf + logreg), tune thresholds on dev
	$(PY) training/baselines.py

B3 ?= 0

eval: baseline ## write eval/reports/baselines.{md,json} (B3=1 adds the onnx artifact)
	$(PY) eval/evaluate.py $(if $(filter 1,$(B3)),--with-b3,)

isotonic: ## fit per-label isotonic curves on dev, write artifacts/isotonic.json
	$(PY) training/calibrate_isotonic.py --write

ood: ## fit + export the OOD character n-gram LM, threshold calibrated on dev
	$(PY) training/export_ood_lm.py --write

study: ## blank human-study sheets (10 raters + second annotator), answer key stripped
	$(PY) eval/human_study_analysis.py --make-templates study/ --raters 10
	@cp eval/reports/human_study_handout.md study/handout.md && echo "handout copied to study/handout.md"
	@echo "next: hand the sheets out, then run 'make study-check'"

study-check: ## validate returned sheets and print the analysis command
	-$(PY) eval/human_study_analysis.py --check --dir study/

pack2: ## build round 2's study pack (fresh items, balanced by the automated proxy)
	$(PY) eval/human_study_pack_v2.py --write

html-form2: ## study/form_v2.html — round 2, no code field, faces from study/faces_v2
	node eval/capture_faces.mjs --pack eval/reports/study_pack_v2.csv --out study/faces_v2
	$(PY) eval/make_html_form.py --pack eval/reports/study_pack_v2.csv --faces study/faces_v2 --out study/form_v2.html --no-code --write

faces: ## face-only screenshots for the 30 study items (needs UI :5173 + API :8000 up)
	node eval/capture_faces.mjs

form-questions: ## the 30 Google Form question titles (see eval/reports/human_study_form.md)
	$(PY) eval/google_form_import.py --emit-questions study/form_questions.txt

html-form: ## study/form.html (blank) + study/forms/form-rater-1..10, form-annotator (code pre-filled)
	$(PY) eval/make_html_form.py --write
	$(PY) eval/make_html_form.py --split study/forms

form-import: ## convert a Google Forms CSV export: make form-import FORM=~/Downloads/form.csv
	$(PY) eval/google_form_import.py --input "$(FORM)" --out study/form --annotator-code annotator

verify: ## parity + latency for whatever sits in training/artifacts
	$(PY) eval/verify_artifacts.py --threads 4 --report eval/reports/artifact_check.json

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
