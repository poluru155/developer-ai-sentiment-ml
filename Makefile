# Reproducible pipeline. `make help` lists the targets. Needs `uv` (https://docs.astral.sh/uv/).
PY := .venv/bin/python

.PHONY: help setup data test lint format all report clean-figures

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Create the virtualenv and install the package with dev tools
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

data:  ## Clean the raw CSV and seal the train/test split (needs work/data/stack-overflow-survey-2026-ai.csv)
	$(PY) -m devsurvey prepare

all:  ## Run every stage in dependency order (about 40 minutes)
	$(PY) -m devsurvey all

test:  ## Run the test suite
	$(PY) -m pytest

lint:  ## Lint and check formatting
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

format:  ## Auto-format and apply safe lint fixes
	$(PY) -m ruff check --fix src tests
	$(PY) -m ruff format src tests

figures:  ## Re-draw the model-comparison figures from saved tables (seconds)
	$(PY) -m devsurvey figures
