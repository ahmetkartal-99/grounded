# grounded — common tasks
#
# Run `make help` to see everything. Targets are thin wrappers around the
# tools below so the commands you run locally are the same ones CI runs.

PYTHON ?= python
CORPUS ?= data/sample_corpus

.DEFAULT_GOAL := help

.PHONY: help install test lint typecheck check ingest ask serve eval clean

help: ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with dev dependencies.
	$(PYTHON) -m pip install -e ".[dev]"

test: ## Run the unit test suite (no API key required).
	$(PYTHON) -m pytest

lint: ## Lint with ruff.
	$(PYTHON) -m ruff check .

typecheck: ## Type-check with mypy.
	$(PYTHON) -m mypy src

check: lint typecheck test ## Run lint, type-check, and tests.

ingest: ## Build the index from the sample corpus (CORPUS=path to override).
	$(PYTHON) -m grounded.cli ingest $(CORPUS)

ask: ## Ask a one-off question (Q="your question").
	$(PYTHON) -m grounded.cli ask "$(Q)"

serve: ## Start the API + web UI on http://127.0.0.1:8000.
	$(PYTHON) -m grounded.cli serve

eval: ## Run the evaluation suite against the sample corpus.
	$(PYTHON) evals/run_evals.py --reindex

clean: ## Remove caches and the generated index.
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__ data/index
