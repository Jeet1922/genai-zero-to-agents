# Common course commands. Every target is a thin wrapper around a uv command,
# so learners without `make` can copy the command on the right-hand side.

.DEFAULT_GOAL := help
.PHONY: help setup doctor test lint format run-lesson verify-lessons links clean

# Dependency groups each module needs (see [dependency-groups] in pyproject.toml).
# `make setup MODULE=01` installs them on top of what you already have (--inexact).
GROUPS_00 :=
GROUPS_01 := python
GROUPS_02 := python ml
GROUPS_03 := python ml nlp
GROUPS_04 := python llm nlp
GROUPS_05 := python llm nlp vector
GROUPS_06 := python llm nlp vector rag
GROUPS_07 := python llm nlp vector
GROUP_FLAGS := $(foreach g,$(GROUPS_$(MODULE)),--group $(g))

help: ## Show available commands
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  make %-16s %s\n", $$1, $$2}'

setup: ## Install core deps (+ a module's groups with MODULE=NN)
	uv sync --inexact $(GROUP_FLAGS)

doctor: ## Check your environment and print a PASS/WARN/FAIL report
	uv run python scripts/doctor.py

test: ## Run all offline tests (no network, no model, no keys)
	uv run pytest

lint: ## Lint, format check, type check, and course content checks
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run python scripts/check_structure.py
	uv run python scripts/check_language_mentions.py

format: ## Auto-fix lint issues and format code
	uv run ruff check . --fix
	uv run ruff format .

run-lesson: ## Run one lesson: make run-lesson LESSON=01-python-for-developers/01-pythons-mental-model
	@test -n "$(LESSON)" || (echo "Usage: make run-lesson LESSON=<module-folder>/<lesson-folder>"; exit 2)
	uv run python modules/$(LESSON)/main.py

verify-lessons: ## Run every lesson's main.py (or MODULE=NN) and save output to outputs/
	uv run python scripts/run_lessons.py $(if $(MODULE),--module $(MODULE))

links: ## Check every link in every Markdown file (needs internet)
	uv run python scripts/check_links.py

clean: ## Remove caches and generated output (keeps .venv and downloaded models)
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache outputs
