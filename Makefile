# Sightline Phase 0. Run `make` on its own to list targets.
# Pipeline targets call the `sightline` CLI; each is a stub until its milestone lands.

UV ?= uv
RUN := $(UV) run --locked

.DEFAULT_GOAL := help
.PHONY: help setup check format download ingest candidates serve score figures demo

help: ## List targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install Python 3.12 and every dependency into .venv
	$(UV) sync --locked

check: ## Lint, check formatting, type-check and test
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) mypy
	$(RUN) pytest

format: ## Apply ruff formatting and safe lint fixes
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

download: ## Fetch SoccerTrack v2 into data/raw/ (needs a Hugging Face login)
	$(RUN) sightline download

ingest: ## Clean tracks into data/parquet/ and write reports/ingest_report.md
	$(RUN) sightline ingest

candidates: ## Generate candidate duels for tagging (M3)
	$(RUN) sightline candidates

serve: ## Run the tagger and viewer backend (M4)
	$(RUN) sightline serve

score: ## Score every confirmed incident (M5)
	$(RUN) sightline score

figures: ## Rebuild every figure and table in reports/ (M5)
	$(RUN) sightline figures

demo: ## Run the demo viewer offline (M6)
	$(RUN) sightline demo
