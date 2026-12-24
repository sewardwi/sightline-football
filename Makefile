# Sightline Phase 0. Run `make` on its own to list targets.
# Pipeline targets call the `sightline` CLI; each is a stub until its milestone lands.

UV ?= uv
RUN := $(UV) run --locked
# Datasets that download and ingest work on: soccertrack (SoccerTrack v2), dfl (DFL).
# For one only: `make download DATASETS=dfl`.
DATASETS ?= soccertrack dfl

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

download: ## Fetch DATASETS into data/raw/<dataset>/ (SoccerTrack needs a Hugging Face login)
	for dataset in $(DATASETS); do $(RUN) sightline download $$dataset || exit 1; done

ingest: ## Ingest DATASETS into data/parquet/<dataset>/ and reports/ingest_report_<dataset>.md
	for dataset in $(DATASETS); do $(RUN) sightline ingest $$dataset || exit 1; done

candidates: ## Find candidates (DFL duels and handballs) into data/sightline.db and reports/candidates_report.md
	$(RUN) sightline candidates

serve: ## Run the tagger and viewer backend (M4)
	$(RUN) sightline serve

score: ## Score every confirmed incident (M5)
	$(RUN) sightline score

figures: ## Rebuild every figure and table in reports/ (M5)
	$(RUN) sightline figures

demo: ## Run the demo viewer offline (M6)
	$(RUN) sightline demo
