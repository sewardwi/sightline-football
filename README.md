# Sightline

[![CI](https://github.com/sewardwi/sightline-football/actions/workflows/ci.yml/badge.svg)](https://github.com/sewardwi/sightline-football/actions/workflows/ci.yml)

Sightline measures how much of a foul a referee could actually see. For each incident it draws sight lines from the official's eye to the contact zone between two players, checks which ones other bodies block, and scores visibility frame by frame over the 2 seconds before contact.

This repo is **Phase 0**: a 2D prototype built on open tracking data ([SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/)), scheduled for Dec 2026 to Feb 2027 ahead of the MIT Sloan Sports Analytics Conference.

## What Phase 0 does

- Ingests tracking and ball events for all 10 SoccerTrack v2 matches into Parquet.
- Models players as vertical cylinders and computes **V(t)**, the share of 25 contact-zone points the official can see at each frame.
- Scores each incident: mean visibility V̄, visibility at contact, distance band, a placeholder viewing-quality score Q, and an uncertainty range from position jitter.
- Generates candidate duels and provides a web tool for hand-tagging them.
- Includes a demo viewer with a top-down replay, sight lines, a V(t) chart and an incident card.

Phase 0 does **not** test whether visibility predicts referee errors, because the dataset has no expert verdicts on calls. That question is for Phase 1, which adds 3D skeletons and head orientation.

## Status

M0 (repo scaffold) and M1 (data ingest) are done: `make download ingest` turns all 20 SoccerTrack v2 halves into cleaned Parquet tracks and writes [reports/ingest_report.md](reports/ingest_report.md). Later pipeline commands are stubs that name the milestone that builds them. The [roadmap](docs/ROADMAP_PHASE0.md) lists all nine milestones and their acceptance criteria.

**Data change:** SoccerTrack v2 doesn't track the referee or assistants (and its positions sit on a 1.05 m × 0.68 m grid), so officials will be scored on two Bundesliga matches from the DFL open dataset, which tracks all three officials. A DFL ingest is the next milestone. See [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## Quickstart

You need [uv](https://docs.astral.sh/uv/); `make setup` installs Python 3.12 for you if it isn't already on your machine. Node.js is needed once the web app lands in M4. The dataset is gated on Hugging Face: accept its terms at [huggingface.co/datasets/atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), then run `uv run hf auth login` with a Read token. The raw GSR files total about 56 GB (2.7 GB per half), so check your disk space before `make download`; the cleaned Parquet is about 120 MB.

```sh
make setup        # install Python 3.12 and dependencies into .venv
make check        # ruff, mypy and pytest
make download     # fetch SoccerTrack v2 tracking (GSR) and events (BAS)
make ingest       # clean tracks into data/parquet/, write the ingest report
make candidates   # generate candidate duels for tagging                    (M3)
make serve        # start the tagging tool                                  (M4)
make score        # score every confirmed incident                          (M5)
make figures      # rebuild every figure and table into reports/            (M5)
make demo         # run the demo viewer offline                             (M6)
```

Run `make` on its own to list targets, or `uv run sightline --help` to list CLI commands. Until its milestone lands, a pipeline command says which milestone builds it and exits with an error.

## Workflow

Each change happens on its own branch (one per milestone, such as `m1-ingest`) and merges into `main` through a pull request. [CI](.github/workflows/ci.yml) runs `make setup` and `make check` on every pull request and every push to `main`; merge once it's green.

## Stack

Python 3.12 with a Typer CLI (`sightline`), NumPy and Numba for ray–cylinder tests, Polars and Parquet for tracking data, SQLite for incidents and labels, and FastAPI for the backend. The web app uses Vite, TypeScript and three.js. Every physical constant and threshold lives in [config/default.yaml](config/default.yaml), which `src/sightline/config.py` validates.

## Docs

- [Phase 0 roadmap](docs/ROADMAP_PHASE0.md): scope, the visibility formula, data quirks, interfaces, milestones, tests and the exit gate.
- [CLAUDE.md](CLAUDE.md): working rules for Claude Code sessions.
- [Data notes](docs/DATA_NOTES.md): what the real data files contain (written in M1).
- [Decisions](docs/DECISIONS.md): assumptions and deviations from the roadmap, one line each.

## Data and attribution

SoccerTrack v2 data is licensed CC BY 4.0 and its code is MIT, so commercial use is allowed with attribution. [ATTRIBUTION.md](ATTRIBUTION.md) has the credit line and citation. Downloaded data lives in `data/` and stays out of git.
