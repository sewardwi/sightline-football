# Sightline

[![CI](https://github.com/sewardwi/sightline-football/actions/workflows/ci.yml/badge.svg)](https://github.com/sewardwi/sightline-football/actions/workflows/ci.yml)

Sightline measures how much of a foul a referee could actually see. For each incident it draws sight lines from the official's eye to the contact zone between two players, checks which ones other bodies block, and scores visibility frame by frame over the 2 seconds before contact.

This repo is **Phase 0**: a 2D prototype built on open tracking data, scheduled for Dec 2026 to Feb 2027 ahead of the MIT Sloan Sports Analytics Conference.

## Datasets

| Dataset | What it has | Phase 0 uses it for |
| --- | --- | --- |
| [SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/) | 10 university matches: players on a 1.05 m × 0.68 m grid, ball-action events, video. No officials. | Player-only work |
| [DFL open data](https://doi.org/10.6084/m9.figshare.28196177.v1) (Bassek et al. 2025) | 7 German professional matches: continuous positions, the ball, official DFL events. Two Bundesliga matches also track the referee and both assistants. | Scoring officials |

Both are ingested into the same tracking table. Each dataset has its own folders (`data/raw/<dataset>/`, `data/parquet/<dataset>/`, `reports/ingest_report_<dataset>.md`), where `<dataset>` is `soccertrack` or `dfl`, and [docs/DATA_NOTES.md](docs/DATA_NOTES.md) labels every finding with the dataset it's about.

## What Phase 0 does

- Ingests tracking and events from both datasets into one Parquet tracking table: all 10 SoccerTrack v2 matches and all 7 DFL matches.
- Models players as vertical cylinders and computes **V(t)**, the share of 25 contact-zone points the official can see at each frame.
- Scores each incident: mean visibility V̄, visibility at contact, distance band, a placeholder viewing-quality score Q, and an uncertainty range from position jitter.
- Generates candidate duels and provides a web tool for hand-tagging them.
- Includes a demo viewer with a top-down replay, sight lines, a V(t) chart and an incident card.

Phase 0 does **not** test whether visibility predicts referee errors, because neither dataset has expert verdicts on calls. That question is for Phase 1, which adds 3D skeletons and head orientation.

## Status

M0 (repo scaffold), M1 (SoccerTrack v2 ingest), M1b (DFL ingest), M2 (geometry and visibility engine), M3 (incident candidates and store) and M4 (tagging tool) are done. `make download ingest` turns all 20 SoccerTrack v2 halves and all 14 DFL halves into cleaned Parquet tracks, and writes [reports/ingest_report_soccertrack.md](reports/ingest_report_soccertrack.md) and [reports/ingest_report_dfl.md](reports/ingest_report_dfl.md). The engine (`sightline.visibility.engine.visibility_series`) computes V(t) for one official and incident, plus its spread under 64 position-jitter draws, in about 15 ms; it has no CLI command until M5's `sightline score`. `make candidates` finds 816 candidates (fouls, handballs, tackles and proximity encounters, including contact after the whistle) in the two DFL matches that track officials, each with a contact frame found in the tracking, and stores them in `data/sightline.db` with a tagging queue; [reports/candidates_report.md](reports/candidates_report.md) shows what it found. `make serve` opens the tagger at <http://127.0.0.1:8000/>: a top-down replay of each candidate with the referee and assistants, where a tag is confirming the duel, checking A, B and the contact frame, and giving a confidence; the referee's decision comes pre-filled from DFL's events. `make labels` exports the labels to `data/labels.csv`. Later pipeline commands are stubs that name the milestone that builds them. The [roadmap](docs/ROADMAP_PHASE0.md) lists the milestones and their acceptance criteria.

**Data change:** SoccerTrack v2 doesn't track the referee or assistants, so officials are scored on the two Bundesliga matches in the DFL open data, which track the referee and both assistants in every frame. M1b was added to the roadmap for that ingest. See [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/) 22 or later; `make setup` installs Python 3.12 for you if it isn't already on your machine, and the web app's packages into `web/node_modules/`.

- **DFL** downloads from figshare with no account: 2.6 GB of XML, and about 200 MB of Parquet once ingested.
- **SoccerTrack v2** is gated on Hugging Face: accept its terms at [huggingface.co/datasets/atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), then run `uv run hf auth login` with a Read token. Its raw GSR files total about 56 GB (2.7 GB per half), so check your disk space; the cleaned Parquet is about 130 MB.

`make download` and `make ingest` work on both datasets; add `DATASETS=dfl` (or `DATASETS=soccertrack`) for one. The CLI takes the dataset as an argument: `uv run sightline ingest dfl --match J03WMX`.

```sh
make setup        # install Python 3.12 and dependencies into .venv, and the web app's
make check        # ruff, mypy, pytest, tsc and vitest
make download     # fetch both datasets into data/raw/<dataset>/
make ingest       # clean tracks into data/parquet/<dataset>/, write the ingest reports
make candidates   # find candidates into data/sightline.db, write the report
make serve        # build and start the tagger at http://127.0.0.1:8000/
make labels       # export the labels to data/labels.csv
make score        # score every confirmed incident                          (M5)
make figures      # rebuild every figure and table into reports/            (M5)
make demo         # run the demo viewer offline                             (M6)
```

Run `make` on its own to list targets, or `uv run sightline --help` to list CLI commands. Until its milestone lands, a pipeline command says which milestone builds it and exits with an error.

## Workflow

Each change happens on its own branch (one per milestone, such as `m1b-dfl-ingest`) and merges into `main` through a pull request. [CI](.github/workflows/ci.yml) runs `make setup` and `make check`, then builds the tagger, on every pull request and every push to `main`; merge once it's green.

## Stack

Python 3.12 with a Typer CLI (`sightline`), NumPy and Numba for ray–cylinder tests, Polars and Parquet for tracking data, SQLite for incidents and labels, and FastAPI for the backend. The web app uses Vite, TypeScript and three.js. Every physical constant and threshold lives in [config/default.yaml](config/default.yaml), which `src/sightline/config.py` validates.

## Docs

- [Phase 0 roadmap](docs/ROADMAP_PHASE0.md): scope, the visibility formula, data quirks, interfaces, milestones, tests and the exit gate.
- [CLAUDE.md](CLAUDE.md): working rules for Claude Code sessions.
- [Data notes](docs/DATA_NOTES.md): what each dataset's real files contain, labelled by dataset.
- [Decisions](docs/DECISIONS.md): assumptions and deviations from the roadmap, one line each.

## Data and attribution

Both datasets are licensed CC BY 4.0 (SoccerTrack v2's code is MIT), so commercial use is allowed with attribution. [ATTRIBUTION.md](ATTRIBUTION.md) has each dataset's credit line and citation. Downloaded data lives in `data/` and stays out of git; the only dataset content in the repo is a 30 s test clip from each.
