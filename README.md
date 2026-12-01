# Sightline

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

Nothing is built yet. Milestone M0 (repo scaffold) comes first. The roadmap lists all nine milestones and their acceptance criteria.

## Quickstart (planned)

These commands will work once the milestones land. You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Node.js. The raw GSR files are about 2.7 GB per half (20 halves), so check you have enough disk space first.

```sh
make setup        # create the uv environment and install dependencies
make check        # run ruff, mypy and pytest
make download     # fetch SoccerTrack v2 tracking (GSR) and events (BAS)
make ingest       # stream GSR into data/parquet/
make candidates   # generate candidate duels for tagging
make serve        # start the tagging tool
make score        # score every confirmed incident
make figures      # rebuild every figure and table into reports/
make demo         # run the demo viewer offline
```

## Stack

Python 3.12 with a Typer CLI (`sightline`), NumPy and Numba for ray–cylinder tests, Polars and Parquet for tracking data, SQLite for incidents and labels, and FastAPI for the backend. The web app uses Vite, TypeScript and three.js. Every physical constant and threshold lives in `config/default.yaml`.

## Docs

- [Phase 0 roadmap](<docs/Sightline — Phase 0 Build Roadmap (for Claude Code).md>): scope, the visibility formula, data quirks, interfaces, milestones, tests and the exit gate.
- `CLAUDE.md`: working rules for Claude Code sessions (created in M0).
- `docs/DATA_NOTES.md` and `docs/DECISIONS.md`: what the real data contains, plus any assumptions or deviations from the roadmap (written during the build).

## Data and attribution

SoccerTrack v2 data is licensed CC BY 4.0 and its code is MIT, so commercial use is allowed with attribution. Credit goes in `ATTRIBUTION.md`. Downloaded data lives in `data/` and stays out of git.
