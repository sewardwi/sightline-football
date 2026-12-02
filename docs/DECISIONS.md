# Decisions

Assumptions and deviations from the [roadmap](ROADMAP_PHASE0.md), one line each, oldest first. Read this at the start of every session, and add a line whenever you assume something the roadmap doesn't say or depart from what it does.

- 2026-12-01 (M0): Python is pinned to 3.12 (`.python-version`, `requires-python = ">=3.12,<3.13"`); `uv sync` downloads it if it's missing.
- 2026-12-01 (M0): `pyproject.toml` declares the whole Phase 0 stack now, so later milestones add code rather than dependencies. uvicorn (to run FastAPI) and PyYAML (to read the config) are implied by the roadmap but not named in it.
- 2026-12-01 (M0): The package version is `0.1.0.dev0` until M8 tags `v0.1.0`.
- 2026-12-01 (M0): `make setup` runs `uv sync --locked` and the other targets run `uv run --locked`, so a stale `uv.lock` fails loudly instead of being silently rewritten.
- 2026-12-01 (M0): The Makefile adds `help` (the default target) and `format` to the roadmap's targets.
- 2026-12-01 (M0): `config/default.yaml` stays at the repo root, and `sightline.config.DEFAULT_CONFIG_PATH` finds it relative to the source tree, which relies on the editable install `uv sync` makes.
- 2026-12-01 (M0): Config sections reject unknown keys, NaN and infinity, and are read-only once loaded.
- 2026-12-01 (M0): `default.yaml` holds only the constants from the roadmap's method and data sections; M1, M3, M4, M5 and M7 add their own thresholds (velocity window, candidate rules, tagger window, sensitivity grid, ghost search) when they're built.
- 2026-12-01 (M0): Distance bands include their lower edge and exclude their upper edge (10.99 m is `under_11m`, 11.0 m is `11_15m`); the last band is open-ended.
- 2026-12-01 (M0): `window.seconds × tracking.fps` must come to a whole number of frames; validation rejects anything else rather than rounding.
- 2026-12-01 (M0): Contact-zone validation rejects grids whose points would coincide (several offsets with zero half-width, or several heights with equal min and max).
- 2026-12-01 (M0): CLI commands are `download`, `ingest`, `candidates`, `labels export`, `serve`, `score`, `figures` and `demo`; `demo-static` and any ghost command wait for M6 and M7.
- 2026-12-01 (M0): Stub commands name the milestone that builds them and exit with status 1, so a `make` pipeline fails instead of silently passing.
- 2026-12-01 (M0): `web/` is a placeholder until M4; `make setup` and `make check` cover Python only.
- 2026-12-01 (M0): mypy runs in strict mode with the pydantic plugin on `src/sightline` only; ruff lints the tests but they aren't type-checked.
- 2026-12-01 (M0): `.gitignore` anchors `/data/` to the repo root so it doesn't also hide the `src/sightline/data/` package.
- 2026-12-02 (CI): GitHub Actions runs `make setup` and `make check` on Ubuntu for every pull request and push to `main`, with uv pinned to 0.12.17 (the version that wrote `uv.lock`); bump the pin when the lock is regenerated with a newer uv.
- 2026-12-02 (CI): CLI tests strip ANSI codes before reading `--help` output, because Typer forces coloured output when `GITHUB_ACTIONS` is set.
