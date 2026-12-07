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
- 2026-12-05 (M1): The dataset is pinned to Hugging Face revision `325bd4c` (release v1.2) in the config's new `dataset` section. Several roadmap quirks describe v1.0 and no longer apply; `DATA_NOTES.md` has the details.
- 2026-12-05 (M1): `sightline download` calls `huggingface_hub.snapshot_download` with the include patterns of upstream's `scripts/download.sh` instead of shelling out to that script. It also fetches `ball/` and the provider's `raw/*/*_tracker_box_metadata.xml`, but not `mot/`, calibration files or videos unless asked (`--video`).
- 2026-12-05 (M1): Raw files mirror the Hugging Face layout under `data/raw/`. Events go to one Parquet file per match (`data/parquet/{match}_events.parquet`) so `ingest --match` doesn't overwrite other matches.
- 2026-12-05 (M1): The tracking table adds `vx_mps` and `vy_mps` to the roadmap's columns, and `tracking.velocity_window_frames` (5) to the config.
- 2026-12-05 (M1): Duplicate (track, frame) rows keep the first in file order; interpolated rows copy identity columns from the row before the gap; velocity is null where the centred window isn't contiguous, rather than one-sided.
- 2026-12-05 (M1): GSR records with a null position are skipped and counted in the report; non-numeric or out-of-range (over 99) jerseys become null.
- 2026-12-05 (M1): BAS events keep the file's upper-case labels and use its `frame` field minus one; the loader rejects pre-v1.1 files, whose times ran on the match clock.
- 2026-12-05 (M1): The ball track isn't ingested: it is interpolated between annotated events, so it can't independently date a contact.
- 2026-12-05 (M1): SoccerTrack v2 tracks no officials in any half, so Phase 0 scores officials on the DFL open dataset (Bassek et al. 2025, CC BY 4.0) instead. Its matches J03WMX and J03WN1 track the referee and both assistants in every frame. Chosen by the user over detecting the referee in SoccerTrack video or modelling the position. A DFL ingest comes next, as a milestone of its own before M2; M3/M4 scope is to be revised, since DFL has official foul and tackle events. SoccerTrack's ingest stays for player-only work.
- 2026-12-05 (M1): Velocity follows the roadmap (5-frame centred difference), but on grid-stepped positions it alternates between 0 and about 6.5 m/s. M3 must smooth speeds before applying its closing-speed and stoppage thresholds.
