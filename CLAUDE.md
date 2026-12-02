1. Build one milestone per session. Stop when its "Done when" list passes, then summarize what you built, what you assumed and what is left.
2. Read `docs/DATA_NOTES.md` and `docs/DECISIONS.md` at the start of every session.
3. Never `json.load` a GSR file; stream it.
4. Units are metres and seconds, frames are 25 fps, coordinates are centre-origin. Put units in names (`x_m`, `t_s`, `radius_m`).
5. Every physical constant and threshold lives in `config/default.yaml`, never in code.
6. Inspect real files before writing a parser, and never invent a field. Record what you find in `DATA_NOTES.md`.
7. Write geometry tests before geometry code, and keep the NumPy reference beside the Numba version.
8. Log every assumption or deviation from the roadmap as one line in `DECISIONS.md`.
9. `make check` must pass before you stop.
10. Do not build Phase 1+ features: 3D skeletons, head orientation, anticipation, apps, vendor adapters. Ask before changing the definition of V or the contact zone.
11. Keep data out of git, and keep `ATTRIBUTION.md` current for any dataset content in the demo.
12. Work on a branch named `m<N>-<topic>` (for example `m1-ingest`), never on `main`. When the milestone's "Done when" list and `make check` pass, push the branch and open a pull request into `main`; CI must be green before it merges. The user has the final say: if they tell you to commit, push or merge straight to `main`, do it without pushing back.
