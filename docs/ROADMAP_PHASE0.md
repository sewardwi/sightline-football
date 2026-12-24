# Sightline — Phase 0 Build Roadmap (for Claude Code)

Nov 30, 2026 · @William Seward

## Goal and how to use this doc

Phase 0 builds a working 2D referee-visibility prototype on open tracking data in about 12 weeks (Dec 2026 to Feb 2027). It ends with visibility scored on 50+ real incidents, an end-to-end demo, and a short technical write-up, ready for the MIT Sloan Sports Analytics Conference in late February 2027.

This doc is written as a build spec for Claude Code. To use it:

1. Export this doc as Markdown and save it in an empty repo as `docs/ROADMAP_PHASE0.md`.
2. Copy the "Working rules for Claude Code" section into `CLAUDE.md` at the repo root, so it loads every session.
3. Start Claude Code with: *"Read docs/ROADMAP\_PHASE0.md. Build milestone M0 only. When its acceptance criteria pass, stop and summarize what you built and what you assumed."*
4. Review, then ask for the next milestone. One milestone per session keeps context small and gives you a checkpoint to correct course.

The source of truth for product intent is the [Sightline plan](https://claude.ai/artifact/ALNRwv2DaY6oUw5WZkBcdD). Where this doc and the plan disagree on Phase 0 scope, this doc wins.

## Scope

Phase 0 proves the visibility engine works on real matches. It does not test whether visibility predicts referee errors; that is the Phase 1 gate.

**In scope:**

- Ingest SoccerTrack v2 tracking and ball events for all 10 matches into a fast local format.
- A 2D visibility engine: players as vertical cylinders, rays from each official's eye to the contact zone, V(t) over the 2 s before contact.
- Incident scores: mean and contact-frame visibility, distance band, a placeholder viewing-quality score, and an uncertainty band from tracking noise.
- Candidate duels (and, from 2026-12-23, handballs) generated from events and player proximity, plus a tagging tool so William can hand-tag about 100 duels.
- A demo viewer: top-down replay with sight lines, V(t) and an incident card.
- One command that rebuilds every figure and table for a short technical write-up.

**Out of scope:**

| Not in Phase 0 | Why | Phase |
| --- | --- | --- |
| 3D skeletons and capsule bodies | No public skeletal data; comes through a research partner | 1 |
| Head orientation | Not observable from 2D foot positions | 1 |
| Testing visibility against referee errors | SoccerTrack v2 has no expert verdicts on calls | 1 |
| Ghost referee: the best viewing position each official could have reached, and a better route to it | Moved out of Phase 0 on 2026-12-23 (it was the M7 stretch goal); the full version needs kinematic reachable sets fitted to each referee's GPS | 1 |
| Assistant offside-alignment scoring | Built on the Phase 1 engine | 1 |
| Referee and assistant apps, match prep, anticipation score | Product work after the Phase 1 gate | 2–3 |
| Vendor feed adapters, Postgres, auth | Not needed for a local prototype | 2–3 |

## What the engine computes

For each incident, the engine measures what share of the contact zone an official could see, frame by frame, over the 2 s before contact. Research says seeing the contact zone matters more than viewing angle, and that error rises at short and long range; occlusion by other players has never been measured from tracking data.

```latex
V(t) = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\left[\,\overline{e(t)\,p_i(t)} \cap B(t) = \varnothing\,\right]
```

Here e(t) is the official's eye point, p\_i(t) are N sample points on the contact zone, and B(t) is the set of occluding bodies at frame t.

**Phase 0 geometry.** All values live in `config/default.yaml`.

| Parameter | Default | Notes |
| --- | --- | --- |
| Body model | Vertical cylinder at each tracked foot position | Phase 1 swaps in capsules built from skeletal joints |
| Body radius | 0.30 m | `body.radius_m` |
| Body height | 1.80 m | `body.height_m` |
| Official eye height | 1.65 m | `official.eye_height_m` |
| Contact zone | 25 points centred on the midpoint of duel players A and B: 5 offsets along the line perpendicular to A→B (−0.3 to +0.3 m) × 5 heights (0.1 to 1.3 m) | `contact.*`; side-on officials see it all, officials behind A or B lose it. In a handball the ball stands in for B: the zone lies between A and the ball's offset from A at t0, and moves with A (added in M3). The ball blocks nothing |
| Occluders | Every tracked body except the official, including A and B | A body never blocks a sample point inside its own footprint. A body whose footprint holds the official's eye counts only as its half beyond the eye: it blocks sight lines heading to its side, none heading away (added in M2) |
| Window | 50 frames (2.0 s at 25 fps) ending at contact frame t0 | `window.seconds` |
| Officials | The referee; assistants too if the data tracks them | Checked in M1 |

**Incident outputs:** V̄ (mean over the window), V(t0), V\_min, distance from official to contact midpoint at t0, distance band, Q, the p10–p90 range of V̄ under position jitter, and a low-confidence flag.

**Distance bands and the placeholder Q.** Q = V̄ × w(band). The weights are placeholders, scaled from the error rates Mallo et al. reported ([via Vater et al. 2024](https://link.springer.com/article/10.1007/s12662-024-00947-5)) as (1 − error) / (1 − 0.07). Phase 1 fits them properly.

| Band | Reported error | Weight w |
| --- | --- | --- |
| Under 11 m | 11–12% | 0.95 |
| 11–15 m | 7% | 1.00 |
| 15–20 m | Not reported; interpolated at 14% | 0.92 |
| Over 20 m | 20–22% | 0.85 |

**Uncertainty.** Jitter every position with Gaussian noise (σ = 0.3 m, 64 draws) and report the p10–p90 range of V̄. Flag an incident low-confidence if the official, A or B is missing or interpolated in more than 20% of window frames, or if the p10–p90 range is wider than 0.3.

**Glossary.**

- **Official:** the referee or an assistant referee.
- **Duel:** two opposing players contesting the ball or making contact.
- **Incident:** a confirmed duel with a contact frame t0 and players A and B; or a handball, with player A and the ball in B's place.
- **Sighted / unsighted:** V̄ ≥ 0.5 or below; a placeholder threshold in config, revisited in Phase 1.

## Tech stack and repo layout

A Python core with a small web front end, all running locally on a laptop CPU. Each choice keeps the Phase 1 upgrade path open.

- **Python 3.12**, managed with uv; a Typer CLI named `sightline`.
- **NumPy plus Numba** for vectorised ray–cylinder tests. One incident is about 25 bodies × 25 rays × 50 frames, small enough for CPU even with 64 jitter draws.
- **Polars and PyArrow** for tracking tables, stored as Parquet, one file per match half.
- **ijson** to stream the large GSR annotation files.
- **SQLite** for incidents, labels and results. Postgres arrives in Phase 2.
- **FastAPI** backend for the tagger and viewer.
- **Vite, TypeScript and three.js** for the web app, with an orthographic top-down camera so Phase 1 can switch to a 3D eye-view camera without a rewrite.
- **pytest and Hypothesis** for tests, **ruff** for lint and format, **mypy** on the core package, **Matplotlib** for write-up figures.

```
sightline/
├── CLAUDE.md                 # working rules (copied from this doc)
├── README.md
├── ATTRIBUTION.md            # SoccerTrack v2 credit (CC BY 4.0)
├── Makefile                  # setup, check, download, ingest, candidates, score, serve, demo, figures
├── pyproject.toml
├── config/default.yaml       # every physical constant and threshold
├── docs/
│   ├── ROADMAP_PHASE0.md     # this doc
│   ├── DATA_NOTES.md         # what the real files contain (written in M1)
│   └── DECISIONS.md          # assumptions and deviations, one line each
├── src/sightline/
│   ├── config.py             # pydantic model for default.yaml
│   ├── cli.py
│   ├── data/                 # download, streaming ingest, track cleaning
│   ├── geometry/             # bodies and segment intersection
│   ├── visibility/           # contact zone, V(t), jitter
│   ├── scoring/              # distance bands, Q, flags
│   ├── incidents/            # candidate generation, SQLite store
│   ├── ghost/                # empty: the ghost referee moved to Phase 1
│   └── api/                  # FastAPI app
├── web/                      # viewer and tagger (Vite, TypeScript, three.js)
├── tests/
│   ├── geometry/
│   ├── visibility/
│   └── fixtures/             # synthetic scenes and a 30 s real clip
├── reports/                  # generated figures and tables
└── data/                     # gitignored: raw/, parquet/, sightline.db
```

## Data and interfaces

[SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/) gives 10 full university-level matches (about 900 minutes) at 25 fps. Each frame has every tracked person's pitch position in metres, with role, team and jersey. Ball events come in 12 classes, including Player Successful Tackle, Ball Player Block and Free Kick. Data is CC BY 4.0 and code is MIT, so commercial use is allowed with attribution.

The released files do not match the dataset's own spec. The maintainers documented the differences in the [GSR format notes](https://atomscott.github.io/SoccerTrack-v2/format-gsr.md), checked on 2026-08-11. Re-check each one in M1 against a real file.

| Quirk | What to do |
| --- | --- |
| GSR files are about 2.7 GB per half; `json.load` needs about 20 GB of RAM | Stream with ijson and write Parquet once |
| Files are SoccerNet-COCO objects (`info`, `images`, `annotations`, `categories`), not flat arrays | Read `annotations` where `supercategory == "object"`; skip `pitch` and `camera` records |
| `role`, `jersey`, `team` and `player_id` sit under `attributes`; `jersey` is a string | Flatten; cast jersey to int or null |
| Position is `bbox_pitch.x_bottom_middle` and `y_bottom_middle`; no top-level x, y | Use the middle point; the left and right copies are identical |
| `image_id` is a string: a sequence prefix plus a 1-indexed 6-digit frame | Frame = int(last 6 digits) − 1; assert frames are contiguous |
| BAS `position` (ms) counts from match start, not half start | Subtract the first half's length for half 2 |
| Track IDs are per half; left and right can flip at half-time | Key everything by (match, half); re-link players by `player_id` |
| Coordinates are centre-origin metres on a 105 × 68 m pitch; goal lines at x = ±52.5 | Never clip before computing; clip only for drawing |
| People appear only inside the released field of view | Interpolate gaps up to 5 frames; flag longer gaps |

Also check in M1 and record in `DATA_NOTES.md`: how many `referee`-role tracks appear per frame (are assistants tracked?), whether a ball track exists, gap statistics, and half lengths.

**Tracking table.** Parquet at `data/parquet/{match_id}_{half}.parquet`.

| Column | Type | Notes |
| --- | --- | --- |
| `match_id` | str |  |
| `half` | int8 | 1 or 2 |
| `frame` | int32 | 0-indexed, 25 fps |
| `track_id` | int32 | Per half |
| `player_id` | int64, nullable | Null for referees |
| `role` | category | player, goalkeeper, referee, other |
| `jersey` | int8, nullable |  |
| `team` | category, nullable | left, right |
| `x_m`, `y_m` | float32 | Centre origin |
| `interpolated` | bool | True for gap-filled rows |

**SQLite tables** in `data/sightline.db`.

| Table | Fields |
| --- | --- |
| `incidents` | incident\_id, match\_id, half, t0\_frame, player\_a, player\_b (null in a handball, with the ball's offset and height instead), source (dfl\_foul, dfl\_handball, dfl\_tackle, proximity; revised in M3), rank\_score, and the evidence for t0 (M3) |
| `labels` | incident\_id, is\_duel, t0\_frame, player\_a, player\_b (null when the ball stands in for B), person\_a, person\_b, outcome (foul\_given, play\_on, unclear), contact\_type, confidence (1–3), notes, seconds\_spent, tagged\_at (revised in M4) |
| `results` | incident\_id, official\_track\_id, official\_role, v\_series (JSON), v\_mean, v\_t0, v\_min, v\_p10, v\_p90, distance\_m, band, q, low\_confidence, engine\_version, config\_hash |

**Core interfaces.** Keep these signatures stable; Phase 1 adds a capsule body behind the same intersection call.

```python
# geometry/intersect.py
def segments_blocked(
    starts: np.ndarray,  # (R, 3) eye points, metres
    ends: np.ndarray,  # (R, 3) contact sample points
    centres: np.ndarray,  # (K, 2) cylinder centres
    radii: np.ndarray,  # (K,)
    heights: np.ndarray,  # (K,)
    exclude: np.ndarray,  # (R, K) bool: body k may not block ray r
) -> np.ndarray: ...  # (R,) bool, True if any body blocks


# visibility/contact.py
def contact_points(a_xy: np.ndarray, b_xy: np.ndarray, cfg: ContactCfg) -> np.ndarray: ...  # (N, 3)


# visibility/engine.py
def visibility_series(
    track: HalfTrack,
    incident: Incident,
    official_track_id: int,
    cfg: Config,
    rng: np.random.Generator | None = None,
) -> VisibilitySeries: ...


# scoring/quality.py
def score_incident(series: VisibilitySeries, cfg: Config) -> IncidentResult: ...
```

The intersection test: project the segment onto the pitch plane and solve the quadratic for the parameter interval \[s1, s2\] ⊂ \[0, 1\] where it lies within radius r of the centre. Eye height falls linearly along the segment, so the body blocks if the segment's height at either end of that interval is at most the body's height.

## Milestones

Nine milestones over 12 weeks; Claude Code builds one per session, and William's tagging runs alongside M5. The demo freezes on Feb 15 and the gate closes on Feb 22. M1b was added on 2026-12-06 and M7 left Phase 0 on 2026-12-23; the embedded schedule predates both.

&#91;embedded content: Phase 0 schedule · 9 milestones, 1 gate\]

Claude Code's milestones run back to back; William's three weeks of tagging overlap M5, which re-scores as labels land.

### M0 · Repo scaffold (Dec 1–7)

**Build:** the repo tree above; uv project; Makefile targets; pydantic config model that validates `default.yaml`; `make check` running ruff, mypy and pytest; `.gitignore` for `data/`; `ATTRIBUTION.md`; CLI subcommands as stubs.

**Done when:** `make setup && make check` passes on a clean clone, and `sightline --help` lists every subcommand.

### M1 · Data ingest (Dec 1–14)

**Build:**

- `sightline download` wrapping the upstream script: GSR and BAS for all matches, video only on request per match.
- `sightline ingest`: streaming GSR converter to Parquet, BAS loader with half-relative frame numbers.
- Track cleaning: sort, de-duplicate, interpolate gaps up to 5 frames, mark interpolated rows, velocity by centred difference over 5 frames.
- `reports/ingest_report.md`: frames per half, median people per role per frame, gap histogram, share of positions off the pitch, referee track counts.
- `docs/DATA_NOTES.md` with every finding, and a 30 s real-data fixture (750 frames) in `tests/fixtures/`.

**Done when:** all 20 halves ingest with peak memory under 4 GB; one half loads from Parquet in under 2 s; the report and notes exist.

### M1b · DFL ingest (Dec 6)

Added on 2026-12-06, after M1 found that SoccerTrack v2 tracks no officials (see `DECISIONS.md`). Officials are scored on the DFL open data (Bassek et al. 2025) instead.

**Build:**

- `sightline download dfl`: the DFL open data from figshare, pinned to one version, each file checked against figshare's MD5.
- `sightline ingest dfl`: positions into the shared tracking table per half, with the referee and assistant referees as their own roles; the ball per half; events per match on tracking-table frames.
- Per-dataset folders for raw data, Parquet, reports, code, tests and fixtures, and a dataset argument for `download` and `ingest`. SoccerTrack v2 moves into its own folders and is re-ingested into the shared schema.
- `reports/ingest_report_dfl.md`, DFL findings in `DATA_NOTES.md` with every note labelled by dataset, DFL credit in `ATTRIBUTION.md`, and a 30 s DFL fixture with officials.

**Done when:** all 7 DFL matches ingest with peak memory under 4 GB; one half loads from Parquet in under 2 s; the report shows the referee and both assistants in every frame of the matches that track them; SoccerTrack v2 still ingests into the same table; `make check` passes.

### M2 · Geometry and visibility engine (Dec 15–28)

**Build:** `segments_blocked` in plain NumPy first as the reference, then in Numba; `contact_points`; `visibility_series` over the window; jitter Monte Carlo; frames with a missing official, A or B recorded as missing, never scored as 0.

**Done when:** every synthetic scene and property in the Testing section passes; NumPy and Numba agree on 10,000 random scenes; one incident with 64 jitter draws scores in under 0.5 s on a laptop CPU.

### M3 · Incident candidates and store (Dec 29–Jan 4)

Revised on 2026-12-23 for DFL, where officials are scored (see `DECISIONS.md`). The roadmap first wrote M3 for SoccerTrack v2's BAS events; only the DFL halves that track the referee (J03WMX and J03WN1) give candidates, since nothing elsewhere can be scored.

**Build:**

- From DFL `TacklingGame` events: the winner is player A and the loser B. t0 is their closest approach from 6 s before the logged time to 2 s after, since DFL logs events after they happen.
- From DFL `Foul` events: the fouler is A and the fouled player B. t0 is their closest approach in the 6 s before the whistle (the ball going dead, from DFL's `BallStatus`). Each foul's "fouled" `TacklingGame` twin merges into it.
- From DFL handball fouls (added 2026-12-23): the fouler is A and the ball stands in for B. t0 is where the ball, in play and at least 0.5 m up, passes closest to A in the 6 s before the whistle, or up to the logged time if play went on.
- DFL `FreeKick` events merge into the foul or handball they restart play after, rather than being counted again.
- From proximity: opponents within 1.0 m and closing faster than 2 m/s, with the ball in play or dead (dead-ball contact added 2026-12-23).
- One candidate per incident: the same two players (or player and ball) within 3 s, keeping fouls over handballs over tackles over proximity.
- SQLite store, `sightline candidates`, and a ranking that mixes sources, matches and pitch zones in the tagging queue.

**Done when:** there are 300+ candidates from the DFL matches that track officials, each with match, half, t0, A and B. All thresholds are in config.

### M4 · Tagging tool (Jan 5–11)

Revised on 2026-12-23 for DFL (see `DECISIONS.md`): DFL's events say what the referee decided, and DFL has no video.

**Build:**

- FastAPI endpoints: next candidate, a candidate with tracking for its window, save label, progress.
- Web tagger: top-down replay from t0 − 4 s to t0 + 1 s with play and scrub; every player, the ball, the referee and both assistants; A and B highlighted; click to reassign A, Shift-click to reassign B or make the ball B; drag to move t0.
- Keyboard: space play, ← → step a frame, D duel, N not a duel, F foul given, P play on, U unclear, 1–3 confidence, S save and next.
- The referee's decision pre-filled from DFL, editable: "foul given" when a DFL `Foul` is among the candidate's events, "play on" otherwise.
- `sightline labels export` to CSV.

**Done when:** William can tag a candidate in under 60 s, and labels survive a restart.

**William (Jan 12–Feb 1):** tag 100+ confirmed duels from the candidates.

### M5 · Scoring and analysis (Jan 12–25)

**Build:**

- `sightline score`: run the engine on every confirmed incident (duels and handballs) for every tracked official, the referee and both assistants; store engine\_version and config\_hash with each result.
- `make figures`: V̄ histogram, V̄ against distance with bands shaded, V̄ by pitch zone, called and uncalled contacts compared (descriptive only), and a table of low-confidence incidents.
- Sensitivity table: re-score with radius 0.25 and 0.35 m and eye height 1.55 and 1.75 m; report how far V̄ moves.

**Done when:** 50+ confirmed incidents are scored and `make figures` rebuilds everything from Parquet and labels in one command. Re-run as more labels land.

### M6 · Demo viewer (Jan 26–Feb 8)

**Build:**

- Incident list sortable by V̄, Q and distance.
- Incident card: top-down replay of every body and the official's eye point, with rays to each contact point coloured clear or blocked per frame.
- A V(t) chart synced to playback, the card's numbers (V̄, V(t0), p10–p90, distance, band, Q, flag), the tagger's label, and the video beside it when available.
- `make demo-static`: bakes chosen incidents to JSON for an offline or hosted build, with an attribution footer.

**Done when:** `make demo` runs offline on a laptop; 10 curated incidents each load in under 1 s; a test confirms the V shown in the viewer equals the stored result.

### M7 · Moved to Phase 1: ghost referee

Removed from Phase 0 on 2026-12-23 (see `DECISIONS.md`). Suggesting where each official could have stood, and a better route there, is Phase 1 work (see Scope). The simple version planned here, kept for Phase 1 to start from: a reachable disc around the official's position at t0 − 2 s, radius = 2 s × their 99th-percentile speed that match, grid-searched at 0.5 m for the eye point with the best V(t0), excluding points within 2 m of any player. M8 keeps its number.

### M8 · Write-up assets and demo freeze (Feb 9–22)

**Build:** final figures and tables; 3–5 incident cards exported as PNG; a parameter table generated from config for the methods appendix; README quickstart; tag `v0.1.0`.

**Done when:** a fresh clone runs `make setup download ingest score figures demo` and reproduces everything. William writes the prose.

## Testing

The geometry is the product, so it gets the strictest tests: hand-built scenes with known answers, property tests, and a brute-force cross-check. Write them in M2 before the engine code.

**Synthetic scenes** (pitch coordinates in metres; A at (−0.4, 0), B at (0.4, 0) unless stated):

| Scene | Setup | Expected |
| --- | --- | --- |
| Clear side-on view | Referee at (0, −15), no other bodies | V = 1.0 |
| Wall | As above, plus 5 players at y = −5, x = −1.0, −0.5, 0, 0.5, 1.0 (footprints overlap) | V = 0.0 |
| Behind the play | Referee at (−12, 0), on the A–B line behind A | V ≤ 0.2 |
| Partial block | Clear view plus one blocker hiding only the left-hand points | 0 < V < 1, equal to brute force |
| Low blocker | Clear view plus a 1.0 m-tall body at (0, −5) | Lowest points blocked, highest clear; equal to brute force |
| Target inside a body | A and B 0.4 m apart, so footprints overlap the contact points | No error; A and B never block points inside their own footprint |
| Official inside a body | Clear view plus a player 0.15 m from the referee, towards the duel or away from it (added in M2) | Towards: V = 0; away: V = 1; equal to brute force |
| Missing official | Referee absent for 10 of 50 frames | Those frames reported missing, not scored |

**Properties** (Hypothesis, random scenes):

- 0 ≤ V ≤ 1 for every frame.
- Rotating or translating the whole scene leaves V unchanged.
- Adding a body never increases V; raising any body's height never increases V.
- With only the official, A and B present and the official side-on, V = 1.

**Cross-checks:**

- The analytic segment–cylinder test agrees with dense sampling along the segment (1 cm steps) on 10,000 random cases, except within 1 cm of tangency.
- NumPy and Numba implementations return identical results.
- Five real incidents from the fixture are snapshot-tested; any change to their V series needs a `DECISIONS.md` entry.

## Phase 0 exit gate

Phase 0 passes when visibility is scored for 50+ real incidents and the demo works end to end, the gate set in the plan. Demo freeze is Feb 15, 2027; the gate closes Feb 22, 2027. The write-up then doubles as the pitch to a Phase 1 research partner.

- [ ] All 10 matches ingested, with an ingest report and `DATA_NOTES.md`
- [ ] 100+ duels hand-tagged; 50+ confirmed incidents scored
- [ ] Geometry tests, properties and cross-checks pass in `make check`
- [ ] Demo runs offline: pick any incident and see the replay, sight lines, V(t) and card
- [ ] One command rebuilds every figure and table from raw data
- [ ] Short technical write-up drafted: method, dataset, results, limitations

The write-up must state four limits plainly: bodies are 2D cylinders, the matches are amateur, no call has an expert verdict so nothing here shows visibility predicts errors, and positions come from projected bounding boxes with real noise.

## Working rules for Claude Code

Copy this list into `CLAUDE.md` at the repo root.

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

## Open decisions for William

- [ ] Contact zone: keep the 25-point patch between the players, or sample both players' facing surfaces? Default: the patch. (Decided 2026-12-23 for handballs: the ball stands in for B.)
- [x] If assistants are tracked, score them in Phase 0 too? Yes (2026-12-23): every incident is scored for the referee and both assistants, with no offside metrics.
- [x] Keep the ghost-referee stretch for the Sloan demo, or cut it? Cut from Phase 0 (2026-12-23); the ghost referee and route suggestions are Phase 1.
- [ ] Demo: local only, or a hosted static build with attribution?
- [ ] Ask a second tagger, ideally a referee, to double-tag 20 incidents so agreement can be reported?
- [ ] Sanity-check body radius (0.30 m), height (1.80 m) and eye height (1.65 m) with a referee.

## Sources

- [Sightline plan](https://claude.ai/artifact/ALNRwv2DaY6oUw5WZkBcdD): Phase 0 scope, gate and stack.
- [SoccerTrack v2 project page](https://atomscott.github.io/SoccerTrack-v2/): contents, event classes, folder layout, licence.
- [SoccerTrack v2 GSR format notes](https://atomscott.github.io/SoccerTrack-v2/format-gsr.md): shipped file structure, coordinate system, 25 fps, half-2 event offset.
- [Vater, Schnyder & Müller 2024](https://link.springer.com/article/10.1007/s12662-024-00947-5): distance-band error rates (Mallo et al.).
