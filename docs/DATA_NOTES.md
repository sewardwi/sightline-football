# Data notes

What the real SoccerTrack v2 files contain, recorded from inspecting them rather than from the dataset's spec. Read this at the start of every session.

Checked 2026-12-05 against dataset release **v1.2**, Hugging Face revision `325bd4c57ee8e135ab652f3921d274526ada496b`. Inspected in full: every record of `gsr/117093/117093_1st.json`, all ten `bas/` files, all twenty `ball/` files, all ten `raw/*/*_tracker_box_metadata.xml`, and match 117093's provider exports (`raw/117093/*_tracker_box_data.xml`, `*_player_nodes.csv`, `*_padding_info.csv`) and MOT file (`mot/117093.txt`). All 20 GSR halves were then ingested; `reports/ingest_report.md` has the per-half numbers, and they match the dataset changelog's counts exactly (30,737,270 object records, 21,428 events).

The dataset's own `README.md` and `CHANGES_v1_1.md` / `CHANGES_v1_2.md` (downloaded with the data) are more accurate than upstream's `docs/format-*.md`, which still describe v1.0.

## Blocking: no officials are tracked

**There is no referee or assistant referee anywhere in the tracking data.**

- GSR: across all 20 halves, every object record has role `player` or `goalkeeper`; there are 0 `referee` and 0 `other` tracks. The median is 20 players and 2 goalkeepers per frame in every half. In 117093 1st, `info.num_tracklets` is 23: 22 starters plus one substitute.
- The dataset's changelog says the same for all 20 halves: "98.7% of labelled frames hold exactly 22 objects (players and goalkeepers; no ball, no referees)".
- The provider's raw tracking export (`raw/117093/117093_tracker_box_data.xml`) has 22 `<player>` elements and one `<ball>` per frame; no officials. The match metadata lists only the two teams' players.
- MOT (`mot/117093.txt`): 22 track ids over the 4-minute clip, all players, although upstream's `format-mot.md` mentions referees.

The only remaining source of the referee's position in this dataset is the panoramic video (`videos/`, 82.7 GB).

## Positions are on a 1.05 m × 0.68 m grid

- Every GSR `x` is a multiple of 1.05 m and every `y` a multiple of 0.68 m: a 100 × 100 grid over the 105 × 68 m pitch. The provider exports positions as pitch fractions to two decimals (`loc="[0.28, 0.18]"`), and GSR is that × (105, 68). The ball track is on the same grid.
- Positions step rather than glide: in 87–93% of frame-to-frame steps a player's position doesn't change, then it jumps a whole cell.
- Quantisation error is uniform within a cell: standard deviation about 0.30 m in x and 0.20 m in y.
- Opposing players share a grid cell (0 m apart) in about 5% of frames sampled every second; the closest opposing pair is within 1.0 m in about 14%.
- Positions are the provider's tracking, not projections of image bounding boxes: `bbox_pitch` and `bbox_pitch_raw` are identical, and left, middle and right copies are identical.
- 0.2–2.2% of positions per half lie off the 105 × 68 m pitch (x from −57.75 to 60.90 m, y from −39.44 to 38.76 m in 117093 1st). The exceptions are 132831 and 132877, whose positions are clamped exactly to the pitch rectangle (x within ±52.5 m, y within ±34 m), as the README says of their ball track.

## Game state (GSR) files

The roadmap's quirks table, checked against v1.2:

| Roadmap quirk | As found |
| --- | --- |
| ~2.7 GB per half; don't `json.load` | Confirmed: 2.71 GB. Streaming with ijson (yajl2_c backend) reads 117093 1st in 18 s at 0.11 GB peak memory. Top-level keys are in the order `info`, `images`, `annotations`, `categories`; annotations start about 25 MB in. |
| SoccerNet-COCO object; read `supercategory == "object"` | Confirmed. Each frame also has one `pitch` record (normalised pitch lines). No `camera` records in this half. |
| `role`, `jersey`, `team`, `player_id` under `attributes`; `jersey` a string | Confirmed. `jersey` is always a digit string; `player_id` is an int, never null, and constant per track. |
| Position is `bbox_pitch.x_bottom_middle` / `y_bottom_middle` | Confirmed; left and right copies are identical. |
| `image_id` string: prefix + 1-indexed 6-digit frame | Confirmed, with v1.2's format: `"3"` + `info.id` (901–920, unique per half) + 6-digit 1-based video frame, e.g. `"3903000001"`. Frame = int(last 6 digits) − 1. Frames are contiguous from 0 to `info.seq_length` − 1. |
| BAS `position` counts from match start | **Outdated** (v1.0). In v1.1+ it is ms from the first frame of the half's video, and each event carries its frame. No subtraction is needed. |
| Track ids per half; sides may flip at half-time | Track ids are per half. Re-link players across halves by `player_id`. Side flip still to check on the second half. |
| Centre-origin metres on 105 × 68 m | Confirmed (also the provider metadata's `<pitch width="105" height="68"/>`). Dataset README: x grows towards the right half as seen from the main camera, y towards the touchline nearer the camera. |
| People appear only inside the released field of view | Not seen. Across all 20 halves no track has a gap of 1 to 250 frames, so nothing needed interpolating. Tracks start and end at substitutions, and three tracks leave for 5–15 minutes and come back (117092 1st: tracks 18 and 22; 118575 2nd: track 10). Those gaps are left unfilled. |

- Frame rate: 25 fps (`info.frame_rate`, and the BAS `fps` field).
- Image size is 4096 × 1080 for 117093 (v1.1 corrected the old 3840 × 1504 claim).
- One `track_id` maps to one `player_id` within a half. Team is `left` or `right` for every object, goalkeepers included.

## Half lengths (frames, from `CHANGES_v1_2.md`)

| Match | 1st | 2nd |
| --- | ---: | ---: |
| 117092 | 67,375 | 67,549 |
| 117093 | 67,625 | 70,475 |
| 118575 | 71,850 | 73,425 |
| 118576 | 72,825 | 72,775 |
| 118577 | 72,425 | 72,475 |
| 118578 | 70,350 | 70,975 |
| 128057 | 67,625 | 70,350 |
| 128058 | 68,975 | 67,750 |
| 132831 | 67,775 | 68,375 |
| 132877 | 67,700 | 69,350 |

117093 1st verified at 67,625. In 132877's first half, video frames 1–10 have no annotations.

## Ball action (BAS) files

- Top-level keys: `match_id`, `fps` (25.0), `clock` (`"ms from the first frame of the half's released video"`), `actions`. Not `annotations`.
- Event keys: `gameTime` (`"1 - 0:00"`), `label`, `position` (string, ms in half), `frame` (int, 1-based video frame; use it rather than recomputing), `team` (`left` / `right`), `player_id` (string of the same ids as GSR's int `player_id`). No `visibility` field.
- Labels are upper case: `PASS`, `DRIVE`, `HIGH PASS`, `OUT`, `CROSS`, `THROW IN`, `BALL PLAYER BLOCK`, `SHOT`, `PLAYER SUCCESSFUL TACKLE`, `FREE KICK`, `GOAL`, `HEADER`.
- 117093: 2,252 events (1,138 in half 1, 1,114 in half 2), including 20 tackles, 30 blocks and 17 free kicks. All matches: 21,428 events.
- Known issue (from the changelog): exact duplicate events, 1 in 128057, 3 in 132831, 1 in 132877.

## Ball track (`ball/<match>_<half>_ball.npz`)

- Arrays `frame` (1..N, one row per GSR frame), `x`, `y` (float32, metres), `status` (int8: 0–3 seen; meaning not documented), and a scalar `y_flipped` (False in 117093 1st).
- **Not a measurement**: the ball is anchored at annotated events and moves in straight constant-speed lines between them, so it carries event timing. Don't use it as independent evidence of when contact happened. Missing rows are NaN with `status = -1`.

## Provider exports in `raw/`

- `*_tracker_box_metadata.xml`: per-period `frameStart` / `frameEnd` in the provider's frame numbering, match datetime, team names, and players with shirt number, position code and team. Personal names are blank.
- `*_tracker_box_data.xml` (216 MB for 117093): per frame, `matchTime`, `frameNumber`, `eventPeriod`, `ballStatus`, then `<player playerId loc speed>` for 22 players and a `<ball>`.
- `*_player_nodes.csv`: the provider's event log (pass, throw-in and so on), with positions as pitch fractions.

## DFL open dataset (Bassek et al. 2025): where the officials are

Phase 0 takes its officials from this dataset instead (see `DECISIONS.md`). It's on figshare at 10.6084/m9.figshare.28196177 (version 1, CC BY 4.0, open download). For each of 7 matches it has a match information XML, a raw event XML and a raw observed position XML. M1 fetched the files for matches J03WMX and J03WN1 by hand into `data/raw/dfl/`, checked against figshare's MD5s. The DFL ingest milestone will automate this.

Checked on the real files of both matches (figures for J03WMX unless stated):

- Position XML: `<FrameSet GameSection TeamId PersonId>` blocks of `<Frame N T X Y D S A M>`, with X and Y in metres to 2 decimals, centre-origin, and `<PitchSize X="105.00" Y="68.00">`.
- **Officials are tracked:** three `TeamId="referee"` FrameSets per half, whose PersonIds match the match information file's `Role="referee"`, `firstAssistant` and `secondAssistant`. (The video referee and fourth official aren't tracked.) Each has exactly as many frames as the ball: 70,708 in the first half and 75,259 in the second. Positions are continuous, not gridded; the referee covers the pitch, at speeds up to about 6 m/s in a 10-frame sample.
- Player FrameSets: 22 in the first half and 32 in the second (substitutes get their own).
- Events: 19 `Foul`, 229 `TacklingGame`, 20 `FreeKick` and 3 `Caution`, plus passes (`Play`) and other ball actions.
- J03WN1 is the same: three officials in every frame (69,288 frames in the first half, 72,273 in the second, equal to the ball's), and their PersonIds match the match information file's `referee`, `firstAssistant` and `secondAssistant`. It has 22 player FrameSets in the first half and 28 in the second. Events: 24 `Foul`, 193 `TacklingGame`, 27 `FreeKick`, 11 `Caution`.
- Across both matches: 43 fouls, 422 tackle duels and 47 free kicks.

The research agent also reported that the five 2. Bundesliga matches track no officials. That's unverified here, because their files weren't downloaded.

## Implications for later milestones

- **Officials:** SoccerTrack v2 can't be used to score them. M5 scores the DFL matches instead; see the section above and `DECISIONS.md`.
- **M2 / M3:** with opponents in the same cell 5% of the time, the A→B direction (and so the contact zone's orientation) is undefined for some duels. The 1.0 m proximity threshold is finer than the 1.05 m x grid.
- **M1 / M3:** a 5-frame centred-difference velocity on stepped positions alternates between 0 and about 6.5 m/s (one 1.05 m cell in 0.16 s). Speeds need smoothing over a longer window before the closing-speed and stoppage thresholds mean anything.
- **Uncertainty:** the 0.3 m position jitter in the config matches the grid's quantisation error in x, and overstates it in y.
