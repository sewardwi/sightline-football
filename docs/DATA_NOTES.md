# Data notes

What the real data files contain, recorded from inspecting them rather than from each dataset's own spec. Read this at the start of every session.

Sightline uses two datasets. **Every section names the dataset it describes in its heading.** The first section covers both; everything else is about one dataset only.

| Label used here | Dataset | Version checked | What Phase 0 uses it for |
| --- | --- | --- | --- |
| **SoccerTrack v2** | Scott et al. 2025, university matches, Hugging Face `atomscott/soccertrack-v2` | Release v1.2, revision `325bd4c57ee8e135ab652f3921d274526ada496b` | Player-only work; it tracks no officials |
| **DFL** | Bassek et al. 2025, German professional matches, figshare 10.6084/m9.figshare.28196177 | Version 1 | Scoring officials: two of its matches track the referee and both assistants |

Raw files live in `data/raw/<dataset>/`, Parquet in `data/parquet/<dataset>/`, and each dataset's ingest report is `reports/ingest_report_<dataset>.md`, where `<dataset>` is `soccertrack` or `dfl`.

## Both datasets: the shared tracking table

Both ingests write the same table (`sightline.data.tracks.TRACK_SCHEMA`), one Parquet file per match half, so later milestones don't need to know which dataset a half came from. How each dataset fills it:

| Column | SoccerTrack v2 | DFL |
| --- | --- | --- |
| `match_id` | Numeric string, e.g. `117093` | `MatchId`, e.g. `DFL-MAT-J03WMX` |
| `frame` | 0-based video frame of the half | 0-based from the first frame (`N`) of the half's position data |
| `track_id` | GSR `track_id` (per half) | Numbered from 1 per half, in the order people first appear in the file |
| `person_id` | GSR integer `player_id`, as a string | `PersonId`, e.g. `DFL-OBJ-0002DR` |
| `role` | GSR `role`: only `player` and `goalkeeper` occur | `goalkeeper` if the match information gives `PlayingPosition="TW"`, else `player`; `referee`; `assistant_referee` for the first and second assistants |
| `jersey` | GSR `jersey` (a digit string) | Match information `ShirtNumber`; null for officials |
| `team` | GSR `team` | From the half's kick-off event (`TeamLeft`, `TeamRight`); null for officials |
| `x_m`, `y_m` | GSR `bbox_pitch` bottom-middle point | `X`, `Y` as given |

- **Both:** 25 fps, centre-origin metres on a 105 × 68 m pitch, x along the pitch's length.
- **Both:** `team` is the side of the pitch the team defends that half: in every half of both datasets, the `left` team's goalkeepers have negative mean x. It therefore swaps at half-time, so a player is `left` in one half and `right` in the other. The DFL ingest checks this on every half and stops if the kick-off event and the goalkeepers disagree.

## SoccerTrack v2

Checked 2026-12-05 against release v1.2. Inspected in full: every record of `gsr/117093/117093_1st.json`, all ten `bas/` files, all twenty `ball/` files, all ten `raw/*/*_tracker_box_metadata.xml`, and match 117093's provider exports (`raw/117093/*_tracker_box_data.xml`, `*_player_nodes.csv`, `*_padding_info.csv`) and MOT file (`mot/117093.txt`). All 20 GSR halves were then ingested; `reports/ingest_report_soccertrack.md` has the per-half numbers, and they match the dataset changelog's counts exactly (30,737,270 object records, 21,428 events).

The dataset's own `README.md` and `CHANGES_v1_1.md` / `CHANGES_v1_2.md` (downloaded with the data) are more accurate than upstream's `docs/format-*.md`, which still describe v1.0.

### SoccerTrack v2: no officials are tracked

**There is no referee or assistant referee anywhere in the SoccerTrack v2 tracking data.** This is why Phase 0 scores officials on DFL instead (see `DECISIONS.md`).

- GSR: across all 20 halves, every object record has role `player` or `goalkeeper`; there are 0 `referee` and 0 `other` tracks. The median is 20 players and 2 goalkeepers per frame in every half. In 117093 1st, `info.num_tracklets` is 23: 22 starters plus one substitute.
- The dataset's changelog says the same for all 20 halves: "98.7% of labelled frames hold exactly 22 objects (players and goalkeepers; no ball, no referees)".
- The provider's raw tracking export (`raw/117093/117093_tracker_box_data.xml`) has 22 `<player>` elements and one `<ball>` per frame; no officials. The match metadata lists only the two teams' players.
- MOT (`mot/117093.txt`): 22 track ids over the 4-minute clip, all players, although upstream's `format-mot.md` mentions referees.

The only remaining source of the referee's position in SoccerTrack v2 is the panoramic video (`videos/`, 82.7 GB).

### SoccerTrack v2: positions are on a 1.05 m × 0.68 m grid

- Every GSR `x` is a multiple of 1.05 m and every `y` a multiple of 0.68 m: a 100 × 100 grid over the 105 × 68 m pitch. The provider exports positions as pitch fractions to two decimals (`loc="[0.28, 0.18]"`), and GSR is that × (105, 68). The ball track is on the same grid.
- Positions step rather than glide: in 87–93% of frame-to-frame steps a player's position doesn't change, then it jumps a whole cell.
- Quantisation error is uniform within a cell: standard deviation about 0.30 m in x and 0.20 m in y.
- Opposing players share a grid cell (0 m apart) in about 5% of frames sampled every second; the closest opposing pair is within 1.0 m in about 14%.
- Positions are the provider's tracking, not projections of image bounding boxes: `bbox_pitch` and `bbox_pitch_raw` are identical, and left, middle and right copies are identical.
- 0.2–2.2% of positions per half lie off the 105 × 68 m pitch (x from −57.75 to 60.90 m, y from −39.44 to 38.76 m in 117093 1st). The exceptions are 132831 and 132877, whose positions are clamped exactly to the pitch rectangle (x within ±52.5 m, y within ±34 m), as the README says of their ball track.

### SoccerTrack v2: game state (GSR) files

The roadmap's quirks table, checked against v1.2:

| Roadmap quirk | As found |
| --- | --- |
| ~2.7 GB per half; don't `json.load` | Confirmed: 2.71 GB. Streaming with ijson (yajl2_c backend) reads 117093 1st in 18 s at 0.11 GB peak memory. Top-level keys are in the order `info`, `images`, `annotations`, `categories`; annotations start about 25 MB in. |
| SoccerNet-COCO object; read `supercategory == "object"` | Confirmed. Each frame also has one `pitch` record (normalised pitch lines). No `camera` records in this half. |
| `role`, `jersey`, `team`, `player_id` under `attributes`; `jersey` a string | Confirmed. `jersey` is always a digit string; `player_id` is an int, never null, and constant per track. |
| Position is `bbox_pitch.x_bottom_middle` / `y_bottom_middle` | Confirmed; left and right copies are identical. |
| `image_id` string: prefix + 1-indexed 6-digit frame | Confirmed, with v1.2's format: `"3"` + `info.id` (901–920, unique per half) + 6-digit 1-based video frame, e.g. `"3903000001"`. Frame = int(last 6 digits) − 1. Frames are contiguous from 0 to `info.seq_length` − 1. |
| BAS `position` counts from match start | **Outdated** (v1.0). In v1.1+ it is ms from the first frame of the half's video, and each event carries its frame. No subtraction is needed. |
| Track ids per half; sides may flip at half-time | Track ids are per half. `team` follows the side, so it flips at half-time (see the shared-table section above). `player_id` is **not** a reliable key across halves: in 5 matches checked, only 9 to 21 of each first half's 22 or 23 ids reappear in the second half, which has 23 to 35 ids. |
| Centre-origin metres on 105 × 68 m | Confirmed (also the provider metadata's `<pitch width="105" height="68"/>`). Dataset README: x grows towards the right half as seen from the main camera, y towards the touchline nearer the camera. |
| People appear only inside the released field of view | Not seen. Across all 20 halves no track has a gap of 1 to 250 frames, so nothing needed interpolating. Tracks start and end at substitutions, and three tracks leave for 5–15 minutes and come back (117092 1st: tracks 18 and 22; 118575 2nd: track 10). Those gaps are left unfilled. |

- Frame rate: 25 fps (`info.frame_rate`, and the BAS `fps` field).
- Image size is 4096 × 1080 for 117093 (v1.1 corrected the old 3840 × 1504 claim).
- One `track_id` maps to one `player_id` within a half. Team is `left` or `right` for every object, goalkeepers included.

### SoccerTrack v2: half lengths (frames, from `CHANGES_v1_2.md`)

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

### SoccerTrack v2: ball action (BAS) files

- Top-level keys: `match_id`, `fps` (25.0), `clock` (`"ms from the first frame of the half's released video"`), `actions`. Not `annotations`.
- Event keys: `gameTime` (`"1 - 0:00"`), `label`, `position` (string, ms in half), `frame` (int, 1-based video frame; use it rather than recomputing), `team` (`left` / `right`), `player_id` (string of the same ids as GSR's int `player_id`; the events table stores it as `person_id`). No `visibility` field.
- Labels are upper case: `PASS`, `DRIVE`, `HIGH PASS`, `OUT`, `CROSS`, `THROW IN`, `BALL PLAYER BLOCK`, `SHOT`, `PLAYER SUCCESSFUL TACKLE`, `FREE KICK`, `GOAL`, `HEADER`.
- 117093: 2,252 events (1,138 in half 1, 1,114 in half 2), including 20 tackles, 30 blocks and 17 free kicks. All matches: 21,428 events.
- Known issue (from the changelog): exact duplicate events, 1 in 128057, 3 in 132831, 1 in 132877.

### SoccerTrack v2: ball track (`ball/<match>_<half>_ball.npz`)

- Arrays `frame` (1..N, one row per GSR frame), `x`, `y` (float32, metres), `status` (int8: 0–3 seen; meaning not documented), and a scalar `y_flipped` (False in 117093 1st).
- **Not a measurement**: the ball is anchored at annotated events and moves in straight constant-speed lines between them, so it carries event timing. Don't use it as independent evidence of when contact happened. Missing rows are NaN with `status = -1`. Not ingested.

### SoccerTrack v2: provider exports in `raw/`

- `*_tracker_box_metadata.xml`: per-period `frameStart` / `frameEnd` in the provider's frame numbering, match datetime, team names, and players with shirt number, position code and team. Personal names are blank.
- `*_tracker_box_data.xml` (216 MB for 117093): per frame, `matchTime`, `frameNumber`, `eventPeriod`, `ballStatus`, then `<player playerId loc speed>` for 22 players and a `<ball>`.
- `*_player_nodes.csv`: the provider's event log (pass, throw-in and so on), with positions as pitch fractions.

## DFL open data (Bassek et al. 2025)

Checked 2026-12-06 against figshare version 1 (CC BY 4.0, open download, 21 files, 2.6 GB). Every file was downloaded by `sightline download dfl` and matched figshare's MD5. Inspected in full: all seven matches' match information, event and position files; all seven were then ingested, and `reports/ingest_report_dfl.md` has the per-half numbers. Personal names in the match information file are never read; this doc names officials by role only.

### DFL: matches

| Match | Competition | Matchday (2022/23) | Fixture | Officials tracked | Frames, 1st / 2nd half |
| --- | --- | ---: | --- | --- | --- |
| DFL-MAT-J03WMX | Bundesliga | 34 | 1. FC Köln v FC Bayern München | **Referee and both assistants** | 70,708 / 75,259 |
| DFL-MAT-J03WN1 | Bundesliga | 34 | VfL Bochum 1848 v Bayer 04 Leverkusen | **Referee and both assistants** | 69,288 / 72,273 |
| DFL-MAT-J03WOH | 2. Bundesliga | 6 | Fortuna Düsseldorf v SSV Jahn Regensburg | None | 69,424 / 67,790 |
| DFL-MAT-J03WOY | 2. Bundesliga | 8 | Fortuna Düsseldorf v F.C. Hansa Rostock | None | 69,111 / 73,425 |
| DFL-MAT-J03WPY | 2. Bundesliga | 12 | Fortuna Düsseldorf v 1. FC Nürnberg | None | 69,131 / 77,080 |
| DFL-MAT-J03WQQ | 2. Bundesliga | 15 | Fortuna Düsseldorf v FC St. Pauli | None | 69,204 / 73,141 |
| DFL-MAT-J03WR9 | 2. Bundesliga | 17 | Fortuna Düsseldorf v 1. FC Kaiserslautern | None | 68,354 / 78,456 |

- **Only the two Bundesliga matches track officials**, confirmed on the real files: the five 2. Bundesliga position files have no `TeamId="referee"` FrameSets, though their match information files list a referee and both assistants. In J03WMX and J03WN1 the referee and both assistants are present in every frame of both halves.
- Every match ingests with no gaps in any track, no duplicate frames, and no frames without the ball.

### DFL: match information files (`DFL_02_01_matchinformation_*.xml`, about 12 KB)

- `<General>`: `MatchId`, `CompetitionId` (`DFL-COM-000001` Bundesliga, `DFL-COM-000002` 2. Bundesliga), `HomeTeamId`, `GuestTeamId`, kick-off time, result. `<Environment>`: `PitchX="105.00"`, `PitchY="68.00"` in every match.
- `<Teams>`: one `<Team TeamId Role="home|guest">` each, with `<Player PersonId ShirtNumber Starting PlayingPosition ...>`. `PlayingPosition` is a German position code; `TW` (Torwart) is a goalkeeper. In every match each team has exactly one `TW`, its starting goalkeeper; unused substitutes, the reserve goalkeeper included, have no `PlayingPosition`.
- `<Referees>`: five `<Referee PersonId Role>` with roles `referee`, `firstAssistant`, `secondAssistant`, `videoReferee` and `fourthOfficial`. The video referee and fourth official are never tracked.
- `<OtherGameInformation>`: `TotalTimeFirstHalf` / `SecondHalf` and `PlayingTimeFirstHalf` / `SecondHalf` in ms. Playing time ÷ total time equals the share of frames with `BallStatus="1"` to four decimals in all 14 halves.

### DFL: position files (`DFL_04_03_positions_raw_observed_*.xml`, 350–420 MB)

- One `<FrameSet GameSection MatchId TeamId PersonId>` per person per half, then the ball's. `GameSection` is `firstHalf` or `secondHalf`; there is no extra time. `TeamId` is a club id, `referee` for all three officials, or `BALL`. Substitutes get their own FrameSet from the frame they come on.
- Each FrameSet holds one `<Frame N T X Y D S A M/>` per line. Ball frames add `Z`, `BallPossession` and `BallStatus`.
- `N` is a frame number: it starts at 10,000 in the first half and 100,000 in the second, and steps by exactly 1 within every FrameSet (no gaps in any of the 7 matches). `T` is a UTC timestamp to the millisecond, exactly 40 ms apart, and every FrameSet agrees on the time of each `N`.
- `X`, `Y` are centre-origin metres to two decimals, with `<PitchSize X="105.00" Y="68.00">` in `<MetaData>`. Positions are continuous, not gridded. The coordinates are fixed to the stadium: teams swap ends at half-time, the officials don't. 8.3–9.2% of positions per half lie off the pitch in the two matches with officials, mostly the assistants running along the touchlines (y ≈ ±34.4 m); 0.5–1.4% in the other five.
- `D`, `S`, `A` and `M` aren't documented in the files. `M` looks like the match minute (1 at kick-off, 46 at the start of the second half); `D` and `S` don't behave like distance and speed for the ball. None are ingested; velocity is computed from positions as for SoccerTrack v2.
- Parsing a whole match with `xml.etree.ElementTree.iterparse` takes about 9 s; ingesting all 7 matches takes 52 s at 1.18 GB peak memory.

### DFL: ball

- Ingested to `{match_id}_{half}_ball.parquet`: `x_m`, `y_m`, `z_m`, `alive`, `possession`. Unlike SoccerTrack v2's, it is a measurement.
- `BallStatus` is `1` (in play) or `0` (dead): confirmed by the match information's playing time, above. In play is 41–68% of frames per half.
- `BallPossession` is `1` (home) or `2` (guest). Inferred, not documented: the possessing side agrees with the passer's side for 4,857 of 5,380 passes (90%; the rest are explained by event-time offsets), and with the kicking-off team at 13 of 14 kick-offs. Stored as the side (`left` / `right`) of the team in possession that half.

### DFL: event files (`DFL_03_02_events_raw_*.xml`, about 0.7 MB)

- One `<Event MatchId EventId EventTime X-Position Y-Position ...>` per event, holding exactly one element that names it (`Play`, `TacklingGame`, `Foul`, `FreeKick`, `Caution`, `ShotAtGoal`, ... 31 kinds across the 7 matches, besides `Delete`), sometimes with nested detail (`Play/Pass`, `ShotAtGoal/ShotWide`, `FreeKick/Play/Cross`). No element name repeats within an event.
- `Delete` events (52–108 per match) are empty placeholders where an event was deleted; the ingest drops them.
- Event positions (`X-Position`, `Y-Position`) are metres from a pitch corner, 0–105 by 0–68, in the same stadium-fixed orientation as the tracking: x − 52.5 and y − 34 match the tracked ball to within about 1 m. `Foul` events never have a position (0 of 160); `TacklingGame` events always do (1,412 of 1,412).
- Participants are attributes, as `PersonId`s: `Foul` has `Fouler`, `Fouled` (missing for some handballs), `TeamFouler`, `TeamFouled`, `FoulType`; `TacklingGame` has `Winner`, `Loser`, `WinnerTeam`, `LoserTeam`, `WinnerRole`, `Type` (`ground`, `air`) and more; `FreeKick` has `Team`, `DecisionTimestamp`, `ExecutionMode`; `Caution` has `Player`, `CardColor`, `Reason`; `Play` has `Player`, `Recipient`, `Team`.
- Each half's first `KickOff` has `GameSection`, `TeamLeft` and `TeamRight`: the source of each half's sides.
- Red cards are `Caution` events with `CardColor="red"`; there are no `SendingOff` events. J03WN1 has one in the first half (from frame 10,616 on, 21 players are tracked) and J03WQQ one in the second.
- Events: 18–31 `Foul`, 173–229 `TacklingGame`, 20–32 `FreeKick` and 2–11 `Caution` per match. Across all 7: 160 fouls, 1,412 tackling games, 172 free kicks, 37 cautions. The two matches with officials have 43 fouls, 422 tackling games and 47 free kicks.

### DFL: event timing

- **`EventTime` is when the event was logged, not when it happened.** It carries a `+02:00` offset (the positions use UTC), and events aren't in time order in the file.
- 180 events (mostly shots) also carry DFL's synchronised `CalculatedFrame` and `CalculatedTimestamp`. Against those, `EventTime` is a median 0.7 s late, from 1.5 s early to 5.5 s late (10th to 90th percentile), and up to 22 s late.
- Some set pieces carry `StartFrame` and `EndFrame`, the dead-ball span before the restart.
- A `Foul`'s `EventTime` is a median 0.2 s before the nearest moment the ball goes dead, and within 2 s of one for 64% of fouls. The contact itself comes before the whistle, by an amount the data doesn't give.
- The events table keeps `frame` (nearest to `EventTime`) and `synced_frame` (from `CalculatedFrame`) side by side. 15 events, mostly kick-offs, are logged just outside the tracked halves; their `frame` is null.

### DFL: how close officials and players get

Checked 2026-12-09 on the four halves that track officials (J03WMX and J03WN1), for M2's edge cases:

- **No two opposing players ever share an exact position** (0 frames in all four halves), so the contact zone's A→B direction is always defined. Unlike SoccerTrack v2's grid, where opponents share a cell 5% of the time.
- **An official is sometimes within 0.30 m (one body radius) of a player**, and the other person is always a player. In those frames the official's eye lies inside that player's cylinder.

| Half | Frames | Referee frames within 0.30 m | Assistant frames within 0.30 m | Referee share |
| --- | ---: | ---: | ---: | ---: |
| J03WMX 1st | 70,708 | 106 | 0 | 0.15% |
| J03WMX 2nd | 75,259 | 59 | 0 | 0.08% |
| J03WN1 1st | 69,288 | 208 | 28 | 0.30% |
| J03WN1 2nd | 72,273 | 466 | 176 | 0.64% |

The closest is 0.00 m (J03WN1 2nd). Two real bodies can't be this close together, so these frames show tracking error.

### DFL: when duels happen

Checked 2026-12-23 on the four halves that track officials (J03WMX and J03WN1), for M3's contact frames. They hold 422 `TacklingGame`, 43 `Foul` and 47 `FreeKick` events.

- **Every foul with a fouled player is logged twice.** 38 of the 43 fouls also appear as a `TacklingGame` with `WinnerResult="fouled"`, whose `Winner` is the fouled player and `Loser` the fouler, logged 0.16 to 6.1 s (median 0.24 s) before the `Foul`. All 38 "fouled" tackling games pair with a foul this way. The other 5 fouls are 3 handballs, which name no fouled player, and 2 with no twin.
- **A `TacklingGame` is logged about 1 s after the duel.** In the 10 s before and 3 s after its logged time, its winner and loser are closest a median 1.2 s before it (10th to 90th percentile: 3.4 s before to 1.0 s after), and a median 0.59 m apart there (90% within 1.1 m). At the logged frame itself they are a median 2.9 m apart. The ball passes closest to the event's position a median 1.1 s before the logged time too, so position and tracking agree on when.
- **Fouls are logged around the whistle.** In these four halves 25 of the 43 fouls are logged with the ball already dead, and the ball goes dead a median 0.3 s before the logged time (10th to 90th percentile: 2.9 s before to 1.1 s after; within 2 s for 79%). Across all 7 matches it goes dead a median 0.2 s after (see "event timing" above). Fouler and fouled are closest a median 1.8 s before the ball goes dead (10th to 90th percentile: 4.3 to 0.8 s before).
- **`BallStatus` marks the whistle cleanly.** The four halves have 209 spells in play and 210 dead; only 2 of each last 5 frames or fewer. It misses one stoppage: in J03WMX's second half, a foul logged at frame 59,837 is followed by a free kick decided and taken with `BallStatus` still 1, a quick free kick. The ball next goes dead 12 s later.
- **A `FreeKick`'s `DecisionTimestamp` comes after the whistle**, a median 3.7 s after the ball goes dead (10th to 90th percentile 1.9 to 11.2 s) and once 141 s after (a goal disallowed for handball after a video review). Of the 47 free kicks, 42 follow a foul logged during their stoppage or up to 10 s before it began (2 of those fouls are handballs), and 5 follow an `Offside`. None is left unexplained.
- **Proximity:** opponents within 1.0 m and closing faster than 2 m/s meet 619 times in the four halves, 513 of them with the ball in play.
- **Handballs name no fouled player.** Across all 7 matches, 7 of the 160 fouls name no `Fouled`: 5 have `FoulType="handBall"` and 2 `"other"`. Every other foul is `"foul"` and names both players. In these four halves all 3 are handballs, and in each the ball, in play, passes the fouler 0.17 to 0.33 m from their tracked position and 1.17 to 1.39 m up. Two are whistled, and the touch comes 1.7 s and 2.0 s before the ball goes dead. The third (J03WMX 1st half, logged at frame 66,068) isn't: play goes on, a goal follows, and a video review disallows it (`GoalDisallowed`, `VideoAssistantAction`). Its touch is at frame 66,046, 0.9 s before the log, where DFL also logs an `OtherBallAction` by the fouler. Then the ball stays at the fouler's feet and knees, and 1.0 s after the log passes even closer (0.21 m, 1.1 m up).
- **The ball is low at a foot pass.** At the 1,225 passes (`Play`) where the ball comes within 1 m of the passer, it is a median 0.08 m up at its closest (90th percentile 0.64 m; 11% at 0.5 m or more, mostly headers and chest passes).
- **Checking t0 against the event position:** with t0 found as M3 does (`DECISIONS.md`, 2026-12-23), a `TacklingGame`'s position lies a median 1.5 m from its players' midpoint at t0, against 2.8 m at its logged frame. For fouls, using their twin's position, it's 1.6 m against 3.0 m.

## Implications for later milestones

- **[SoccerTrack v2] Officials:** it can't be used to score them. M5 scores the two DFL Bundesliga matches instead.
- **[SoccerTrack v2] M2 / M3:** with opponents in the same cell 5% of the time, the A→B direction (and so the contact zone's orientation) is undefined for some duels; the M2 engine leaves such frames unscored and reports them missing. The 1.0 m proximity threshold is finer than the 1.05 m x grid.
- **[SoccerTrack v2] M1 / M3:** a 5-frame centred-difference velocity on stepped positions alternates between 0 and about 6.5 m/s (one 1.05 m cell in 0.16 s). Speeds need smoothing over a longer window before the closing-speed and stoppage thresholds mean anything.
- **[SoccerTrack v2] Identity:** re-link players across halves by more than `player_id` (it changes for many players at half-time).
- **[SoccerTrack v2] Uncertainty:** the 0.3 m position jitter in the config matches the grid's quantisation error in x, and overstates it in y.
- **[DFL] M3 (done):** fouls name both players (`Fouler`, `Fouled`) but no position and only a logged time; a foul's contact frame has to be found from the tracking before the whistle (the ball going dead). `TacklingGame` gives winner, loser and position. Event times need a search window of several seconds. M3 searches 6 s back from a foul's whistle, and from 6 s before to 2 s after a tackle's logged time.
- **[DFL] M3 (done):** `BallStatus` gives dead-ball moments directly, so the roadmap's "mean player speed under 1.5 m/s for 2 s" stoppage rule isn't needed for DFL.
- **[DFL] M3 (done):** a foul's "fouled" `TacklingGame` twin is the same duel, so the two give one candidate. Any count of "tackling games and fouls" otherwise holds 38 duels twice.
- **[DFL] M3 (done):** a handball names one player, so it is player A against the ball: t0 is where the ball, in play and at least 0.5 m up, passes closest to A before the whistle (or up to the log, if play went on). The store's `player_b` is null for it.
- **[DFL] M4 (done):** a DFL foul is a foul the referee gave, so "foul given" is known for every `dfl_foul` and `dfl_handball` candidate; the store links each candidate to its DFL events (`incident_events`). The tagger pre-fills the decision from them. A handball has no player B: the tagger shows the ball instead.
- **[DFL] M5 / Phase 1:** in a handball the contact zone lies mostly inside A's cylinder (15 of 25 points at the three real touches), so A's own body hides little of it: V(t0) is 0.8 from most viewpoints with nobody else near. Handball V says whether other players were in the way, not whether the official could see the side of A the ball hit.
- **[DFL] M5:** score duels at the store's t0, not at an event's logged frame: the logged frame is a median 1.1 s after the contact, and at it the two players are a median 2.9 m apart.
- **[DFL] M4 (done):** there is no video, so the tagger has no video panel.
- **[DFL] Uncertainty:** positions are continuous at 1 cm resolution; the 0.3 m jitter is a statement about tracking error, not quantisation.
- **[DFL] M2 / M5:** in the 0.1–0.6% of frames where the referee is within 0.30 m of a player, the eye is inside that player's cylinder. The engine's half-plane rule (`DECISIONS.md`, 2026-12-20) lets that player block only the sight lines heading to its side. Few of these frames fall in incident windows: one run of 1,386 (462 tackles and fouls × 3 officials) has any.
