# web

The tagger's front end (M4), and later the demo viewer's (M6): Vite, TypeScript and three.js, with an orthographic top-down camera so Phase 1 can switch to a 3D eye-view camera without a rewrite. It needs Node 22 or later.

From the repo root, `make setup` installs the packages, `make check` type-checks and tests them, and `make serve` builds the tagger into `web/dist/` and serves it with its API at <http://127.0.0.1:8000/>. For hot reload while you work on it, run `uv run sightline serve` in one terminal and `npm run dev` here in another; Vite forwards `/api` to port 8000.

## Tagging

Each candidate plays its replay once, from 4 s before its contact frame (t0) to 1 s after. The referee and assistants are dark diamonds marked R and AR. Players are discs with their shirt numbers, the ball is white (grey when it's dead), and A and B wear yellow and cyan rings. A pink cross marks the contact point at t0.

To tag, answer "is it a duel?" (D or N) and give a confidence (1, 2 or 3), then press S to save and open the next one. For a duel, also check:

- **A and B.** Click a player to make them A. Shift-click a player, or the ball, for B. X swaps the two.
- **t0.** Press T to set it to the frame on screen, or drag the pink handle on the timeline.
- **The referee's decision.** It comes pre-filled from DFL's events (F foul given, P play on, U unclear).

The panel lists the evidence, including when DFL logged the event and when the whistle went. Skip (K) leaves a candidate for this session; Back (Backspace) reopens the last one, with its label. The address bar holds the candidate's id, so `#123` opens candidate 123.

## Layout

| File | What it does |
| --- | --- |
| `src/main.ts` | Wiring: the API, playback, keyboard and mouse |
| `src/api.ts` | The tagger API (`src/sightline/api/app.py`) |
| `src/types.ts` | The API's JSON, mirroring `src/sightline/api/models.py` |
| `src/label.ts` | The label being tagged, its edits and the keys that make them |
| `src/replay.ts` | Who is where in a frame, and who was clicked |
| `src/scene.ts` | The three.js pitch |
| `src/timeline.ts` | The timeline under the pitch |
| `src/panel.ts` | The side panel |

`tests/` covers the pure modules (`label`, `replay` and `timeline`) with Vitest.
