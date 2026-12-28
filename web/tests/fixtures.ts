// A tiny replay: frames 100-104, t0 at 103. A (track 2, left) runs right along y = 0,
// B (track 3, right) stands at (3, 0); the referee (track 1) stands at (0, -10); A's
// teammate (track 4) stands far off and is missing at frame 100. The ball goes dead at 104.
import type { IncidentView } from "../src/types";

export function view(overrides: Partial<IncidentView> = {}): IncidentView {
  return {
    incident_id: 7,
    place: 3,
    total: 816,
    match_id: "DFL-MAT-J03WN1",
    half: 2,
    source: "dfl_tackle",
    rank_score: 0.99,
    t0_frame: 103,
    player_a: 2,
    player_b: 3,
    distance_m: 0.5,
    logged_frame: 104,
    whistle_frame: null,
    ball_z_m: null,
    events: [{ event_id: 1, label: "TacklingGame" }],
    fps: 25,
    pitch_length_m: 105,
    pitch_width_m: 68,
    first_frame: 100,
    last_frame: 104,
    people: [
      { track_id: 1, role: "referee", team: null, jersey: null, x_m: [0, 0, 0, 0, 0], y_m: [-10, -10, -10, -10, -10] },
      { track_id: 2, role: "player", team: "left", jersey: 7, x_m: [0, 0.5, 1, 1.5, 2], y_m: [0, 0, 0, 0, 0] },
      { track_id: 3, role: "player", team: "right", jersey: 4, x_m: [3, 3, 3, 3, 3], y_m: [0, 0, 0, 0, 0] },
      { track_id: 4, role: "goalkeeper", team: "left", jersey: 1, x_m: [null, -40, -40, -40, -40], y_m: [null, 0, 0, 0, 0] },
    ],
    ball: {
      x_m: [1, 1.5, 2, 2.4, null],
      y_m: [0.2, 0.2, 0.2, 0.2, null],
      z_m: [0, 0.5, 1, 1.2, null],
      alive: [true, true, true, true, false],
    },
    suggested: { t0_frame: 103, player_a: 2, player_b: 3, outcome: "play_on", contact_type: null },
    label: null,
    ...overrides,
  };
}
