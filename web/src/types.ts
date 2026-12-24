// The tagger API's JSON, mirroring src/sightline/api/models.py: change both together.

export type Outcome = "foul_given" | "play_on" | "unclear";
export const OUTCOMES: readonly Outcome[] = ["foul_given", "play_on", "unclear"];

export const CONTACT_TYPES = [
  "tackle",
  "challenge",
  "holding",
  "pushing",
  "aerial",
  "handball",
  "other",
] as const;
export type ContactType = (typeof CONTACT_TYPES)[number];

export type Role = "player" | "goalkeeper" | "referee" | "assistant_referee" | "other";
export type Team = "left" | "right";

export interface EventRef {
  event_id: number;
  label: string;
}

/** One tracked person over the replay: a position per frame, null where untracked. */
export interface Person {
  track_id: number;
  role: Role;
  team: Team | null;
  jersey: number | null;
  x_m: (number | null)[];
  y_m: (number | null)[];
}

export interface BallPath {
  x_m: (number | null)[];
  y_m: (number | null)[];
  z_m: (number | null)[];
  alive: boolean[];
}

export interface Suggested {
  t0_frame: number;
  player_a: number;
  player_b: number | null; // null: the ball stands in for B
  outcome: Outcome;
  contact_type: ContactType | null;
}

export interface LabelIn {
  is_duel: boolean;
  confidence: number;
  t0_frame: number | null;
  player_a: number | null;
  player_b: number | null;
  outcome: Outcome | null;
  contact_type: ContactType | null;
  notes: string;
  seconds_spent: number | null;
}

export interface LabelOut extends LabelIn {
  person_a: string | null;
  person_b: string | null;
  tagged_at: string;
}

export interface IncidentView {
  incident_id: number;
  place: number;
  total: number;
  match_id: string;
  half: number;
  source: string;
  rank_score: number;
  t0_frame: number;
  player_a: number;
  player_b: number | null;
  distance_m: number;
  logged_frame: number | null;
  whistle_frame: number | null;
  ball_z_m: number | null;
  events: EventRef[];
  fps: number;
  pitch_length_m: number;
  pitch_width_m: number;
  first_frame: number;
  last_frame: number;
  people: Person[];
  ball: BallPath;
  suggested: Suggested;
  label: LabelOut | null;
}

export interface Progress {
  total: number;
  tagged: number;
  duels: number;
  not_duels: number;
  median_seconds_spent: number | null;
}
