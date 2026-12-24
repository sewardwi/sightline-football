// Looking things up in a candidate's replay: who is where in a frame, and who was clicked.
import type { IncidentView, Person, Role, Team } from "./types";

export interface Body {
  trackId: number;
  role: Role;
  team: Team | null;
  jersey: number | null;
  x: number;
  y: number;
}

export interface BallState {
  x: number;
  y: number;
  z: number;
  alive: boolean;
}

export interface Point {
  x: number;
  y: number;
}

const OFFICIALS: readonly Role[] = ["referee", "assistant_referee"];

export function isOfficial(role: Role): boolean {
  return OFFICIALS.includes(role);
}

/** A frame's index into the replay's arrays, clamped to the replay. */
export function frameIndex(view: IncidentView, frame: number): number {
  const last = view.last_frame - view.first_frame;
  return Math.min(Math.max(frame - view.first_frame, 0), last);
}

export function positionAt(person: Person, i: number): Point | null {
  const x = person.x_m[i];
  const y = person.y_m[i];
  return x == null || y == null ? null : { x, y };
}

/** Everyone tracked at replay index `i`. */
export function bodiesAt(view: IncidentView, i: number): Body[] {
  const bodies: Body[] = [];
  for (const p of view.people) {
    const at = positionAt(p, i);
    if (at === null) continue;
    bodies.push({ trackId: p.track_id, role: p.role, team: p.team, jersey: p.jersey, ...at });
  }
  return bodies;
}

export function ballAt(view: IncidentView, i: number): BallState | null {
  const b = view.ball;
  const x = b.x_m[i];
  const y = b.y_m[i];
  if (x == null || y == null) return null;
  return { x, y, z: b.z_m[i] ?? 0, alive: b.alive[i] ?? false };
}

/** The player (never an official) nearest (x, y) at index `i`, within `reachM`. */
export function nearestPlayer(
  view: IncidentView,
  i: number,
  x: number,
  y: number,
  reachM: number,
): number | null {
  let best: number | null = null;
  let bestDistance = reachM;
  for (const body of bodiesAt(view, i)) {
    if (isOfficial(body.role)) continue;
    const distance = Math.hypot(body.x - x, body.y - y);
    if (distance <= bestDistance) {
      best = body.trackId;
      bestDistance = distance;
    }
  }
  return best;
}

/** A and B's midpoint at index `i` (the ball for a null B), or whichever is tracked. */
export function contactPoint(
  view: IncidentView,
  i: number,
  playerA: number,
  playerB: number | null,
): Point | null {
  const person = (track: number) => view.people.find((p) => p.track_id === track);
  const pa = person(playerA);
  const a = pa ? positionAt(pa, i) : null;
  let b: Point | null;
  if (playerB === null) {
    b = ballAt(view, i);
  } else {
    const pb = person(playerB);
    b = pb ? positionAt(pb, i) : null;
  }
  if (a && b) return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  const one = a ?? b;
  return one ? { x: one.x, y: one.y } : null;
}

/** How the tagger names a player: shirt number and side, or the ball for a null track. */
export function playerName(view: IncidentView, track: number | null): string {
  if (track === null) return "the ball";
  const p = view.people.find((q) => q.track_id === track);
  if (!p) return `track ${track}`;
  const shirt = p.jersey === null ? `track ${track}` : `#${p.jersey}`;
  const role = p.role === "goalkeeper" ? " (goalkeeper)" : "";
  return p.team === null ? `${shirt}${role}` : `${shirt}${role}, ${p.team} team`;
}
