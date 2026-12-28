// The tagger: wires the pitch, the timeline and the panel to the API, the keyboard and the mouse.
import * as api from "./api";
import {
  command,
  edit,
  problems,
  startDraft,
  toLabel,
  type Command,
  type Draft,
  type Edit,
} from "./label";
import { Panel } from "./panel";
import { ballAt, frameIndex, nearestPlayer, positionAt } from "./replay";
import { PitchScene } from "./scene";
import { formatOffset, Timeline } from "./timeline";
import type { IncidentView } from "./types";
import "./style.css";

const CLICK_REACH_PX = 14; // a click picks the nearest player within this many pixels ...
const CLICK_REACH_MIN_M = 1.0; // ... or this many metres, whichever is more
const DRAG_PX = 4; // a press that moves further than this pans instead of picking
const WHEEL_ZOOM = 0.0015; // zoom factor per wheel delta unit, as exp(delta * this)

interface Tagging {
  view: IncidentView;
  draft: Draft;
  position: number; // replay index, fractional while playing
}

const byId = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const canvas = byId<HTMLCanvasElement>("pitch");
const hudEl = byId("hud");
const statusEl = byId("status");

const scene = new PitchScene(canvas);
const timeline = new Timeline(byId("timeline"), {
  seek: (frame) => {
    pause();
    if (current) seekTo(frameIndex(current.view, frame));
  },
  moveT0: (frame) => apply({ kind: "t0", frame }),
});
const panel = new Panel(byId("panel"), apply, run);

let current: Tagging | null = null;
let playing = false;
let hover: number | null = null;
let dirty = true;
let lastTick = performance.now();
let busy = false;
const skipped = new Set<number>(); // skipped this session; a reload brings them back
const visited: number[] = []; // for Back
let prefetched: { id: number; view: Promise<IncidentView> } | null = null;

// Time spent on the current candidate, counted only while the tab is visible.
let spentMs = 0;
let since = performance.now();
document.addEventListener("visibilitychange", () => {
  if (document.hidden) spentMs += performance.now() - since;
  else since = performance.now();
});
const spentSeconds = () => (spentMs + (document.hidden ? 0 : performance.now() - since)) / 1000;

function apply(e: Edit): void {
  if (!current) return;
  current.draft = edit(current.draft, e);
  panel.render(current.draft);
  dirty = true;
}

function run(c: Command): void {
  if (c.kind === "back") return void exclusive(back);
  if (!current) return;
  const { view } = current;
  switch (c.kind) {
    case "edit":
      return apply(c.edit);
    case "play":
      return togglePlay();
    case "step":
      pause();
      return seekTo(Math.floor(current.position) + c.frames);
    case "setT0":
      return apply({ kind: "t0", frame: view.first_frame + Math.floor(current.position) });
    case "jumpT0":
      pause();
      return seekTo(frameIndex(view, current.draft.t0Frame));
    case "save":
      return void exclusive(save);
    case "skip":
      return void exclusive(skip);
    case "zoom":
      scene.toggleZoom();
      dirty = true;
      return;
  }
}

/** Run one navigation at a time, so a held key can't save twice. */
async function exclusive(task: () => Promise<void>): Promise<void> {
  if (busy) return;
  busy = true;
  try {
    await task();
  } catch (error) {
    say(error instanceof Error ? error.message : String(error), "error");
  } finally {
    busy = false;
  }
}

async function save(): Promise<void> {
  if (!current) return;
  const { view, draft } = current;
  const missing = problems(draft);
  if (missing.length > 0) return say(missing.join(" "), "problem");
  // A label edited later keeps the time first spent on it.
  const seconds = (view.label?.seconds_spent ?? 0) + spentSeconds();
  await api.saveLabel(view.incident_id, toLabel(draft, seconds));
  skipped.delete(view.incident_id);
  visited.push(view.incident_id);
  await goNext(`Saved candidate ${view.incident_id}.`);
}

async function skip(): Promise<void> {
  if (!current) return;
  const id = current.view.incident_id;
  skipped.add(id);
  visited.push(id);
  await goNext(`Skipped candidate ${id} for this session.`);
}

async function back(): Promise<void> {
  const id = visited.pop();
  if (id === undefined) return say("Nothing to go back to.", "problem");
  await show(id);
}

async function goNext(note = ""): Promise<void> {
  const id = await api.next(skipped);
  if (id === null) return finish();
  await show(id, note);
}

async function show(id: number, note = ""): Promise<void> {
  const ready = prefetched?.id === id ? prefetched.view.catch(() => api.incident(id)) : null;
  const view = await (ready ?? api.incident(id));
  current = { view, draft: startDraft(view), position: 0 };
  scene.setIncident(view);
  timeline.setIncident(view);
  panel.setIncident(view);
  panel.render(current.draft);
  hover = null;
  spentMs = 0;
  since = performance.now();
  history.replaceState(null, "", `#${id}`);
  byId("where").textContent =
    `Candidate ${view.incident_id}, ${view.place.toLocaleString()} of ` +
    `${view.total.toLocaleString()} in the queue · ${view.match_id}, half ${view.half}`;
  say(note || (view.label ? "Already tagged: change it and save, or skip." : ""));
  play(); // every replay starts by playing through once
  void refreshProgress();
  prefetch(id);
}

function finish(): void {
  current = null;
  pause();
  byId("where").textContent = "";
  say("Every candidate is tagged or skipped. Reload to see the skipped ones again.", "done");
  void refreshProgress();
}

/** Fetch the candidate that comes after this one, so Save shows it at once. */
function prefetch(after: number): void {
  prefetched = null;
  api
    .next([...skipped, after])
    .then((id) => {
      if (id === null || current?.view.incident_id !== after) return;
      const view = api.incident(id);
      view.catch(() => undefined); // a failed prefetch is fetched again by `show`
      prefetched = { id, view };
    })
    .catch(() => undefined);
}

async function refreshProgress(): Promise<void> {
  const p = await api.progress();
  const median = p.median_seconds_spent === null ? "" : ` · median ${Math.round(p.median_seconds_spent)} s each`;
  byId("progress").textContent =
    `${p.tagged.toLocaleString()} of ${p.total.toLocaleString()} tagged ` +
    `(${p.duels} ${p.duels === 1 ? "duel" : "duels"}, ${p.not_duels} not)${median}`;
}

function say(text: string, kind: "problem" | "error" | "done" | "" = ""): void {
  statusEl.textContent = text;
  statusEl.className = kind;
}

// Playback

function lastIndex(view: IncidentView): number {
  return view.last_frame - view.first_frame;
}

function play(): void {
  if (!current) return;
  if (current.position >= lastIndex(current.view)) current.position = 0;
  playing = true;
  lastTick = performance.now();
  dirty = true;
}

function pause(): void {
  playing = false;
  dirty = true;
}

function togglePlay(): void {
  if (playing) pause();
  else play();
}

function seekTo(index: number): void {
  if (!current) return;
  current.position = Math.min(Math.max(index, 0), lastIndex(current.view));
  dirty = true;
}

function tick(now: number): void {
  if (current && playing) {
    const last = lastIndex(current.view);
    current.position = Math.min(current.position + ((now - lastTick) / 1000) * current.view.fps, last);
    if (current.position >= last) playing = false;
    dirty = true;
  }
  lastTick = now;
  if (dirty) draw();
  requestAnimationFrame(tick);
}

function draw(): void {
  dirty = false;
  if (!current) return;
  const { view, draft } = current;
  const i = Math.floor(current.position);
  const frame = view.first_frame + i;
  scene.update(i, draft, hover);
  timeline.render(frame, draft.t0Frame);
  const ball = ballAt(view, i);
  const ballText =
    ball === null
      ? "ball not tracked"
      : ball.alive
        ? `ball in play, ${ball.z.toFixed(1)} m up`
        : "ball dead";
  hudEl.textContent = [
    playing ? "▶" : "❚❚",
    formatOffset(frame, draft.t0Frame, view.fps),
    `frame ${frame.toLocaleString()}`,
    ballText,
  ].join("   ");
}

// The mouse: click picks A, Shift-click picks B (or the ball), drag pans, the wheel zooms.

function reachM(): number {
  return Math.max(CLICK_REACH_MIN_M, CLICK_REACH_PX * scene.metresPerPixel());
}

function playerUnder(clientX: number, clientY: number): number | null {
  if (!current) return null;
  const p = scene.toPitch(clientX, clientY);
  return nearestPlayer(current.view, Math.floor(current.position), p.x, p.y, reachM());
}

function pickB(clientX: number, clientY: number): void {
  if (!current) return;
  const { view } = current;
  const i = Math.floor(current.position);
  const p = scene.toPitch(clientX, clientY);
  const track = playerUnder(clientX, clientY);
  const person = view.people.find((q) => q.track_id === track);
  const at = person ? positionAt(person, i) : null;
  const ball = ballAt(view, i);
  const toPlayer = at ? Math.hypot(at.x - p.x, at.y - p.y) : Infinity;
  const toBall = ball ? Math.hypot(ball.x - p.x, ball.y - p.y) : Infinity;
  if (toBall <= reachM() && toBall < toPlayer) apply({ kind: "b", track: null });
  else if (track !== null) apply({ kind: "b", track });
}

let press: { x: number; y: number; lastX: number; lastY: number; panned: boolean } | null = null;

canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  press = { x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, panned: false };
});
canvas.addEventListener("pointermove", (e) => {
  if (press) {
    if (Math.hypot(e.clientX - press.x, e.clientY - press.y) > DRAG_PX) press.panned = true;
    if (press.panned) {
      scene.panBy(e.clientX - press.lastX, e.clientY - press.lastY);
      canvas.style.cursor = "grabbing";
      dirty = true;
    }
    press.lastX = e.clientX;
    press.lastY = e.clientY;
    return;
  }
  const under = playerUnder(e.clientX, e.clientY);
  if (under !== hover) {
    hover = under;
    dirty = true;
  }
  canvas.style.cursor = hover === null ? "grab" : "pointer";
});
canvas.addEventListener("pointerup", (e) => {
  const p = press;
  press = null;
  canvas.style.cursor = "grab";
  if (!p || p.panned) return;
  if (e.shiftKey) return pickB(e.clientX, e.clientY);
  const track = playerUnder(e.clientX, e.clientY);
  if (track !== null) apply({ kind: "a", track });
});
canvas.addEventListener("pointerleave", () => {
  if (hover === null) return;
  hover = null;
  dirty = true;
});
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    scene.zoomBy(Math.exp(e.deltaY * WHEEL_ZOOM), e.clientX, e.clientY);
    dirty = true;
  },
  { passive: false },
);

// The keyboard: every key goes to the tagger unless a text box has it.

window.addEventListener("keydown", (e) => {
  const target = e.target as HTMLElement;
  if (target.closest("textarea, input, select")) {
    if (e.key === "Escape") target.blur();
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const c = command(e.key, e.shiftKey, current?.view.fps ?? 25);
  if (!c) return;
  e.preventDefault();
  if (e.repeat && c.kind !== "step") return; // a held S mustn't save the next candidate too
  run(c);
});

// Open the candidate in the address (#id), or the top of the queue.

function fromHash(): number | null {
  const id = Number(location.hash.slice(1));
  return Number.isInteger(id) && id > 0 ? id : null;
}

window.addEventListener("hashchange", () => {
  const id = fromHash();
  if (id !== null && id !== current?.view.incident_id) void exclusive(() => show(id));
});

const opening = fromHash();
void exclusive(() => (opening === null ? goNext() : show(opening)));
requestAnimationFrame(tick);
