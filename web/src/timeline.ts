// The replay's timeline: the playhead, t0 (dragged to move it), the logged frame, the
// whistle and the spells with the ball dead. The frame <-> position maths is pure.
import type { IncidentView } from "./types";

export function frameToFraction(frame: number, first: number, last: number): number {
  return last === first ? 0 : (frame - first) / (last - first);
}

export function fractionToFrame(fraction: number, first: number, last: number): number {
  const clamped = Math.min(Math.max(fraction, 0), 1);
  return first + Math.round(clamped * (last - first));
}

/** A frame's time from t0, e.g. "-1.00 s", or "t0". */
export function formatOffset(frame: number, t0: number, fps: number): string {
  if (frame === t0) return "t0";
  const seconds = (frame - t0) / fps;
  return `${seconds > 0 ? "+" : ""}${seconds.toFixed(2)} s`;
}

/** Runs of indices where the ball is dead, inclusive. */
export function deadSpans(alive: boolean[]): { start: number; end: number }[] {
  const spans: { start: number; end: number }[] = [];
  alive.forEach((inPlay, i) => {
    const last = spans[spans.length - 1];
    if (inPlay) return;
    if (last && last.end === i - 1) last.end = i;
    else spans.push({ start: i, end: i });
  });
  return spans;
}

export interface TimelineHandlers {
  seek(frame: number): void;
  moveT0(frame: number): void;
}

/** The timeline under the pitch. Click or drag on it to seek; drag the t0 handle to move t0. */
export class Timeline {
  private view: IncidentView | null = null;
  private readonly track: HTMLElement;
  private readonly playhead: HTMLElement;
  private readonly t0: HTMLElement;
  private readonly candidateT0: HTMLElement;
  private readonly logged: HTMLElement;
  private readonly whistle: HTMLElement;
  private readonly dead: HTMLElement;
  private readonly ticks: HTMLElement;
  private dragging: "seek" | "t0" | null = null;

  constructor(root: HTMLElement, private readonly handlers: TimelineHandlers) {
    root.innerHTML = `
      <div class="track">
        <div class="dead"></div>
        <div class="ticks"></div>
        <div class="marker logged" title="DFL logged the event here"></div>
        <div class="marker whistle" title="The whistle: the ball went dead"></div>
        <div class="marker candidate" title="The candidate's own t0"></div>
        <div class="playhead"></div>
        <div class="t0" title="t0: drag to move it (or press T)"><span>t0</span></div>
      </div>`;
    const part = (name: string) => root.querySelector<HTMLElement>(`.${name}`)!;
    this.track = part("track");
    this.playhead = part("playhead");
    this.t0 = part("t0");
    this.candidateT0 = part("candidate");
    this.logged = part("logged");
    this.whistle = part("whistle");
    this.dead = part("dead");
    this.ticks = part("ticks");
    this.track.addEventListener("pointerdown", (e) => this.start(e));
    window.addEventListener("pointermove", (e) => this.move(e));
    window.addEventListener("pointerup", () => (this.dragging = null));
  }

  /** Draw a new candidate's fixed parts: ticks, markers and dead-ball spells. */
  setIncident(view: IncidentView): void {
    this.view = view;
    const { first_frame: first, last_frame: last, fps } = view;
    const at = (frame: number) => `${100 * frameToFraction(frame, first, last)}%`;
    const span = (start: number, end: number) =>
      `left:${at(start)};width:calc(${at(end)} - ${at(start)})`;
    this.dead.innerHTML = deadSpans(view.ball.alive)
      .map((s) => `<i style="${span(first + s.start, first + s.end + 1)}"></i>`)
      .join("");
    const ticks: string[] = [];
    for (let f = view.t0_frame - fps * Math.floor((view.t0_frame - first) / fps); f <= last; f += fps) {
      const seconds = Math.round((f - view.t0_frame) / fps);
      ticks.push(`<i style="left:${at(f)}"><b>${seconds > 0 ? "+" : ""}${seconds} s</b></i>`);
    }
    this.ticks.innerHTML = ticks.join("");
    this.place(this.candidateT0, view.t0_frame);
    this.place(this.logged, view.logged_frame);
    this.place(this.whistle, view.whistle_frame);
  }

  render(frame: number, t0: number): void {
    this.place(this.playhead, frame);
    this.place(this.t0, t0);
  }

  private place(el: HTMLElement, frame: number | null): void {
    const v = this.view;
    if (!v || frame === null || frame < v.first_frame || frame > v.last_frame) {
      el.hidden = true;
      return;
    }
    el.hidden = false;
    el.style.left = `${100 * frameToFraction(frame, v.first_frame, v.last_frame)}%`;
  }

  private frameAt(clientX: number): number | null {
    const v = this.view;
    if (!v) return null;
    const rect = this.track.getBoundingClientRect();
    return fractionToFrame((clientX - rect.left) / rect.width, v.first_frame, v.last_frame);
  }

  private start(e: PointerEvent): void {
    this.dragging = this.t0.contains(e.target as Node) ? "t0" : "seek";
    this.move(e);
  }

  private move(e: PointerEvent): void {
    if (this.dragging === null) return;
    const frame = this.frameAt(e.clientX);
    if (frame === null) return;
    if (this.dragging === "t0") this.handlers.moveT0(frame);
    this.handlers.seek(frame);
  }
}
