// The side panel: the candidate's evidence and the label form. Buttons do what their keys do.
import type { Command, Draft, Edit } from "./label";
import { playerName } from "./replay";
import { formatOffset } from "./timeline";
import { CONTACT_TYPES, type ContactType, type IncidentView, type Outcome } from "./types";

const SOURCE_NAMES: Record<string, string> = {
  dfl_foul: "a DFL foul event",
  dfl_handball: "a DFL handball event",
  dfl_tackle: "a DFL tackle event",
  proximity: "players coming close",
};

const OUTCOME_NAMES: Record<Outcome, string> = {
  foul_given: "Foul given",
  play_on: "Play on",
  unclear: "Unclear",
};

export class Panel {
  private view: IncidentView | null = null;

  constructor(
    private readonly root: HTMLElement,
    onEdit: (edit: Edit) => void,
    onCommand: (command: Command) => void,
  ) {
    const contact = root.querySelector<HTMLSelectElement>("#contact")!;
    contact.innerHTML =
      `<option value="">-</option>` +
      CONTACT_TYPES.map((c) => `<option value="${c}">${c}</option>`).join("");
    root.addEventListener("click", (e) => {
      const button = (e.target as HTMLElement).closest("button");
      if (!button) return;
      const { duel, outcome, confidence, command } = button.dataset;
      if (duel) onEdit({ kind: "duel", isDuel: duel === "true" });
      if (outcome) onEdit({ kind: "outcome", outcome: outcome as Outcome });
      if (confidence) onEdit({ kind: "confidence", confidence: Number(confidence) as 1 | 2 | 3 });
      if (command === "swap") onEdit({ kind: "swap" });
      if (command === "ball") onEdit({ kind: "b", track: null });
      if (command && command !== "swap" && command !== "ball") {
        onCommand({ kind: command } as Command);
      }
      button.blur(); // keep keys going to the tagger, not the button
    });
    contact.addEventListener("change", () => {
      const value = contact.value as ContactType | "";
      onEdit({ kind: "contact", contactType: value === "" ? null : value });
      contact.blur();
    });
    const notes = root.querySelector<HTMLTextAreaElement>("#notes")!;
    notes.addEventListener("input", () => onEdit({ kind: "notes", notes: notes.value }));
  }

  setIncident(view: IncidentView): void {
    this.view = view;
    const fps = view.fps;
    const rows: [string, string][] = [
      ["Found by", SOURCE_NAMES[view.source] ?? view.source],
      ["Match", `${view.match_id}, half ${view.half}`],
      ["Candidate t0", `frame ${view.t0_frame.toLocaleString()}`],
      [view.player_b === null ? "A to ball" : "A to B", `${view.distance_m.toFixed(2)} m`],
    ];
    if (view.ball_z_m !== null) rows.push(["Ball height", `${view.ball_z_m.toFixed(2)} m`]);
    const fromT0 = (frame: number) => {
      const offset = formatOffset(frame, view.t0_frame, fps);
      return offset === "t0" ? "at t0" : `${offset} from t0`;
    };
    if (view.logged_frame !== null) rows.push(["DFL logged it", fromT0(view.logged_frame)]);
    if (view.whistle_frame !== null) rows.push(["Whistle", fromT0(view.whistle_frame)]);
    rows.push(["DFL events", view.events.map((e) => e.label).join(", ") || "none"]);
    this.part("#evidence").innerHTML = rows
      .map(([k, v]) => `<dt>${k}</dt><dd>${escape(v)}</dd>`)
      .join("");
    this.part("#outcome-source").textContent =
      `DFL: ${OUTCOME_NAMES[view.suggested.outcome].toLowerCase()}`;
  }

  render(draft: Draft): void {
    const view = this.view;
    if (!view) return;
    const pressed = (selector: string, on: (el: HTMLElement) => boolean) => {
      for (const el of this.root.querySelectorAll<HTMLElement>(selector)) {
        el.classList.toggle("on", on(el));
      }
    };
    pressed("[data-duel]", (el) => String(draft.isDuel) === el.dataset.duel);
    pressed("[data-outcome]", (el) => draft.outcome === el.dataset.outcome);
    pressed("[data-confidence]", (el) => String(draft.confidence) === el.dataset.confidence);
    this.part("#duel-fields").classList.toggle("muted", draft.isDuel === false);
    this.part("#player-a").textContent = playerName(view, draft.playerA);
    this.part("#player-b").textContent = playerName(view, draft.playerB);
    const moved = formatOffset(draft.t0Frame, view.t0_frame, view.fps);
    this.part("#t0").textContent =
      `Frame ${draft.t0Frame.toLocaleString()}, ` +
      (moved === "t0" ? "as the candidate found it" : `${moved} from the candidate's`);
    const contact = this.root.querySelector<HTMLSelectElement>("#contact")!;
    contact.value = draft.contactType ?? "";
    const notes = this.root.querySelector<HTMLTextAreaElement>("#notes")!;
    if (document.activeElement !== notes) notes.value = draft.notes;
  }

  private part(selector: string): HTMLElement {
    return this.root.querySelector<HTMLElement>(selector)!;
  }
}

function escape(text: string): string {
  return text.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
}
