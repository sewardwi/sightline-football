// The label being tagged (a draft), the edits made to it, and the keys that make them.
// Pure functions only, so they can be tested without a browser.
import type { ContactType, IncidentView, LabelIn, Outcome } from "./types";

export type Confidence = 1 | 2 | 3;

export interface Draft {
  isDuel: boolean | null; // null until the tagger says
  t0Frame: number;
  playerA: number;
  playerB: number | null; // null: the ball stands in for B
  outcome: Outcome | null;
  contactType: ContactType | null;
  confidence: Confidence | null;
  notes: string;
}

export type Edit =
  | { kind: "duel"; isDuel: boolean }
  | { kind: "outcome"; outcome: Outcome }
  | { kind: "confidence"; confidence: Confidence }
  | { kind: "contact"; contactType: ContactType | null }
  | { kind: "t0"; frame: number }
  | { kind: "a"; track: number }
  | { kind: "b"; track: number | null }
  | { kind: "swap" }
  | { kind: "notes"; notes: string };

export type Command =
  | { kind: "edit"; edit: Edit }
  | { kind: "play" }
  | { kind: "step"; frames: number }
  | { kind: "setT0" }
  | { kind: "jumpT0" }
  | { kind: "save" }
  | { kind: "skip" }
  | { kind: "back" }
  | { kind: "zoom" };

/** Where tagging a candidate starts: its saved label, or the candidate and DFL's decision. */
export function startDraft(view: IncidentView): Draft {
  const s = view.suggested;
  const draft: Draft = {
    isDuel: null,
    t0Frame: s.t0_frame,
    playerA: s.player_a,
    playerB: s.player_b,
    outcome: s.outcome,
    contactType: s.contact_type,
    confidence: null,
    notes: "",
  };
  const label = view.label;
  if (label === null) return draft;
  draft.isDuel = label.is_duel;
  draft.confidence = asConfidence(label.confidence);
  draft.notes = label.notes;
  if (label.is_duel && label.t0_frame !== null && label.player_a !== null) {
    draft.t0Frame = label.t0_frame;
    draft.playerA = label.player_a;
    draft.playerB = label.player_b;
    draft.outcome = label.outcome;
    draft.contactType = label.contact_type;
  }
  return draft;
}

export function edit(draft: Draft, e: Edit): Draft {
  switch (e.kind) {
    case "duel":
      return { ...draft, isDuel: e.isDuel };
    case "outcome":
      return { ...draft, outcome: e.outcome };
    case "confidence":
      return { ...draft, confidence: e.confidence };
    case "contact":
      return { ...draft, contactType: e.contactType };
    case "t0":
      return { ...draft, t0Frame: e.frame };
    case "notes":
      return { ...draft, notes: e.notes };
    case "a":
      return e.track === draft.playerB ? swap(draft) : { ...draft, playerA: e.track };
    case "b":
      return e.track === draft.playerA ? swap(draft) : { ...draft, playerB: e.track };
    case "swap":
      return swap(draft);
  }
}

function swap(draft: Draft): Draft {
  if (draft.playerB === null) return draft; // the ball can't be player A
  return { ...draft, playerA: draft.playerB, playerB: draft.playerA };
}

/** What the tagger still has to do before the draft can be saved. */
export function problems(draft: Draft): string[] {
  const missing: string[] = [];
  if (draft.isDuel === null) missing.push("Is it a duel? Press D or N.");
  if (draft.isDuel && draft.outcome === null) {
    missing.push("What did the referee decide? Press F, P or U.");
  }
  if (draft.confidence === null) missing.push("How sure are you? Press 1, 2 or 3.");
  return missing;
}

/** The label to save. Throws if the draft isn't finished (see `problems`). */
export function toLabel(draft: Draft, secondsSpent: number): LabelIn {
  const missing = problems(draft);
  if (missing.length > 0 || draft.confidence === null) throw new Error(missing.join(" "));
  const duel = draft.isDuel === true;
  return {
    is_duel: duel,
    confidence: draft.confidence,
    t0_frame: duel ? draft.t0Frame : null,
    player_a: duel ? draft.playerA : null,
    player_b: duel ? draft.playerB : null,
    outcome: duel ? draft.outcome : null,
    contact_type: duel ? draft.contactType : null,
    notes: draft.notes,
    seconds_spent: Math.round(secondsSpent * 10) / 10,
  };
}

/** The command a key press stands for; Shift+arrows step a second (`fps` frames). */
export function command(key: string, shift: boolean, fps: number): Command | null {
  switch (key) {
    case " ":
      return { kind: "play" };
    case "ArrowRight":
      return { kind: "step", frames: shift ? fps : 1 };
    case "ArrowLeft":
      return { kind: "step", frames: shift ? -fps : -1 };
    case "Backspace":
      return { kind: "back" };
  }
  switch (key.toLowerCase()) {
    case "d":
      return { kind: "edit", edit: { kind: "duel", isDuel: true } };
    case "n":
      return { kind: "edit", edit: { kind: "duel", isDuel: false } };
    case "f":
      return { kind: "edit", edit: { kind: "outcome", outcome: "foul_given" } };
    case "p":
      return { kind: "edit", edit: { kind: "outcome", outcome: "play_on" } };
    case "u":
      return { kind: "edit", edit: { kind: "outcome", outcome: "unclear" } };
    case "1":
    case "2":
    case "3":
      return { kind: "edit", edit: { kind: "confidence", confidence: Number(key) as Confidence } };
    case "x":
      return { kind: "edit", edit: { kind: "swap" } };
    case "t":
      return { kind: "setT0" };
    case "j":
      return { kind: "jumpT0" };
    case "s":
      return { kind: "save" };
    case "k":
      return { kind: "skip" };
    case "z":
      return { kind: "zoom" };
  }
  return null;
}

function asConfidence(value: number): Confidence | null {
  return value === 1 || value === 2 || value === 3 ? value : null;
}
