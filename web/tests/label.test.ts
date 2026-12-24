import { describe, expect, it } from "vitest";

import { command, edit, problems, startDraft, toLabel } from "../src/label";
import { view } from "./fixtures";

describe("startDraft", () => {
  it("starts from the candidate and DFL's decision, leaving duel and confidence to the tagger", () => {
    expect(startDraft(view())).toEqual({
      isDuel: null,
      t0Frame: 103,
      playerA: 2,
      playerB: 3,
      outcome: "play_on",
      contactType: null,
      confidence: null,
      notes: "",
    });
  });

  it("starts from the saved label when there is one", () => {
    const saved = view({
      label: {
        is_duel: true,
        confidence: 2,
        t0_frame: 101,
        player_a: 3,
        player_b: null,
        outcome: "unclear",
        contact_type: "handball",
        notes: "arm",
        seconds_spent: 20,
        person_a: "P3",
        person_b: null,
        tagged_at: "2026-12-24T10:00:00+00:00",
      },
    });
    expect(startDraft(saved)).toEqual({
      isDuel: true,
      t0Frame: 101,
      playerA: 3,
      playerB: null,
      outcome: "unclear",
      contactType: "handball",
      confidence: 2,
      notes: "arm",
    });
  });

  it("keeps the candidate's t0, A, B and DFL's decision under a saved not-a-duel label", () => {
    const saved = view({
      label: {
        is_duel: false,
        confidence: 3,
        t0_frame: null,
        player_a: null,
        player_b: null,
        outcome: null,
        contact_type: null,
        notes: "",
        seconds_spent: 5,
        person_a: null,
        person_b: null,
        tagged_at: "t",
      },
    });
    const draft = startDraft(saved);
    expect([draft.isDuel, draft.confidence, draft.t0Frame, draft.playerA, draft.playerB]).toEqual([
      false, 3, 103, 2, 3,
    ]);
    expect(draft.outcome).toBe("play_on");
  });
});

describe("edit", () => {
  const draft = startDraft(view());

  it("sets the duel, decision, confidence, contact, t0 and notes", () => {
    let d = edit(draft, { kind: "duel", isDuel: true });
    d = edit(d, { kind: "outcome", outcome: "foul_given" });
    d = edit(d, { kind: "confidence", confidence: 3 });
    d = edit(d, { kind: "contact", contactType: "holding" });
    d = edit(d, { kind: "t0", frame: 101 });
    d = edit(d, { kind: "notes", notes: "late" });
    expect(d).toMatchObject({
      isDuel: true,
      outcome: "foul_given",
      confidence: 3,
      contactType: "holding",
      t0Frame: 101,
      notes: "late",
    });
    expect(draft.isDuel).toBeNull(); // edits never change the draft they start from
  });

  it("makes a new player A, and swaps when A is set to B's player", () => {
    expect(edit(draft, { kind: "a", track: 4 })).toMatchObject({ playerA: 4, playerB: 3 });
    expect(edit(draft, { kind: "a", track: 3 })).toMatchObject({ playerA: 3, playerB: 2 });
    expect(edit(draft, { kind: "b", track: 2 })).toMatchObject({ playerA: 3, playerB: 2 });
    expect(edit(draft, { kind: "swap" })).toMatchObject({ playerA: 3, playerB: 2 });
  });

  it("lets the ball stand in for B, and never swaps the ball into A", () => {
    const ball = edit(draft, { kind: "b", track: null });
    expect(ball).toMatchObject({ playerA: 2, playerB: null });
    expect(edit(ball, { kind: "swap" })).toEqual(ball);
  });
});

describe("problems", () => {
  it("asks for the duel and the confidence before saving", () => {
    expect(problems(startDraft(view()))).toEqual([
      "Is it a duel? Press D or N.",
      "How sure are you? Press 1, 2 or 3.",
    ]);
  });

  it("asks a duel for the referee's decision", () => {
    let d = edit(startDraft(view()), { kind: "duel", isDuel: true });
    d = edit({ ...d, outcome: null }, { kind: "confidence", confidence: 2 });
    expect(problems(d)).toEqual(["What did the referee decide? Press F, P or U."]);
  });

  it("is happy with a complete label, or with not a duel and a confidence", () => {
    const duel = edit(edit(startDraft(view()), { kind: "duel", isDuel: true }), {
      kind: "confidence",
      confidence: 3,
    });
    expect(problems(duel)).toEqual([]);
    const notDuel = edit(edit(duel, { kind: "duel", isDuel: false }), { kind: "outcome", outcome: "unclear" });
    expect(problems({ ...notDuel, outcome: null })).toEqual([]);
  });
});

describe("toLabel", () => {
  const duel = edit(edit(startDraft(view()), { kind: "duel", isDuel: true }), {
    kind: "confidence",
    confidence: 3,
  });

  it("sends a duel's t0, players and decision, and the time spent to 0.1 s", () => {
    expect(toLabel(duel, 23.456)).toEqual({
      is_duel: true,
      confidence: 3,
      t0_frame: 103,
      player_a: 2,
      player_b: 3,
      outcome: "play_on",
      contact_type: null,
      notes: "",
      seconds_spent: 23.5,
    });
  });

  it("sends only the confidence and notes for not a duel", () => {
    const notDuel = edit(duel, { kind: "duel", isDuel: false });
    expect(toLabel({ ...notDuel, notes: "no contact" }, 4)).toEqual({
      is_duel: false,
      confidence: 3,
      t0_frame: null,
      player_a: null,
      player_b: null,
      outcome: null,
      contact_type: null,
      notes: "no contact",
      seconds_spent: 4,
    });
  });

  it("refuses an unfinished draft", () => {
    expect(() => toLabel(startDraft(view()), 1)).toThrow("duel");
  });
});

describe("command", () => {
  it.each([
    [" ", false, { kind: "play" }],
    ["ArrowRight", false, { kind: "step", frames: 1 }],
    ["ArrowLeft", false, { kind: "step", frames: -1 }],
    ["ArrowRight", true, { kind: "step", frames: 25 }],
    ["ArrowLeft", true, { kind: "step", frames: -25 }],
    ["d", false, { kind: "edit", edit: { kind: "duel", isDuel: true } }],
    ["N", true, { kind: "edit", edit: { kind: "duel", isDuel: false } }],
    ["f", false, { kind: "edit", edit: { kind: "outcome", outcome: "foul_given" } }],
    ["p", false, { kind: "edit", edit: { kind: "outcome", outcome: "play_on" } }],
    ["u", false, { kind: "edit", edit: { kind: "outcome", outcome: "unclear" } }],
    ["2", false, { kind: "edit", edit: { kind: "confidence", confidence: 2 } }],
    ["x", false, { kind: "edit", edit: { kind: "swap" } }],
    ["t", false, { kind: "setT0" }],
    ["j", false, { kind: "jumpT0" }],
    ["s", false, { kind: "save" }],
    ["k", false, { kind: "skip" }],
    ["Backspace", false, { kind: "back" }],
    ["z", false, { kind: "zoom" }],
  ])("maps %j (shift %s)", (key, shift, expected) => {
    expect(command(key, shift, 25)).toEqual(expected);
  });

  it("ignores other keys", () => {
    expect(command("q", false, 25)).toBeNull();
    expect(command("4", false, 25)).toBeNull();
  });
});
