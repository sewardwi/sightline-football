import { describe, expect, it } from "vitest";

import { deadSpans, formatOffset, fractionToFrame, frameToFraction } from "../src/timeline";

describe("frame and fraction", () => {
  it("maps the replay's frames onto 0 to 1 and back", () => {
    expect(frameToFraction(100, 100, 225)).toBe(0);
    expect(frameToFraction(225, 100, 225)).toBe(1);
    expect(frameToFraction(162.5, 100, 225)).toBe(0.5);
    expect(fractionToFrame(0.5, 100, 225)).toBe(163);
    expect(fractionToFrame(-0.2, 100, 225)).toBe(100);
    expect(fractionToFrame(1.7, 100, 225)).toBe(225);
  });

  it("handles a one-frame replay", () => {
    expect(frameToFraction(5, 5, 5)).toBe(0);
    expect(fractionToFrame(0.9, 5, 5)).toBe(5);
  });
});

describe("formatOffset", () => {
  it("writes a frame's time from t0 in seconds", () => {
    expect(formatOffset(100, 100, 25)).toBe("t0");
    expect(formatOffset(75, 100, 25)).toBe("-1.00 s");
    expect(formatOffset(103, 100, 25)).toBe("+0.12 s");
  });
});

describe("deadSpans", () => {
  it("finds the runs of frames with the ball dead", () => {
    expect(deadSpans([true, false, false, true, false])).toEqual([
      { start: 1, end: 2 },
      { start: 4, end: 4 },
    ]);
    expect(deadSpans([true, true])).toEqual([]);
  });
});
