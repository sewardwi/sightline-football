import { describe, expect, it } from "vitest";

import { ballAt, bodiesAt, contactPoint, frameIndex, nearestPlayer, playerName } from "../src/replay";
import { view } from "./fixtures";

describe("frameIndex", () => {
  it("turns a frame into an index into the replay, clamped to it", () => {
    expect([99, 100, 103, 104, 200].map((f) => frameIndex(view(), f))).toEqual([0, 0, 3, 4, 4]);
  });
});

describe("bodiesAt", () => {
  it("lists the people tracked in a frame, with their positions", () => {
    expect(bodiesAt(view(), 0).map((b) => b.trackId)).toEqual([1, 2, 3]);
    expect(bodiesAt(view(), 2).find((b) => b.trackId === 2)).toMatchObject({ x: 1, y: 0 });
  });
});

describe("ballAt", () => {
  it("gives the ball's position, height and status, or null where untracked", () => {
    expect(ballAt(view(), 3)).toEqual({ x: 2.4, y: 0.2, z: 1.2, alive: true });
    expect(ballAt(view(), 4)).toBeNull();
  });
});

describe("nearestPlayer", () => {
  it("picks the player nearest a point within reach, never an official", () => {
    expect(nearestPlayer(view(), 2, 2.7, 0.3, 1.5)).toBe(3);
    expect(nearestPlayer(view(), 2, 0.1, -9.8, 1.5)).toBeNull(); // the referee
    expect(nearestPlayer(view(), 2, 10, 10, 1.5)).toBeNull();
  });
});

describe("contactPoint", () => {
  it("is the midpoint of A and B in a frame", () => {
    expect(contactPoint(view(), 3, 2, 3)).toEqual({ x: 2.25, y: 0 });
  });

  it("uses the ball for B when the ball stands in for it", () => {
    expect(contactPoint(view(), 3, 2, null)).toEqual({ x: 1.95, y: 0.1 });
  });

  it("falls back to whoever is tracked", () => {
    expect(contactPoint(view(), 0, 4, 3)).toEqual({ x: 3, y: 0 });
    expect(contactPoint(view(), 4, 2, null)).toEqual({ x: 2, y: 0 });
  });
});

describe("playerName", () => {
  it("names a player by shirt and side, and the ball as the ball", () => {
    expect(playerName(view(), 2)).toBe("#7, left team");
    expect(playerName(view(), 4)).toBe("#1 (goalkeeper), left team");
    expect(playerName(view(), null)).toBe("the ball");
    expect(playerName(view(), 99)).toBe("track 99");
  });
});
