"""Candidates from a DFL match half's events: tackles, fouls, handballs, and free kicks.

What the events say, and how each becomes a candidate (docs/DATA_NOTES.md, DFL, has the
measurements behind every rule):

- `TacklingGame`: a duel; A is the `Winner`, B the `Loser`. DFL logs it a median 1.2 s after
  the two are closest, so t0 is their closest approach from `tackle_search_before_s` before
  the logged frame to `tackle_search_after_s` after.
- `Foul`: a foul the referee gave; A is the `Fouler`, B the `Fouled`. It has no position
  and is logged around the whistle, so t0 is their closest approach in the
  `foul_search_before_s` up to the whistle: the frame the ball went dead (`whistle_frame`).
  If the ball didn't go dead near the logged frame (advantage, or a quick free kick the
  tracking missed), the foul is searched like a tackle instead.
- A `Foul` whose `FoulType` is `handBall` names no fouled player: A is the `Fouler`, and the
  ball stands in for B. t0 is where the ball, in play and at least
  `handball.min_ball_height_m` up, passes closest to A, in the same window as a foul's;
  but if play went on, only up to `handball.search_after_s` after the logged frame, since
  after an unpunished handball the ball often stays with the player who handled it. A foul
  with no fouled player that isn't a handball makes no candidate.
- DFL logs every foul a second time, as a `TacklingGame` with `WinnerResult="fouled"`
  (Winner = Fouled, Loser = Fouler) a few frames earlier. That twin merges into its foul.
- `FreeKick`: restarts play after a stoppage. It merges into the foul logged up to
  `free_kick_link_before_s` before that stoppage began, or during it. A free kick that
  follows an offside, or no foul at all, makes no candidate.

Every event's fate is counted, by (label, outcome), for the candidates report.
"""

import json
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import numpy.typing as npt
import polars as pl

from sightline.config import Config
from sightline.data.tracks import HalfTrack
from sightline.incidents.candidates import NoCandidate, Roster, ball_candidate, event_candidate
from sightline.incidents.model import Candidate, Source, SourceEvent
from sightline.incidents.search import Ball, dead_spell_start, whistle_frame

TACKLE, FOUL, FREE_KICK, OFFSIDE = "TacklingGame", "Foul", "FreeKick", "Offside"
FOULED_RESULT = "fouled"  # a TacklingGame's WinnerResult when it is a foul's twin
HANDBALL_TYPE = "handBall"  # a Foul's FoulType for a handball

# Outcomes, as the report words them.
CANDIDATE = "candidate"
HANDBALL_CANDIDATE = "candidate: a handball, A against the ball"
MERGED_INTO_FOUL = "merged into its foul"
NO_FOULED_PLAYER = "no fouled player, and not a handball"
OUTSIDE_HALF = "logged outside the tracked half"
AFTER_FOUL = "restarts after a foul"
AFTER_FOUL_WITHOUT_CANDIDATE = "restarts after a foul with no candidate"
AFTER_OFFSIDE = "restarts after an offside"
NOTHING_BEFORE = "no foul or offside before it"

Outcomes = Counter[tuple[str, str]]


@dataclass(frozen=True)
class _Event:
    event_id: int
    label: str
    frame: int | None
    event_time: datetime
    attributes: dict[str, dict[str, Any]]

    @property
    def fields(self) -> dict[str, Any]:
        """The attributes of the element naming the event, e.g. a Foul's Fouler."""
        return self.attributes[self.label]

    @property
    def source(self) -> SourceEvent:
        return SourceEvent(self.event_id, self.label)


def dfl_candidates(
    track: HalfTrack, roster: Roster, ball: Ball, events: pl.DataFrame, cfg: Config
) -> tuple[list[Candidate], Outcomes]:
    """Tackle, foul and handball candidates from one half's events, with free kicks merged in.

    `events` is the match's events table (`sightline.data.dfl.events.EVENT_SCHEMA`); only
    this half's are used. `ball` is the half's ball, frame by frame.
    """
    by_label = _events(events, track.half)
    outcomes: Outcomes = Counter()
    fouls, foul_candidates, twins = _fouls(track, roster, ball, by_label, cfg, outcomes)
    tackles = _tackles(track, roster, by_label[TACKLE], twins, cfg, outcomes)
    foul_candidates = _merge_free_kicks(by_label, ball.alive, fouls, foul_candidates, cfg, outcomes)
    return list(foul_candidates.values()) + tackles, outcomes


def _events(events: pl.DataFrame, half: int) -> dict[str, list[_Event]]:
    rows = events.filter(
        (pl.col("half") == half) & pl.col("label").is_in([TACKLE, FOUL, FREE_KICK, OFFSIDE])
    ).sort("event_time", "event_id")
    by_label: dict[str, list[_Event]] = {TACKLE: [], FOUL: [], FREE_KICK: [], OFFSIDE: []}
    for row in rows.iter_rows(named=True):
        by_label[row["label"]].append(
            _Event(
                event_id=row["event_id"],
                label=row["label"],
                frame=row["frame"],
                event_time=row["event_time"],
                attributes=json.loads(row["attributes"]),
            )
        )
    return by_label


def _fouls(
    track: HalfTrack,
    roster: Roster,
    ball: Ball,
    by_label: dict[str, list[_Event]],
    cfg: Config,
    outcomes: Outcomes,
) -> tuple[list[_Event], dict[int, Candidate], set[int]]:
    """Foul and handball candidates by foul id, the fouls with a frame, and the twins merged."""
    c = cfg.candidates
    fouls = [f for f in by_label[FOUL] if f.frame is not None]
    if len(fouls) < len(by_label[FOUL]):
        outcomes[(FOUL, OUTSIDE_HALF)] += len(by_label[FOUL]) - len(fouls)
    twins: set[int] = set()
    candidates: dict[int, Candidate] = {}
    for foul in fouls:
        assert foul.frame is not None
        fouler, fouled = foul.fields["Fouler"], foul.fields.get("Fouled")
        handball = foul.fields.get("FoulType") == HANDBALL_TYPE
        if fouled is None and not handball:
            outcomes[(FOUL, NO_FOULED_PLAYER)] += 1
            continue
        whistle = whistle_frame(
            ball.alive,
            foul.frame,
            cfg.frames(c.whistle_max_before_s),
            cfg.frames(c.whistle_max_after_s),
        )
        if whistle is not None:
            first, last = whistle - cfg.frames(c.foul_search_before_s), whistle
        else:
            after_s = c.handball.search_after_s if handball else c.tackle_search_after_s
            first = foul.frame - cfg.frames(c.tackle_search_before_s)
            last = foul.frame + cfg.frames(after_s)
        if handball:
            try:
                candidates[foul.event_id] = ball_candidate(
                    track,
                    roster,
                    ball,
                    fouler,
                    first,
                    last,
                    Source.DFL_HANDBALL,
                    cfg,
                    logged_frame=foul.frame,
                    whistle_frame=whistle,
                    events=[foul.source],
                )
            except NoCandidate as reason:
                outcomes[(FOUL, str(reason))] += 1
            else:
                outcomes[(FOUL, HANDBALL_CANDIDATE)] += 1
            continue
        assert fouled is not None  # a foul with no fouled player is a handball, or skipped
        twin = _twin(foul, by_label[TACKLE], twins, cfg.frames(c.foul_tackle_link_s))
        try:
            candidate = event_candidate(
                track,
                roster,
                fouler,
                fouled,
                first,
                last,
                Source.DFL_FOUL,
                cfg,
                logged_frame=foul.frame,
                whistle_frame=whistle,
                events=[foul.source] + ([twin.source] if twin else []),
            )
        except NoCandidate as reason:
            outcomes[(FOUL, str(reason))] += 1
            continue
        outcomes[(FOUL, CANDIDATE)] += 1
        candidates[foul.event_id] = candidate
        if twin is not None:
            twins.add(twin.event_id)
            outcomes[(TACKLE, MERGED_INTO_FOUL)] += 1
    return fouls, candidates, twins


def _twin(foul: _Event, tackles: list[_Event], taken: set[int], link_frames: int) -> _Event | None:
    """The `fouled` TacklingGame logged nearest the foul, within `link_frames`."""
    assert foul.frame is not None
    fouler, fouled = foul.fields["Fouler"], foul.fields["Fouled"]
    twins = [
        t
        for t in tackles
        if t.event_id not in taken
        and t.frame is not None
        and abs(t.frame - foul.frame) <= link_frames
        and t.fields.get("WinnerResult") == FOULED_RESULT
        and (t.fields["Winner"], t.fields["Loser"]) == (fouled, fouler)
    ]
    return min(twins, key=lambda t: abs((t.frame or 0) - (foul.frame or 0)), default=None)


def _tackles(
    track: HalfTrack,
    roster: Roster,
    tackles: list[_Event],
    twins: set[int],
    cfg: Config,
    outcomes: Outcomes,
) -> list[Candidate]:
    c = cfg.candidates
    candidates = []
    for tackle in tackles:
        if tackle.event_id in twins:
            continue
        if tackle.frame is None:
            outcomes[(TACKLE, OUTSIDE_HALF)] += 1
            continue
        try:
            candidate = event_candidate(
                track,
                roster,
                tackle.fields["Winner"],
                tackle.fields["Loser"],
                tackle.frame - cfg.frames(c.tackle_search_before_s),
                tackle.frame + cfg.frames(c.tackle_search_after_s),
                Source.DFL_TACKLE,
                cfg,
                logged_frame=tackle.frame,
                events=[tackle.source],
            )
        except NoCandidate as reason:
            outcomes[(TACKLE, str(reason))] += 1
            continue
        outcomes[(TACKLE, CANDIDATE)] += 1
        candidates.append(candidate)
    return candidates


def _merge_free_kicks(
    by_label: dict[str, list[_Event]],
    alive: npt.ArrayLike,
    fouls: list[_Event],
    candidates: dict[int, Candidate],
    cfg: Config,
    outcomes: Outcomes,
) -> dict[int, Candidate]:
    """Each free kick joins the foul it restarts after; returns the updated foul candidates."""
    link_frames = cfg.frames(cfg.candidates.free_kick_link_before_s)
    merged = dict(candidates)
    for kick in by_label[FREE_KICK]:
        if kick.frame is None:
            outcomes[(FREE_KICK, OUTSIDE_HALF)] += 1
            continue
        decided = _decision_frame(kick, cfg)
        stoppage = dead_spell_start(alive, decided)
        first = (stoppage if stoppage is not None else decided) - link_frames

        def in_span(event: _Event, first: int = first, decided: int = decided) -> bool:
            return event.frame is not None and first <= event.frame <= decided

        before = [f for f in fouls if in_span(f)]
        if before:
            foul = max(before, key=lambda f: (f.frame or 0, f.event_id))
            if foul.event_id in merged:
                target = merged[foul.event_id]
                merged[foul.event_id] = replace(target, events=(*target.events, kick.source))
                outcomes[(FREE_KICK, AFTER_FOUL)] += 1
            else:
                outcomes[(FREE_KICK, AFTER_FOUL_WITHOUT_CANDIDATE)] += 1
        elif any(in_span(o) for o in by_label[OFFSIDE]):
            outcomes[(FREE_KICK, AFTER_OFFSIDE)] += 1
        else:
            outcomes[(FREE_KICK, NOTHING_BEFORE)] += 1
    return merged


def _decision_frame(kick: _Event, cfg: Config) -> int:
    """The frame of a free kick's `DecisionTimestamp`, or its logged frame if it has none."""
    assert kick.frame is not None
    stamp = kick.fields.get("DecisionTimestamp")
    if stamp is None:
        return kick.frame
    offset_s = (datetime.fromisoformat(stamp) - kick.event_time).total_seconds()
    return kick.frame + cfg.frames(offset_s)
