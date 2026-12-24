"""Candidates: building them from the tracking, the proximity source, and de-duplication.

Every duel source ends the same way: two opposing players, a window of frames, and their
closest approach in it as the contact frame t0 (`make_candidate`). A handball is one player
and the ball instead, with t0 where the ball passes closest to the player
(`ball_candidate`). The dataset-specific event sources live beside this module
(`incidents.dfl`); proximity needs only the tracking (`proximity_candidates`). The same
duel often comes from several sources, so `deduplicate` keeps one candidate per pair of
players within `candidates.dedup_s`.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy.typing as npt
import polars as pl

from sightline.config import Config
from sightline.data.tracks import OFFICIAL_ROLES, HalfTrack
from sightline.incidents.model import Candidate, Incident, Source, SourceEvent
from sightline.incidents.ranking import pitch_zone
from sightline.incidents.search import (
    Approach,
    Ball,
    ball_approach,
    closest_approach,
    proximity_encounters,
)


@dataclass(frozen=True)
class Roster:
    """The players (goalkeepers included) tracked in one half: who is who, on which side."""

    track_of: dict[str, int]  # person_id -> track_id
    person_of: dict[int, str]  # track_id -> person_id
    team_of: dict[int, str]  # track_id -> "left" or "right"

    @classmethod
    def of(cls, track: HalfTrack) -> "Roster":
        people = (
            track.table.filter(pl.col("team").is_not_null() & ~pl.col("role").is_in(OFFICIAL_ROLES))
            .select("track_id", "person_id", pl.col("team").cast(pl.String))
            .unique()
            .sort("track_id")
        )
        if people["track_id"].n_unique() != people.height:
            raise ValueError(
                f"{track.match_id} half {track.half}: a track changes person or team mid-half"
            )
        if people["person_id"].n_unique() != people.height:
            raise ValueError(f"{track.match_id} half {track.half}: a person has several tracks")
        rows = list(people.iter_rows())
        return cls(
            track_of={person: track_id for track_id, person, _ in rows},
            person_of={track_id: person for track_id, person, _ in rows},
            team_of={track_id: team for track_id, _, team in rows},
        )


class NoCandidate(Exception):
    """Why an event couldn't become a candidate; the message is the reason, for the report."""


NOT_OPPONENTS = "its players aren't two opponents tracked in the half"
NEVER_TOGETHER = "its players are never tracked together in the window"
NOT_TRACKED = "its player isn't tracked in the half"
NO_BALL_IN_REACH = "the ball is never in play at hand height with its player tracked in the window"


def event_candidate(
    track: HalfTrack,
    roster: Roster,
    person_a: str,
    person_b: str,
    first: int,
    last: int,
    source: Source,
    cfg: Config,
    *,
    logged_frame: int | None = None,
    whistle_frame: int | None = None,
    events: Iterable[SourceEvent] = (),
) -> Candidate:
    """A candidate for two people named by an event, with t0 their closest approach.

    Searches frames `first` to `last`. Raises `NoCandidate` if the two aren't opposing
    players in the half, or are never tracked together in the window.
    """
    a, b = roster.track_of.get(person_a), roster.track_of.get(person_b)
    if a is None or b is None or roster.team_of[a] == roster.team_of[b]:
        raise NoCandidate(NOT_OPPONENTS)
    approach = closest_approach(track, a, b, first, last)
    if approach is None:
        raise NoCandidate(NEVER_TOGETHER)
    return make_candidate(
        track,
        approach,
        a,
        b,
        source,
        roster,
        cfg,
        logged_frame=logged_frame,
        whistle_frame=whistle_frame,
        events=tuple(events),
    )


def make_candidate(
    track: HalfTrack,
    approach: Approach,
    track_a: int,
    track_b: int,
    source: Source,
    roster: Roster,
    cfg: Config,
    *,
    logged_frame: int | None = None,
    whistle_frame: int | None = None,
    closing_speed_mps: float | None = None,
    events: tuple[SourceEvent, ...] = (),
) -> Candidate:
    """A candidate whose contact frame is `approach.frame`."""
    return Candidate(
        incident=Incident(track.match_id, track.half, approach.frame, track_a, track_b),
        source=source,
        person_a=roster.person_of[track_a],
        person_b=roster.person_of[track_b],
        distance_m=approach.distance_m,
        x_m=approach.x_m,
        y_m=approach.y_m,
        zone=pitch_zone(approach.x_m, approach.y_m, cfg.pitch, cfg.candidates.ranking),
        search_first_frame=approach.first_frame,
        search_last_frame=approach.last_frame,
        logged_frame=logged_frame,
        whistle_frame=whistle_frame,
        closing_speed_mps=closing_speed_mps,
        events=events,
    )


def ball_candidate(
    track: HalfTrack,
    roster: Roster,
    ball: Ball,
    person_a: str,
    first: int,
    last: int,
    source: Source,
    cfg: Config,
    *,
    logged_frame: int | None = None,
    whistle_frame: int | None = None,
    events: Iterable[SourceEvent] = (),
) -> Candidate:
    """A candidate for a player against the ball, with t0 where the ball passes closest.

    Searches frames `first` to `last` for the ball in play and at least
    `candidates.handball.min_ball_height_m` up. Raises `NoCandidate` if the person isn't a
    player tracked in the half, or no frame in the window counts.
    """
    a = roster.track_of.get(person_a)
    if a is None:
        raise NoCandidate(NOT_TRACKED)
    found = ball_approach(track, ball, a, first, last, cfg.candidates.handball.min_ball_height_m)
    if found is None:
        raise NoCandidate(NO_BALL_IN_REACH)
    approach = found.approach
    return Candidate(
        incident=Incident(track.match_id, track.half, approach.frame, a, None, found.offset_m),
        source=source,
        person_a=person_a,
        person_b=None,
        distance_m=approach.distance_m,
        x_m=approach.x_m,
        y_m=approach.y_m,
        zone=pitch_zone(approach.x_m, approach.y_m, cfg.pitch, cfg.candidates.ranking),
        search_first_frame=approach.first_frame,
        search_last_frame=approach.last_frame,
        logged_frame=logged_frame,
        whistle_frame=whistle_frame,
        ball_z_m=found.z_m,
        events=tuple(events),
    )


def proximity_candidates(
    track: HalfTrack, roster: Roster, alive: npt.ArrayLike | None, cfg: Config
) -> list[Candidate]:
    """One candidate per proximity encounter in the half (`search.proximity_encounters`)."""
    return [
        make_candidate(
            track,
            e.approach,
            e.track_a,
            e.track_b,
            Source.PROXIMITY,
            roster,
            cfg,
            closing_speed_mps=e.closing_speed_mps,
        )
        for e in proximity_encounters(track, cfg.candidates.proximity, alive)
    ]


def deduplicate(
    candidates: Sequence[Candidate], window_frames: int
) -> tuple[list[Candidate], Counter[tuple[Source, Source]]]:
    """One candidate per incident: the same pair with t0s at most `window_frames` apart.

    A pair is two players, or a player and the ball. Of a group of duplicates the most
    trusted source wins (fouls, handballs, tackles, then proximity); between equals, the
    one whose players come closest, then the earlier. The winner keeps its own t0, A and
    B, and gains the others' source events. Returns the survivors in match, half and t0
    order, and how many of each (winner's source, merged source) were merged.
    """
    ranked = sorted(
        candidates, key=lambda c: (c.source.priority, c.distance_m, c.incident.t0_frame)
    )
    kept: list[Candidate] = []
    by_pair: dict[tuple[str, int, frozenset[int | None]], list[int]] = defaultdict(list)
    merges: Counter[tuple[Source, Source]] = Counter()
    for candidate in ranked:
        t0 = candidate.incident.t0_frame
        key = (candidate.incident.match_id, candidate.incident.half, candidate.pair)
        same = [i for i in by_pair[key] if abs(kept[i].incident.t0_frame - t0) <= window_frames]
        if not same:
            by_pair[key].append(len(kept))
            kept.append(candidate)
            continue
        winner = kept[same[0]]
        extra = tuple(e for e in candidate.events if e not in winner.events)
        kept[same[0]] = replace(winner, events=winner.events + extra)
        merges[(winner.source, candidate.source)] += 1
    return sorted(kept, key=chronological), merges


def chronological(candidate: Candidate) -> tuple[str, int, int, int, int, int]:
    """Chronological order: match, half, t0, then source and players to break ties."""
    i = candidate.incident
    b = -1 if i.player_b is None else i.player_b  # the ball sorts before any track
    return (i.match_id, i.half, i.t0_frame, candidate.source.priority, i.player_a, b)
