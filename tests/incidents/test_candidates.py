"""Candidates: the roster, proximity candidates, and one candidate per incident."""

from dataclasses import replace

import numpy as np
import pytest

from sightline.config import load_config
from sightline.data.tracks import HalfTrack, clean_tracks
from sightline.incidents.candidates import Roster, deduplicate, proximity_candidates
from sightline.incidents.model import Candidate, Incident, Source, SourceEvent
from support.scenes import OFFICIAL, A, B, track_table

CFG = load_config()
C = 4
WINDOW = CFG.frames(CFG.candidates.dedup_s)


def _candidate(
    source: Source,
    t0: int,
    a: int = A,
    b: int = B,
    distance_m: float = 0.5,
    events: tuple[SourceEvent, ...] = (),
    half: int = 1,
) -> Candidate:
    return Candidate(
        incident=Incident("M", half, t0, a, b),
        source=source,
        person_a=f"P{a}",
        person_b=f"P{b}",
        distance_m=distance_m,
        x_m=0.0,
        y_m=0.0,
        zone="x2-y2",
        search_first_frame=t0,
        search_last_frame=t0,
        events=events,
    )


def test_a_candidate_must_lie_in_its_search_window() -> None:
    with pytest.raises(ValueError, match="outside the frames searched"):
        Candidate(
            incident=Incident("M", 1, 100, A, B),
            source=Source.DFL_TACKLE,
            person_a="P2",
            person_b="P3",
            distance_m=0.5,
            x_m=0.0,
            y_m=0.0,
            zone="x2-y2",
            search_first_frame=0,
            search_last_frame=50,
        )


def _handball(t0: int, a: int = A, events: tuple[SourceEvent, ...] = ()) -> Candidate:
    return Candidate(
        incident=Incident("M", 1, t0, a, None, ball_offset_m=(0.2, 0.0)),
        source=Source.DFL_HANDBALL,
        person_a=f"P{a}",
        person_b=None,
        distance_m=0.2,
        x_m=0.0,
        y_m=0.0,
        zone="x2-y2",
        search_first_frame=t0,
        search_last_frame=t0,
        ball_z_m=1.2,
        events=events,
    )


def test_a_ball_candidate_names_no_player_b() -> None:
    with pytest.raises(ValueError, match="ball"):
        replace(_handball(100), person_b="P3")
    with pytest.raises(ValueError, match="ball"):
        replace(_candidate(Source.DFL_FOUL, 100), person_b=None)


def test_sources_are_ranked_fouls_first() -> None:
    ranked = (Source.DFL_FOUL, Source.DFL_HANDBALL, Source.DFL_TACKLE, Source.PROXIMITY)
    assert [s.priority for s in ranked] == [0, 1, 2, 3]


def test_duplicates_keep_the_most_trusted_source() -> None:
    foul = _candidate(Source.DFL_FOUL, 100, b=A, a=B, events=(SourceEvent(1, "Foul"),))
    tackle = _candidate(Source.DFL_TACKLE, 100 + WINDOW, events=(SourceEvent(2, "TacklingGame"),))
    near = _candidate(Source.PROXIMITY, 100 - WINDOW)
    kept, merges = deduplicate([near, tackle, foul], WINDOW)
    assert len(kept) == 1
    (winner,) = kept
    assert winner.source is Source.DFL_FOUL
    assert (winner.incident.t0_frame, winner.incident.player_a) == (100, B)  # its own t0 and A
    assert winner.events == (SourceEvent(1, "Foul"), SourceEvent(2, "TacklingGame"))
    assert merges == {
        (Source.DFL_FOUL, Source.DFL_TACKLE): 1,
        (Source.DFL_FOUL, Source.PROXIMITY): 1,
    }


def test_between_equals_the_closer_approach_wins() -> None:
    far = _candidate(Source.PROXIMITY, 100, distance_m=0.9)
    close = _candidate(Source.PROXIMITY, 110, distance_m=0.2)
    (kept,), _ = deduplicate([far, close], WINDOW)
    assert kept.incident.t0_frame == 110


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(_candidate(Source.DFL_TACKLE, 100 + WINDOW + 1), id="too far apart in time"),
        pytest.param(_candidate(Source.DFL_TACKLE, 100, a=A, b=C), id="another pair"),
        pytest.param(_candidate(Source.DFL_TACKLE, 100, half=2), id="the other half"),
    ],
)
def test_different_duels_are_kept(other: Candidate) -> None:
    kept, merges = deduplicate([_candidate(Source.DFL_FOUL, 100), other], WINDOW)
    assert len(kept) == 2
    assert not merges


def test_a_handball_is_never_a_duplicate_of_a_duel() -> None:
    duel = _candidate(Source.PROXIMITY, 100)
    kept, merges = deduplicate([duel, _handball(100)], WINDOW)
    assert sorted(c.source for c in kept) == [Source.DFL_HANDBALL, Source.PROXIMITY]
    assert not merges


def test_the_same_handball_twice_is_one() -> None:
    first, second = _handball(100, events=(SourceEvent(1, "Foul"),)), _handball(100 + WINDOW)
    (kept,), merges = deduplicate([second, first], WINDOW)
    assert kept == first
    assert merges == {(Source.DFL_HANDBALL, Source.DFL_HANDBALL): 1}


def test_survivors_come_in_time_order() -> None:
    pool = [_candidate(Source.PROXIMITY, t) for t in (900, 100, 500)]
    pool.append(_candidate(Source.DFL_FOUL, 300))
    kept, _ = deduplicate(pool, WINDOW)
    assert [c.incident.t0_frame for c in kept] == [100, 300, 500, 900]


def _head_on_half() -> HalfTrack:
    n, meet = 200, 100
    t_s = (np.arange(n) - meet) / CFG.tracking.fps
    a_xy = np.stack([2.0 * t_s, np.zeros(n)], axis=1)
    b_xy = np.stack([-1.0 * t_s, np.full(n, 0.5)], axis=1)
    positions = {OFFICIAL: (0.0, -20.0), A: a_xy, B: b_xy}
    table = track_table(positions, {OFFICIAL: "referee"}, range(n))
    return HalfTrack(clean_tracks(table, CFG.tracking)[0])


def test_roster_names_the_players_only() -> None:
    roster = Roster.of(_head_on_half())
    assert roster.track_of == {"P2": A, "P3": B}
    assert roster.person_of == {A: "P2", B: "P3"}
    assert roster.team_of == {A: "left", B: "right"}


def test_proximity_candidates_carry_their_encounter() -> None:
    track = _head_on_half()
    (candidate,) = proximity_candidates(track, Roster.of(track), None, CFG)
    assert candidate.source is Source.PROXIMITY
    assert candidate.incident.t0_frame == 100
    assert (candidate.person_a, candidate.person_b) == ("P2", "P3")
    assert candidate.closing_speed_mps is not None
    assert candidate.closing_speed_mps > 2.0
    assert candidate.logged_frame is None
    assert candidate.events == ()
    assert candidate.zone == "x2-y2"
    assert candidate.search_first_frame < 100 < candidate.search_last_frame
