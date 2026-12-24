"""DFL candidates: tackles, fouls with their twins, and free kicks merged into fouls.

One synthetic half serves every test. A (track 2) runs right at 2 m/s and B (track 3) left
at 1 m/s, 0.5 m apart across: they are closest at frame 200. C (track 4) is A's teammate,
standing still far away. The ball is in play to frame 209, dead from 210 (the whistle) to
299, and in play again from 300.
"""

from collections import Counter

import numpy as np
import pytest

from sightline.config import load_config
from sightline.data.tracks import HalfTrack, clean_tracks
from sightline.incidents import dfl
from sightline.incidents.candidates import NEVER_TOGETHER, NOT_OPPONENTS, Roster
from sightline.incidents.model import Candidate, Source, SourceEvent
from support.dfl_events import event, events_table, foul, free_kick, tackle
from support.scenes import OFFICIAL, A, B, track_table

CFG = load_config()
C = 4
N_FRAMES, MEET, WHISTLE, RESTART = 400, 200, 210, 300
PA, PB, PC = "P2", "P3", "P4"  # the scene's person ids for tracks A, B and C


@pytest.fixture(scope="module")
def track() -> HalfTrack:
    t_s = (np.arange(N_FRAMES) - MEET) / CFG.tracking.fps
    a_xy = np.stack([2.0 * t_s, np.zeros(N_FRAMES)], axis=1)
    b_xy = np.stack([-1.0 * t_s, np.full(N_FRAMES, 0.5)], axis=1)
    positions = {OFFICIAL: (0.0, -20.0), A: a_xy, B: b_xy, C: (-30.0, 10.0)}
    table = track_table(positions, {OFFICIAL: "referee"}, range(N_FRAMES), teams={C: "left"})
    return HalfTrack(clean_tracks(table, CFG.tracking)[0])


@pytest.fixture(scope="module")
def roster(track: HalfTrack) -> Roster:
    return Roster.of(track)


ALIVE = np.ones(N_FRAMES, dtype=bool)
ALIVE[WHISTLE:RESTART] = False


def _run(
    track: HalfTrack, roster: Roster, rows: list[dict[str, object]], alive: np.ndarray = ALIVE
) -> tuple[list[Candidate], Counter[tuple[str, str]]]:
    return dfl.dfl_candidates(track, roster, alive, events_table(rows), CFG)


def test_a_tackle_is_found_where_the_players_are_closest(track: HalfTrack, roster: Roster) -> None:
    (candidate,), outcomes = _run(track, roster, [tackle(1, MEET + 30, PA, PB)])
    assert candidate.source is Source.DFL_TACKLE
    assert candidate.incident.t0_frame == MEET
    assert (candidate.incident.player_a, candidate.incident.player_b) == (A, B)  # A won
    assert (candidate.person_a, candidate.person_b) == (PA, PB)
    assert candidate.distance_m == pytest.approx(0.5, abs=1e-5)
    assert candidate.logged_frame == MEET + 30
    assert candidate.whistle_frame is None
    before, after = CFG.candidates.tackle_search_before_s, CFG.candidates.tackle_search_after_s
    assert candidate.search_first_frame == MEET + 30 - CFG.frames(before)
    assert candidate.search_last_frame == MEET + 30 + CFG.frames(after)
    assert candidate.events == (SourceEvent(1, "TacklingGame"),)
    assert outcomes == {("TacklingGame", dfl.CANDIDATE): 1}


def test_the_tackle_winner_is_player_a(track: HalfTrack, roster: Roster) -> None:
    (candidate,), _ = _run(track, roster, [tackle(1, MEET, PB, PA)])
    assert (candidate.incident.player_a, candidate.incident.player_b) == (B, A)


def test_a_tackle_logged_long_after_the_duel_misses_it(track: HalfTrack, roster: Roster) -> None:
    late = MEET + CFG.frames(CFG.candidates.tackle_search_before_s) + 40
    (candidate,), _ = _run(track, roster, [tackle(1, late, PA, PB)])
    assert candidate.incident.t0_frame == candidate.search_first_frame  # the window's edge


@pytest.mark.parametrize(
    ("logged", "why"),
    [
        pytest.param(WHISTLE + 5, "logged while the ball is dead", id="after the whistle"),
        pytest.param(WHISTLE - 5, "logged just before the ball goes dead", id="before"),
    ],
)
def test_a_foul_is_searched_back_from_the_whistle(
    track: HalfTrack, roster: Roster, logged: int, why: str
) -> None:
    (candidate,), outcomes = _run(track, roster, [foul(1, logged, PB, PA)])
    assert candidate.source is Source.DFL_FOUL, why
    assert candidate.whistle_frame == WHISTLE
    assert candidate.search_last_frame == WHISTLE
    assert candidate.search_first_frame == WHISTLE - CFG.frames(CFG.candidates.foul_search_before_s)
    assert candidate.incident.t0_frame == MEET
    assert (candidate.person_a, candidate.person_b) == (PB, PA)  # A fouled B
    assert outcomes == {("Foul", dfl.CANDIDATE): 1}


def test_a_foul_without_a_whistle_is_searched_like_a_tackle(
    track: HalfTrack, roster: Roster
) -> None:
    in_play = np.ones(N_FRAMES, dtype=bool)  # advantage: play never stops
    (candidate,), _ = _run(track, roster, [foul(1, MEET + 20, PB, PA)], alive=in_play)
    assert candidate.whistle_frame is None
    assert candidate.search_first_frame == MEET + 20 - CFG.frames(
        CFG.candidates.tackle_search_before_s
    )
    assert candidate.incident.t0_frame == MEET


def test_a_fouls_twin_tackle_merges_into_it(track: HalfTrack, roster: Roster) -> None:
    rows = [tackle(1, WHISTLE - 2, PA, PB, result="fouled"), foul(2, WHISTLE + 3, PB, PA)]
    (candidate,), outcomes = _run(track, roster, rows)
    assert candidate.source is Source.DFL_FOUL
    assert candidate.events == (SourceEvent(2, "Foul"), SourceEvent(1, "TacklingGame"))
    assert outcomes == {("Foul", dfl.CANDIDATE): 1, ("TacklingGame", dfl.MERGED_INTO_FOUL): 1}


def test_only_a_matching_fouled_tackle_is_a_twin(track: HalfTrack, roster: Roster) -> None:
    rows = [
        tackle(1, WHISTLE - 2, PA, PB),  # not "fouled": a duel of its own
        tackle(2, WHISTLE - 1, PB, PA, result="fouled"),  # the winner should be the fouled
        foul(3, WHISTLE + 3, PB, PA),
    ]
    candidates, outcomes = _run(track, roster, rows)
    assert sorted(c.source for c in candidates) == [Source.DFL_FOUL] + [Source.DFL_TACKLE] * 2
    assert outcomes[("TacklingGame", dfl.MERGED_INTO_FOUL)] == 0


def test_a_handball_is_no_duel(track: HalfTrack, roster: Roster) -> None:
    candidates, outcomes = _run(track, roster, [foul(1, WHISTLE + 3, PB, None)])
    assert candidates == []
    assert outcomes == {("Foul", dfl.NO_FOULED_PLAYER): 1}


def test_a_free_kick_merges_into_the_foul_it_restarts_after(
    track: HalfTrack, roster: Roster
) -> None:
    rows = [foul(1, WHISTLE + 3, PB, PA), free_kick(2, RESTART + 10, decided_frame=WHISTLE + 60)]
    (candidate,), outcomes = _run(track, roster, rows)
    assert candidate.events == (SourceEvent(1, "Foul"), SourceEvent(2, "FreeKick"))
    assert outcomes[("FreeKick", dfl.AFTER_FOUL)] == 1


def test_a_free_kick_after_a_handball_has_nothing_to_join(track: HalfTrack, roster: Roster) -> None:
    rows = [foul(1, WHISTLE + 3, PB, None), free_kick(2, RESTART + 10, decided_frame=WHISTLE + 60)]
    candidates, outcomes = _run(track, roster, rows)
    assert candidates == []
    assert outcomes[("FreeKick", dfl.AFTER_FOUL_WITHOUT_CANDIDATE)] == 1


def test_a_free_kick_ignores_a_foul_from_an_earlier_stoppage(
    track: HalfTrack, roster: Roster
) -> None:
    link = CFG.frames(CFG.candidates.free_kick_link_before_s)
    early = WHISTLE - link - 1  # logged too long before this stoppage began
    rows = [foul(1, early, PB, PA), free_kick(2, RESTART + 10, decided_frame=WHISTLE + 60)]
    _, outcomes = _run(track, roster, rows, alive=ALIVE)
    assert outcomes[("FreeKick", dfl.NOTHING_BEFORE)] == 1


def test_a_free_kick_after_an_offside_makes_no_candidate(track: HalfTrack, roster: Roster) -> None:
    rows = [
        event(1, "Offside", WHISTLE + 2),
        free_kick(2, RESTART + 10, decided_frame=WHISTLE + 60),
    ]
    candidates, outcomes = _run(track, roster, rows)
    assert candidates == []
    assert outcomes == {("FreeKick", dfl.AFTER_OFFSIDE): 1}


def test_a_quick_free_kick_still_finds_its_foul(track: HalfTrack, roster: Roster) -> None:
    # The tracking never marks the ball dead: the free kick is decided with play "on".
    in_play = np.ones(N_FRAMES, dtype=bool)
    rows = [foul(1, MEET + 20, PB, PA), free_kick(2, MEET + 60, decided_frame=MEET + 50)]
    (candidate,), outcomes = _run(track, roster, rows, alive=in_play)
    assert SourceEvent(2, "FreeKick") in candidate.events
    assert outcomes[("FreeKick", dfl.AFTER_FOUL)] == 1


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        pytest.param(tackle(1, MEET, PA, "P99"), NOT_OPPONENTS, id="someone untracked"),
        pytest.param(tackle(1, MEET, PA, PC), NOT_OPPONENTS, id="teammates"),
        pytest.param(tackle(1, MEET, PA, "P1"), NOT_OPPONENTS, id="the referee"),
        pytest.param(tackle(1, N_FRAMES + 500, PA, PB), NEVER_TOGETHER, id="after the half"),
        pytest.param(tackle(1, None, PA, PB), dfl.OUTSIDE_HALF, id="no frame"),
        pytest.param(foul(1, None, PB, PA), dfl.OUTSIDE_HALF, id="a foul with no frame"),
    ],
)
def test_events_that_cant_be_candidates_are_counted(
    track: HalfTrack, roster: Roster, row: dict[str, object], reason: str
) -> None:
    candidates, outcomes = _run(track, roster, [row])
    assert candidates == []
    assert outcomes == {(str(row["label"]), reason): 1}


def test_only_this_halfs_events_count(track: HalfTrack, roster: Roster) -> None:
    other_half = tackle(1, MEET, PA, PB)
    other_half["half"] = 2
    assert _run(track, roster, [other_half]) == ([], Counter())
