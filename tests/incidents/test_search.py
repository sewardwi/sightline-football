"""Finding contact in the tracking: closest approach, the whistle, and proximity encounters.

Written before `sightline.incidents.search`, like the geometry tests: hand-built scenes with
known answers.
"""

import numpy as np
import numpy.typing as npt
import pytest

from sightline.config import ProximityConfig, load_config
from sightline.data.tracks import HalfTrack, clean_tracks
from sightline.incidents.search import (
    Ball,
    ball_approach,
    closest_approach,
    dead_ball_starts,
    dead_spell_start,
    proximity_encounters,
    whistle_frame,
)
from support.scenes import OFFICIAL, A, B, track_table

CFG = load_config()
PROXIMITY = ProximityConfig(radius_m=1.0, closing_speed_mps=2.0, ball_in_play_only=True)
C = 4  # a third player's track id


def _moving_half(
    positions: dict[int, npt.ArrayLike],
    n_frames: int,
    roles: dict[int, str] | None = None,
    teams: dict[int, str] | None = None,
    absent: dict[int, list[int]] | None = None,
) -> HalfTrack:
    """A half built from per-frame positions, cleaned so it carries velocities."""
    table = track_table(positions, roles or {}, range(n_frames), absent=absent, teams=teams)
    cleaned, _ = clean_tracks(table, CFG.tracking)
    return HalfTrack(cleaned)


def _line(start_x: float, speed_mps: float, y: float, n_frames: int) -> npt.NDArray[np.float64]:
    """(F, 2) positions moving along x at a constant speed."""
    t_s = np.arange(n_frames) / CFG.tracking.fps
    return np.stack([start_x + speed_mps * t_s, np.full(n_frames, y)], axis=1)


# Closest approach -------------------------------------------------------------------------


def _passing(n_frames: int = 50) -> HalfTrack:
    """A runs right and B left, 0.3 m apart across; they pass at frame 25."""
    a_xy = np.stack([-5.0 + 0.2 * np.arange(n_frames), np.zeros(n_frames)], axis=1)
    b_xy = np.stack([5.0 - 0.2 * np.arange(n_frames), np.full(n_frames, 0.3)], axis=1)
    return _moving_half({A: a_xy, B: b_xy}, n_frames)


def test_closest_approach_finds_the_passing_frame() -> None:
    approach = closest_approach(_passing(), A, B, 0, 49)
    assert approach is not None
    assert approach.frame == 25
    assert approach.distance_m == pytest.approx(0.3, abs=1e-5)
    assert (approach.x_m, approach.y_m) == pytest.approx((0.0, 0.15), abs=1e-5)
    assert (approach.first_frame, approach.last_frame) == (0, 49)


def test_closest_approach_stays_inside_the_window() -> None:
    approach = closest_approach(_passing(), A, B, 30, 49)
    assert approach is not None
    assert approach.frame == 30  # the window's edge: the pair is separating all through it


def test_closest_approach_is_symmetric_in_a_and_b() -> None:
    forward = closest_approach(_passing(), A, B, 0, 49)
    backward = closest_approach(_passing(), B, A, 0, 49)
    assert forward is not None
    assert backward is not None
    assert (forward.frame, forward.distance_m) == (backward.frame, backward.distance_m)


def test_closest_approach_skips_frames_without_both_players() -> None:
    n = 50
    a_xy = np.stack([-5.0 + 0.2 * np.arange(n), np.zeros(n)], axis=1)
    b_xy = np.stack([5.0 - 0.2 * np.arange(n), np.full(n, 0.3)], axis=1)
    table = track_table({A: a_xy, B: b_xy}, {}, range(n), absent={B: [25]})
    approach = closest_approach(HalfTrack(table), A, B, 0, 49)
    assert approach is not None
    assert approach.frame == 24  # frames 24 and 26 tie at 0.5 m; the earlier wins
    assert approach.distance_m == pytest.approx(0.5, abs=1e-5)


def test_closest_approach_without_both_players_is_none() -> None:
    table = track_table({A: (0.0, 0.0), B: (1.0, 0.0)}, {}, range(20), absent={B: range(10, 20)})
    track = HalfTrack(table)
    assert closest_approach(track, A, B, 10, 19) is None
    assert closest_approach(track, A, B, 100, 200) is None


def test_closest_approach_clips_a_window_that_starts_before_the_half() -> None:
    approach = closest_approach(_passing(), A, B, -100, 10)
    assert approach is not None
    assert (approach.first_frame, approach.frame) == (0, 10)


# The ball's closest pass (a handball) -----------------------------------------------------

HAND_M = 0.5  # the lowest ball height these tests count


def _standing_a(n_frames: int = 50, absent: dict[int, list[int]] | None = None) -> HalfTrack:
    return HalfTrack(track_table({A: (0.0, 0.0)}, {}, range(n_frames), absent=absent))


def _flying_ball(
    n_frames: int = 50, z_m: npt.ArrayLike = 1.2, alive: npt.ArrayLike | None = None
) -> Ball:
    """The ball flies right along y = 0.2 m, over (0, 0.2) at frame 25: 0.2 m from A."""
    xyz = np.stack(
        [
            -5.0 + 0.2 * np.arange(n_frames),
            np.full(n_frames, 0.2),
            np.broadcast_to(np.asarray(z_m, dtype=np.float64), n_frames),
        ],
        axis=1,
    )
    return Ball(xyz, np.ones(n_frames, dtype=bool) if alive is None else np.asarray(alive))


def test_ball_approach_finds_the_ball_passing_the_player() -> None:
    found = ball_approach(_standing_a(), _flying_ball(), A, 0, 49, HAND_M)
    assert found is not None
    assert found.approach.frame == 25
    assert found.approach.distance_m == pytest.approx(0.2, abs=1e-5)
    assert (found.approach.x_m, found.approach.y_m) == pytest.approx((0.0, 0.1), abs=1e-5)
    assert found.offset_m == pytest.approx((0.0, 0.2), abs=1e-5)  # from A to the ball
    assert found.z_m == pytest.approx(1.2)
    assert (found.approach.first_frame, found.approach.last_frame) == (0, 49)


def test_ball_approach_skips_the_ball_below_hand_height() -> None:
    z_m = np.full(50, 1.2)
    z_m[22:30] = 0.1  # rolling past A's feet
    found = ball_approach(_standing_a(), _flying_ball(z_m=z_m), A, 0, 49, HAND_M)
    assert found is not None
    assert found.approach.frame == 21  # 0.8 m before A, against 1.0 m after at frame 30


def test_ball_approach_skips_a_dead_ball() -> None:
    alive = np.ones(50, dtype=bool)
    alive[24:28] = False
    found = ball_approach(_standing_a(), _flying_ball(alive=alive), A, 0, 49, HAND_M)
    assert found is not None
    assert found.approach.frame == 23


def test_ball_approach_skips_frames_without_the_player_or_the_ball() -> None:
    ball = _flying_ball()
    xyz = ball.xyz_m.copy()
    xyz[25] = np.nan
    found = ball_approach(_standing_a(absent={A: [24]}), Ball(xyz, ball.alive), A, 0, 49, HAND_M)
    assert found is not None
    assert found.approach.frame == 26


def test_ball_approach_stays_inside_the_window() -> None:
    track, ball = _standing_a(), _flying_ball()
    inside = ball_approach(track, ball, A, 30, 49, HAND_M)
    assert inside is not None
    assert inside.approach.frame == 30
    clipped = ball_approach(track, ball, A, -100, 10, HAND_M)
    assert clipped is not None
    assert (clipped.approach.first_frame, clipped.approach.frame) == (0, 10)
    longer = ball_approach(_standing_a(60), ball, A, 0, 59, HAND_M)  # past the ball's frames
    assert longer is not None
    assert longer.approach.frame == 25


@pytest.mark.parametrize(
    ("ball", "first", "last"),
    [
        pytest.param(_flying_ball(z_m=0.1), 0, 49, id="always on the ground"),
        pytest.param(_flying_ball(alive=np.zeros(50, dtype=bool)), 0, 49, id="always dead"),
        pytest.param(_flying_ball(), 100, 200, id="after the half"),
    ],
)
def test_no_ball_approach(ball: Ball, first: int, last: int) -> None:
    assert ball_approach(_standing_a(), ball, A, first, last, HAND_M) is None


def test_a_ball_needs_a_position_and_status_for_every_frame() -> None:
    with pytest.raises(ValueError, match="frames"):
        Ball(np.zeros((10, 3)), np.ones(9, dtype=bool))
    with pytest.raises(ValueError, match="x_m, y_m, z_m"):
        Ball(np.zeros((10, 2)), np.ones(10, dtype=bool))


# The whistle ------------------------------------------------------------------------------

# In play for frames 0-9, dead 10-14, in play 15-24, dead 25-29.
ALIVE = np.array([True] * 10 + [False] * 5 + [True] * 10 + [False] * 5)


def test_dead_ball_starts_are_the_frames_the_ball_goes_dead() -> None:
    assert dead_ball_starts(ALIVE).tolist() == [10, 25]
    assert dead_ball_starts(np.array([False] * 5 + [True] * 5)).tolist() == []


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        pytest.param(12, 10, id="logged while dead: the start of that dead spell"),
        pytest.param(10, 10, id="logged on the whistle"),
        pytest.param(8, None, id="logged in play"),
        pytest.param(27, 25, id="a later dead spell"),
        pytest.param(30, None, id="after the last frame"),
        pytest.param(-1, None, id="before the first frame"),
    ],
)
def test_dead_spell_start(frame: int, expected: int | None) -> None:
    assert dead_spell_start(ALIVE, frame) == expected


def test_a_dead_spell_from_the_first_frame_has_no_whistle() -> None:
    assert dead_spell_start(np.array([False] * 5 + [True] * 5), 2) is None


@pytest.mark.parametrize(
    ("frame", "max_before", "max_after", "expected"),
    [
        pytest.param(12, 10, 10, 10, id="dead at the log: back to the whistle"),
        pytest.param(14, 3, 10, None, id="the whistle too long before the log"),
        pytest.param(14, 4, 10, 10, id="the whistle just in reach before"),
        pytest.param(8, 10, 2, 10, id="in play at the log: the next whistle"),
        pytest.param(8, 10, 1, None, id="the next whistle too long after the log"),
        pytest.param(20, 10, 5, 25, id="in play, the later whistle"),
        pytest.param(20, 10, 4, None, id="advantage: play goes on too long"),
        pytest.param(31, 10, 10, None, id="outside the half"),
    ],
)
def test_whistle_frame(frame: int, max_before: int, max_after: int, expected: int | None) -> None:
    assert whistle_frame(ALIVE, frame, max_before, max_after) == expected


# Proximity encounters ---------------------------------------------------------------------

N = 200  # frames in the head-on scenes


def _head_on(
    a_speed_mps: float = 2.0,
    b_speed_mps: float = 1.0,
    teams: dict[int, str] | None = None,
    roles: dict[int, str] | None = None,
) -> HalfTrack:
    """A and B run at each other along x, 0.5 m apart across, and pass at frame 100."""
    meet_s = 100 / CFG.tracking.fps
    a_xy = _line(-a_speed_mps * meet_s, a_speed_mps, 0.0, N)
    b_xy = _line(b_speed_mps * meet_s, -b_speed_mps, 0.5, N)
    return _moving_half({A: a_xy, B: b_xy}, N, roles=roles, teams=teams)


def test_two_opponents_running_at_each_other_meet_once() -> None:
    (encounter,) = proximity_encounters(_head_on(), PROXIMITY, alive=None)
    assert (encounter.track_a, encounter.track_b) == (A, B)  # A closes faster
    assert encounter.approach.frame == 100
    assert encounter.approach.distance_m == pytest.approx(0.5, abs=1e-5)
    # Inside 1 m the pair closes at 3 m/s times the share of their gap along x: 2.6 m/s at most.
    assert encounter.closing_speed_mps == pytest.approx(3.0 * np.sqrt(0.75) / 1.0, abs=0.1)
    first, last = encounter.approach.first_frame, encounter.approach.last_frame
    assert first < 100 < last
    assert last - first + 1 == pytest.approx(2 * np.sqrt(0.75) / 3.0 * CFG.tracking.fps, abs=1)


def test_the_faster_closer_is_player_a() -> None:
    (encounter,) = proximity_encounters(_head_on(1.0, 2.0), PROXIMITY, alive=None)
    assert (encounter.track_a, encounter.track_b) == (B, A)


def test_teammates_never_meet() -> None:
    track = _head_on(teams={A: "left", B: "left"})
    assert proximity_encounters(track, PROXIMITY, alive=None) == []


def test_a_slow_approach_is_not_an_encounter() -> None:
    track = _head_on(0.75, 0.75)  # at most 1.3 m/s closing inside 1 m
    assert proximity_encounters(track, PROXIMITY, alive=None) == []


def test_closing_speed_threshold_comes_from_config() -> None:
    track = _head_on(0.75, 0.75)
    slower = PROXIMITY.model_copy(update={"closing_speed_mps": 1.0})
    assert len(proximity_encounters(track, slower, alive=None)) == 1


def test_an_official_is_never_in_an_encounter() -> None:
    track = _head_on(roles={B: "referee"})
    assert proximity_encounters(track, PROXIMITY, alive=None) == []


def test_two_players_standing_close_are_not_an_encounter() -> None:
    table = track_table({A: (0.0, 0.0), B: (0.5, 0.0), OFFICIAL: (0.0, -20.0)}, {}, range(50))
    track = HalfTrack(clean_tracks(table, CFG.tracking)[0])
    assert proximity_encounters(track, PROXIMITY, alive=None) == []


def test_only_while_the_ball_is_in_play() -> None:
    track = _head_on()
    dead = np.ones(N, dtype=bool)
    dead[80:120] = False
    assert proximity_encounters(track, PROXIMITY, alive=dead) == []
    assert len(proximity_encounters(track, PROXIMITY, alive=np.ones(N, dtype=bool))) == 1
    anytime = PROXIMITY.model_copy(update={"ball_in_play_only": False})
    assert len(proximity_encounters(track, anytime, alive=dead)) == 1


def test_each_opposing_pair_is_checked() -> None:
    # A (2 m/s) and B (1 m/s) meet at frame 100. C, A's teammate, overtakes B from behind at
    # 4 m/s, 0.4 m across from it, at frame 60, and passes A at frame 80.
    a_xy = _line(-8.0, 2.0, 0.0, N)
    b_xy = _line(4.0, -1.0, 0.5, N)
    c_xy = _line(11.2, -4.0, 0.9, N)
    teams = {A: "left", B: "right", C: "left"}
    track = _moving_half({A: a_xy, B: b_xy, C: c_xy}, N, teams=teams)
    encounters = proximity_encounters(track, PROXIMITY, alive=None)
    assert [(e.pair, e.approach.frame) for e in encounters] == [
        (frozenset((B, C)), 60),
        (frozenset((A, B)), 100),
    ]
    assert (encounters[0].track_a, encounters[0].track_b) == (C, B)  # C closes, B runs away


def test_no_players_means_no_encounters() -> None:
    far_apart = track_table({A: (-30.0, 0.0), B: (30.0, 0.0)}, {}, range(10))
    track = HalfTrack(clean_tracks(far_apart, CFG.tracking)[0])
    assert proximity_encounters(track, PROXIMITY, alive=np.ones(10, dtype=bool)) == []
    officials_only = track_table({OFFICIAL: (0.0, 0.0)}, {OFFICIAL: "referee"}, range(10))
    assert proximity_encounters(HalfTrack(officials_only), PROXIMITY, alive=None) == []
