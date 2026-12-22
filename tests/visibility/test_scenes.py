"""The roadmap's synthetic scenes, each with a known answer.

Pitch coordinates in metres; A at (-0.4, 0) and B at (0.4, 0) unless stated, and the
referee at (0, -15), side-on to the duel. Each scene is checked twice: one frame through
`visible_points`, against brute force, and the whole engine on a half where nobody moves,
which must give the same answer in every frame of the window.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from sightline.config import load_config
from sightline.visibility.contact import contact_points
from sightline.visibility.engine import visibility_series, visible_points
from support.scenes import OFFICIAL, as_float32, brute_force_visible, static_half

CFG = load_config()
RADIUS_M, HEIGHT_M = CFG.body.radius_m, CFG.body.height_m
A_XY, B_XY = (-0.4, 0.0), (0.4, 0.0)
SIDE_ON = (0.0, -15.0)
N_POINTS = CFG.contact.n_points


def _frame(
    official_xy: Sequence[float],
    a_xy: Sequence[float] = A_XY,
    b_xy: Sequence[float] = B_XY,
    others_xy: Sequence[Sequence[float]] = (),
    other_heights_m: Sequence[float] | None = None,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """One frame: (visible, brute-force visible, contact points)."""
    a, b = as_float32(a_xy), as_float32(b_xy)
    centres = np.vstack([a, b, *(as_float32(xy) for xy in others_xy)])
    heights = np.full(len(centres), HEIGHT_M)
    if other_heights_m is not None:
        heights[2:] = other_heights_m
    radii = np.full(len(centres), RADIUS_M)
    eye = np.array([*as_float32(official_xy), CFG.official.eye_height_m])
    points = contact_points(a, b, CFG.contact)
    visible = visible_points(eye, points, centres, radii, heights)
    assert visible.shape == (N_POINTS,)
    return visible, brute_force_visible(eye, points, centres, radii, heights), points


def _engine(
    official_xy: Sequence[float],
    a_xy: Sequence[float] = A_XY,
    b_xy: Sequence[float] = B_XY,
    others_xy: Sequence[Sequence[float]] = (),
) -> npt.NDArray[np.bool_]:
    """Visible points from the whole engine, checking every frame of the window agrees."""
    track, incident = static_half(official_xy, a_xy, b_xy, others_xy)
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert not series.missing.any()
    assert (series.visible == series.visible[-1]).all()
    return series.visible[-1]


def test_clear_side_on_view() -> None:
    visible, brute, _ = _frame(SIDE_ON)
    assert visible.all()
    np.testing.assert_array_equal(visible, brute)
    np.testing.assert_array_equal(_engine(SIDE_ON), visible)


WALL = [(x, -5.0) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)]


def test_wall() -> None:
    visible, brute, _ = _frame(SIDE_ON, others_xy=WALL)
    assert not visible.any()
    np.testing.assert_array_equal(visible, brute)
    np.testing.assert_array_equal(_engine(SIDE_ON, others_xy=WALL), visible)


def test_behind_the_play() -> None:
    behind_a = (-12.0, 0.0)
    visible, brute, _ = _frame(behind_a)
    assert visible.mean() <= 0.2
    np.testing.assert_array_equal(visible, brute)
    np.testing.assert_array_equal(_engine(behind_a), visible)


def test_partial_block() -> None:
    """A blocker beside the patch hides only the points on the left of A -> B.

    Side-on, the patch is edge-on to the referee, so its offsets lie along the sight
    lines: the left-hand points (positive offsets, +y) are the far ones. The blocker's
    footprint holds the near points, which it may not block, and the far points' sight
    lines pass through it.
    """
    blocker = [(0.2, -0.15)]
    visible, brute, points = _frame(SIDE_ON, others_xy=blocker)
    assert 0 < visible.mean() < 1
    np.testing.assert_array_equal(visible, brute)
    np.testing.assert_array_equal(visible, points[:, 1] < 0.1)  # left-hand points hidden
    np.testing.assert_array_equal(_engine(SIDE_ON, others_xy=blocker), visible)


def test_low_blocker() -> None:
    visible, brute, points = _frame(SIDE_ON, others_xy=[(0.0, -5.0)], other_heights_m=[1.0])
    heights = points[:, 2]
    assert not visible[heights == heights.min()].any()
    assert visible[heights == heights.max()].all()
    np.testing.assert_array_equal(visible, brute)


def test_target_inside_a_body() -> None:
    a_xy, b_xy = (-0.2, 0.0), (0.2, 0.0)
    visible, brute, points = _frame(SIDE_ON, a_xy, b_xy)
    inside_a_or_b = (np.hypot(points[:, 0] + 0.2, points[:, 1]) <= RADIUS_M) | (
        np.hypot(points[:, 0] - 0.2, points[:, 1]) <= RADIUS_M
    )
    assert inside_a_or_b.any()
    assert visible[inside_a_or_b].all()  # A and B never block points inside them
    np.testing.assert_array_equal(visible, brute)
    np.testing.assert_array_equal(_engine(SIDE_ON, a_xy, b_xy), visible)


def test_missing_official() -> None:
    """Frames without the referee are reported missing and left out of V, not scored 0."""
    gone = set(range(60, 70))
    track, incident = static_half(SIDE_ON, A_XY, B_XY, n_frames=100, absent={OFFICIAL: gone})
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert series.frames.tolist() == list(range(50, 100))
    assert set(series.frames[series.missing].tolist()) == gone
    assert np.isnan(series.v[series.missing]).all()
    assert (series.v[~series.missing] == 1.0).all()
    assert series.v_mean == 1.0
    assert not series.visible[series.missing].any()


@pytest.mark.parametrize("who", ["A", "B"])
def test_missing_player(who: str) -> None:
    track_id = 2 if who == "A" else 3
    track, incident = static_half(SIDE_ON, A_XY, B_XY, absent={track_id: {0, 49}})
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert series.missing.tolist() == [True] + [False] * 48 + [True]
    assert np.isnan(series.v[[0, -1]]).all()
    assert np.isnan(series.distance_m[[0, -1]]).all()


@pytest.mark.parametrize(
    ("player_xy", "expected_v"),
    [
        pytest.param((0.0, -14.85), 0.0, id="in front"),
        pytest.param((0.0, -15.15), 1.0, id="behind"),
        pytest.param((0.2, -14.9), 0.0, id="beside and a little in front"),
        pytest.param((0.2, -15.1), 1.0, id="beside and a little behind"),
    ],
)
def test_official_inside_a_body(player_xy: tuple[float, float], expected_v: float) -> None:
    """A player overlapping the referee blocks only the sight lines heading to its side.

    The referee's eye is inside the player's footprint, so the player counts only as the
    half of it beyond the plane through the eye, square to the line to its centre.
    """
    visible, brute, _ = _frame(SIDE_ON, others_xy=[player_xy])
    assert visible.mean() == expected_v
    np.testing.assert_array_equal(visible, brute)
    np.testing.assert_array_equal(_engine(SIDE_ON, others_xy=[player_xy]), visible)


@pytest.mark.parametrize("side", [1.0, -1.0], ids=["in front", "behind"])
def test_a_body_crossing_the_officials_rim_changes_nothing(side: float) -> None:
    """Just outside the eye a body blocks the half-plane on its side; just inside, the same."""
    distances_m = (0.25, 0.29, 0.31, 0.35)
    results = [_frame(SIDE_ON, others_xy=[(0.0, -15.0 + side * d)])[0] for d in distances_m]
    assert results[0].mean() == (0.0 if side > 0 else 1.0)
    for visible in results[1:]:
        np.testing.assert_array_equal(visible, results[0])


def test_a_body_centred_on_the_official_never_blocks() -> None:
    """With no direction from the eye to the body's centre, there is no side to block."""
    visible, brute, _ = _frame(SIDE_ON, others_xy=[SIDE_ON])
    assert visible.all()
    np.testing.assert_array_equal(visible, brute)
