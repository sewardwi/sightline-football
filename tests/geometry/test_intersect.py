"""Segment-cylinder intersection: known cases, dense sampling, and NumPy against Numba.

Bodies are vertical cylinders standing on the pitch (z = 0 up to their height). A segment
is blocked if it passes through any body that `exclude` doesn't rule out for it.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from sightline.geometry.intersect import (
    segments_blocked,
    segments_blocked_batch,
    segments_blocked_numpy,
)

BlockedFn = Callable[..., npt.NDArray[np.bool_]]

IMPLEMENTATIONS = [
    pytest.param(segments_blocked, id="numba"),
    pytest.param(segments_blocked_numpy, id="numpy"),
]


def _one(
    blocked_fn: BlockedFn,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    centre: tuple[float, float],
    radius: float = 0.3,
    height: float = 1.8,
    excluded: bool = False,
) -> bool:
    """Whether one body blocks one segment."""
    result = blocked_fn(
        np.array([start], dtype=float),
        np.array([end], dtype=float),
        np.array([centre], dtype=float),
        np.array([radius]),
        np.array([height]),
        np.array([[excluded]]),
    )
    assert result.shape == (1,)
    assert result.dtype == np.bool_
    return bool(result[0])


@pytest.mark.parametrize("blocked_fn", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("start", "end", "centre", "height", "expected"),
    [
        pytest.param((0, -15, 1.65), (0, 0, 0.7), (0, -5), 1.8, True, id="through the middle"),
        pytest.param((0, -15, 1.65), (0, 0, 0.7), (0.35, -5), 1.8, False, id="passes beside"),
        pytest.param((0, -15, 1.65), (0, 0, 0.7), (0, 5), 1.8, False, id="body beyond the end"),
        pytest.param((0, -15, 1.65), (0, 0, 0.7), (0, -16), 1.8, False, id="body behind start"),
        pytest.param((0, -15, 1.65), (0, 0, 1.3), (0, -5), 1.0, False, id="over a low body"),
        pytest.param((0, -15, 1.65), (0, 0, 0.1), (0, -5), 1.0, True, id="into a low body"),
        pytest.param((0, -15, 2.5), (0, 0, 2.5), (0, -5), 1.8, False, id="above every body"),
        pytest.param((0, -15, 1.65), (0, 0, 0.7), (0, -0.2), 1.8, True, id="ends inside"),
        pytest.param((0, -0.1, 1.65), (0, 0, 0.7), (0, 0), 1.8, True, id="wholly inside"),
        pytest.param((0, 0, 1.65), (0, 0, 0.1), (0, 0.1), 1.8, True, id="vertical, inside"),
        pytest.param((0, 0, 1.65), (0, 0, 0.1), (0, 0.5), 1.8, False, id="vertical, outside"),
        pytest.param((0, 0, 1.65), (0, 0, 0.1), (0, 0.3), 1.8, True, id="vertical, on rim"),
    ],
)
def test_known_cases(
    blocked_fn: BlockedFn,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    centre: tuple[float, float],
    height: float,
    expected: bool,
) -> None:
    assert _one(blocked_fn, start, end, centre, height=height) is expected


@pytest.mark.parametrize("blocked_fn", IMPLEMENTATIONS)
def test_an_excluded_body_never_blocks(blocked_fn: BlockedFn) -> None:
    through = ((0, -15, 1.65), (0, 0, 0.7), (0, -5))
    assert _one(blocked_fn, *through) is True
    assert _one(blocked_fn, *through, excluded=True) is False


@pytest.mark.parametrize("blocked_fn", IMPLEMENTATIONS)
def test_any_one_body_blocks_and_each_ray_is_separate(blocked_fn: BlockedFn) -> None:
    starts = np.array([[0, -15, 1.65], [0, -15, 1.65], [20, 0, 1.65]], dtype=float)
    ends = np.array([[0, 0, 0.7], [0, 0, 0.7], [0, 0, 0.7]], dtype=float)
    centres = np.array([[30, 30], [0, -5]], dtype=float)  # the first body is far from all
    exclude = np.array([[False, False], [False, True], [False, False]])
    blocked = blocked_fn(starts, ends, centres, np.full(2, 0.3), np.full(2, 1.8), exclude)
    assert blocked.tolist() == [True, False, False]


@pytest.mark.parametrize("blocked_fn", IMPLEMENTATIONS)
def test_no_bodies_or_no_rays(blocked_fn: BlockedFn) -> None:
    starts = np.zeros((3, 3))
    none = blocked_fn(
        starts, starts + 1, np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros((3, 0), dtype=bool)
    )
    assert none.tolist() == [False, False, False]
    empty = blocked_fn(
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        np.zeros((2, 2)),
        np.ones(2),
        np.ones(2),
        np.zeros((0, 2), dtype=bool),
    )
    assert empty.shape == (0,)


@pytest.mark.parametrize("blocked_fn", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"starts": np.zeros((2, 2))}, id="starts not 3D points"),
        pytest.param({"ends": np.zeros((3, 3))}, id="ends and starts differ"),
        pytest.param({"centres": np.zeros((4, 3))}, id="centres not 2D"),
        pytest.param({"radii": np.ones(3)}, id="radii length"),
        pytest.param({"heights": np.ones(5)}, id="heights length"),
        pytest.param({"exclude": np.zeros((2, 3), dtype=bool)}, id="exclude shape"),
        pytest.param({"starts": np.full((2, 3), np.nan)}, id="nan"),
        pytest.param({"radii": -np.ones(4)}, id="negative radius"),
    ],
)
def test_rejects_bad_input(blocked_fn: BlockedFn, bad: dict[str, npt.NDArray[np.generic]]) -> None:
    args = {
        "starts": np.zeros((2, 3)),
        "ends": np.ones((2, 3)),
        "centres": np.zeros((4, 2)),
        "radii": np.ones(4),
        "heights": np.ones(4),
        "exclude": np.zeros((2, 4), dtype=bool),
    } | bad
    with pytest.raises(ValueError, match=r"\w"):
        blocked_fn(**args)


def _random_scene(
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Rays from an eye towards a contact zone, with bodies scattered near the rays."""
    n_rays, n_bodies = int(rng.integers(1, 31)), int(rng.integers(0, 31))
    eye = np.array([*rng.uniform(-40, 40, 2), rng.uniform(1.4, 1.9)])
    target = eye[:2] + rng.uniform(-25, 25, 2)
    starts = np.tile(eye, (n_rays, 1))
    ends = np.column_stack(
        [target + rng.uniform(-0.5, 0.5, (n_rays, 2)), rng.uniform(0.0, 1.5, n_rays)]
    )
    along = rng.uniform(-0.1, 1.1, n_bodies)[:, None]
    centres = eye[:2] + along * (target - eye[:2]) + rng.normal(0, 0.6, (n_bodies, 2))
    radii = rng.uniform(0.15, 0.45, n_bodies)
    heights = rng.uniform(0.5, 2.2, n_bodies)
    exclude = rng.random((n_rays, n_bodies)) < 0.2
    return starts, ends, centres, radii, heights, exclude


def test_numpy_and_numba_agree_on_10000_random_scenes() -> None:
    rng = np.random.default_rng(20261215)
    n_blocked = n_rays = 0
    for _ in range(10_000):
        scene = _random_scene(rng)
        numba_result = segments_blocked(*scene)
        numpy_result = segments_blocked_numpy(*scene)
        np.testing.assert_array_equal(numba_result, numpy_result)
        n_blocked += int(numba_result.sum())
        n_rays += len(numba_result)
    assert 0.2 < n_blocked / n_rays < 0.8  # the scenes are neither all clear nor all blocked


def test_batch_matches_one_scene_at_a_time() -> None:
    rng = np.random.default_rng(7)
    n_batch, n_rays, n_bodies = 300, 25, 23
    starts = np.zeros((n_batch, n_rays, 3))
    ends = np.zeros_like(starts)
    centres = np.zeros((n_batch, n_bodies, 2))
    radii = np.zeros((n_batch, n_bodies))
    heights = np.zeros_like(radii)
    exclude = np.zeros((n_batch, n_rays, n_bodies), dtype=bool)
    for i in range(n_batch):
        while True:
            scene = _random_scene(rng)
            if scene[0].shape[0] >= n_rays and scene[2].shape[0] >= n_bodies:
                break
        starts[i], ends[i] = scene[0][:n_rays], scene[1][:n_rays]
        centres[i], radii[i], heights[i] = (s[:n_bodies] for s in scene[2:5])
        exclude[i] = scene[5][:n_rays, :n_bodies]
    batch = segments_blocked_batch(starts, ends, centres, radii, heights, exclude)
    assert batch.shape == (n_batch, n_rays)
    for i in range(n_batch):
        args = (starts[i], ends[i], centres[i], radii[i], heights[i], exclude[i])
        np.testing.assert_array_equal(batch[i], segments_blocked(*args))
    np.testing.assert_array_equal(
        batch, segments_blocked_numpy(starts, ends, centres, radii, heights, exclude)
    )


def _dense_blocked(
    start: npt.NDArray[np.float64],
    end: npt.NDArray[np.float64],
    centre: npt.NDArray[np.float64],
    radius: float,
    height: float,
    step_m: float = 0.01,
) -> bool:
    """Whether any point sampled along the segment at most `step_m` apart is in the body."""
    n = int(np.ceil(np.linalg.norm(end - start) / step_m)) + 1
    samples = start + np.linspace(0.0, 1.0, n)[:, None] * (end - start)
    in_disc = np.hypot(*(samples[:, :2] - centre).T) <= radius
    return bool(np.any(in_disc & (samples[:, 2] >= 0) & (samples[:, 2] <= height)))


def test_analytic_test_matches_dense_sampling_on_10000_cases() -> None:
    """Agreement with 1 cm sampling, except within 1 cm of tangency.

    A case is within 1 cm of tangency when shrinking the body by 1 cm (radius and height)
    and growing it by 1 cm give different answers. Otherwise the segment either passes
    more than 1 cm inside the body, so a 1 cm sample lands in it, or misses it by more
    than 1 cm, so none can.
    """
    rng = np.random.default_rng(20261216)
    n = 10_000
    starts = np.column_stack([rng.uniform(-10, 10, (n, 2)), rng.uniform(0.05, 2.2, n)])
    angle = rng.uniform(0, 2 * np.pi, n)
    length = rng.uniform(0.1, 20.0, n)
    ends_xy = starts[:, :2] + length[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    ends = np.column_stack([ends_xy, rng.uniform(0.05, 2.2, n)])
    along = rng.uniform(-0.1, 1.1, n)[:, None]
    centres = starts[:, :2] + along * (ends_xy - starts[:, :2]) + rng.normal(0, 0.4, (n, 2))
    radii = rng.uniform(0.1, 0.5, n)
    heights = rng.uniform(0.2, 2.2, n)

    def analytic(grow_m: float) -> npt.NDArray[np.bool_]:
        result = segments_blocked_numpy(
            starts[:, None],
            ends[:, None],
            centres[:, None],
            (radii + grow_m)[:, None],
            (heights + grow_m)[:, None],
            np.zeros((n, 1, 1), dtype=bool),
        )
        return result[:, 0]

    exact, shrunk, grown = analytic(0.0), analytic(-0.01), analytic(0.01)
    near_tangent = shrunk != grown
    assert near_tangent.mean() < 0.05
    assert 0.2 < exact[~near_tangent].mean() < 0.8  # plenty of hits and misses to compare

    dense = np.array(
        [
            _dense_blocked(starts[i], ends[i], centres[i], radii[i], heights[i])
            for i in np.flatnonzero(~near_tangent)
        ]
    )
    mismatches = np.flatnonzero(dense != exact[~near_tangent])
    assert mismatches.size == 0, f"{mismatches.size} cases disagree with dense sampling"
