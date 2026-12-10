"""The contact zone: a vertical patch of sample points between duel players A and B."""

import numpy as np
import pytest

from sightline.config import ContactConfig, load_config
from sightline.visibility.contact import contact_points

CFG = load_config().contact
A_XY, B_XY = np.array([-0.4, 0.0]), np.array([0.4, 0.0])


def test_default_patch_is_5_offsets_by_5_heights() -> None:
    points = contact_points(A_XY, B_XY, CFG)
    assert points.shape == (25, 3)
    assert points.dtype == np.float64
    np.testing.assert_allclose(sorted(set(points[:, 1].round(9))), [-0.3, -0.15, 0, 0.15, 0.3])
    np.testing.assert_allclose(sorted(set(points[:, 2].round(9))), [0.1, 0.4, 0.7, 1.0, 1.3])


def test_patch_lies_across_the_midpoint_perpendicular_to_a_b() -> None:
    a_xy, b_xy = np.array([3.0, -2.0]), np.array([3.6, -1.2])
    points = contact_points(a_xy, b_xy, CFG)
    midpoint = (a_xy + b_xy) / 2
    np.testing.assert_allclose(points[:, :2].mean(axis=0), midpoint, atol=1e-12)
    along_ab = (points[:, :2] - midpoint) @ (b_xy - a_xy)
    np.testing.assert_allclose(along_ab, 0, atol=1e-12)
    offsets = np.linalg.norm(points[:, :2] - midpoint, axis=1)
    assert offsets.max() == pytest.approx(CFG.half_width_m)


def test_points_run_offset_by_offset_from_right_to_left_of_a_to_b() -> None:
    """Point i has offset i // n_heights, and height i % n_heights, both ascending.

    Negative offsets are on the right of the direction A -> B, positive on its left.
    """
    points = contact_points(A_XY, B_XY, CFG).reshape(CFG.n_offsets, CFG.n_heights, 3)
    offsets, heights = np.meshgrid(
        np.linspace(-0.3, 0.3, 5), np.linspace(0.1, 1.3, 5), indexing="ij"
    )
    # A -> B points along +x here, so its left is +y: the offset is the y coordinate.
    np.testing.assert_allclose(points[:, :, 1], offsets, atol=1e-12)
    np.testing.assert_allclose(points[:, :, 2], heights, atol=1e-12)


def test_swapping_a_and_b_mirrors_the_offsets() -> None:
    forward = contact_points(A_XY, B_XY, CFG).reshape(CFG.n_offsets, CFG.n_heights, 3)
    reverse = contact_points(B_XY, A_XY, CFG).reshape(CFG.n_offsets, CFG.n_heights, 3)
    np.testing.assert_allclose(reverse, forward[::-1], atol=1e-12)


def test_rotating_a_and_b_rotates_the_patch() -> None:
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = contact_points(A_XY, B_XY, CFG)
    rotated = contact_points(rotation @ A_XY, rotation @ B_XY, CFG)
    np.testing.assert_allclose(rotated[:, :2], points[:, :2] @ rotation.T, atol=1e-12)
    np.testing.assert_array_equal(rotated[:, 2], points[:, 2])


def test_batches_over_leading_axes() -> None:
    rng = np.random.default_rng(3)
    a_xy = rng.uniform(-50, 50, (4, 6, 2))
    b_xy = a_xy + rng.uniform(0.3, 2, (4, 6, 2))
    batch = contact_points(a_xy, b_xy, CFG)
    assert batch.shape == (4, 6, 25, 3)
    np.testing.assert_array_equal(batch[2, 5], contact_points(a_xy[2, 5], b_xy[2, 5], CFG))


@pytest.mark.parametrize(
    ("n", "lo", "hi", "expected"),
    [(1, 0.3, 0.3, [0.0]), (1, 0.0, 0.0, [0.0]), (3, 0.3, 0.3, [-0.3, 0.0, 0.3])],
)
def test_a_single_offset_sits_on_the_midpoint(
    n: int, lo: float, hi: float, expected: list[float]
) -> None:
    cfg = ContactConfig(
        n_offsets=n, half_width_m=hi, n_heights=1, min_height_m=0.5, max_height_m=0.9
    )
    points = contact_points(A_XY, B_XY, cfg)
    np.testing.assert_allclose(points[:, 1], expected, atol=1e-12)
    np.testing.assert_allclose(points[:, 2], 0.7)  # a single height sits mid-range


def test_coincident_players_have_no_contact_zone() -> None:
    with pytest.raises(ValueError, match="same point"):
        contact_points(np.array([[1.0, 2.0], [0.0, 0.0]]), np.array([[1.0, 2.0], [1.0, 0.0]]), CFG)


@pytest.mark.parametrize(
    ("a_xy", "b_xy"),
    [
        pytest.param(np.zeros(3), np.ones(3), id="not 2D"),
        pytest.param(np.zeros((2, 2)), np.ones((3, 2)), id="shapes differ"),
        pytest.param(np.array([np.nan, 0.0]), np.ones(2), id="nan"),
    ],
)
def test_rejects_bad_positions(a_xy: np.ndarray, b_xy: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        contact_points(a_xy, b_xy, CFG)
