"""The contact zone: sample points on a vertical patch between duel players A and B.

The patch stands on the midpoint of A and B, across the line A -> B: its points spread
along the perpendicular to A -> B, at `n_offsets` offsets from -half_width_m to
+half_width_m, each at `n_heights` heights from min_height_m to max_height_m. An official
side-on to the duel looks along the patch, between the two players, and sees it all; one
behind A or B looks through that player at its face.

Positive offsets lie on the left of the direction A -> B (the perpendicular is A -> B
turned a quarter-turn anticlockwise), negative ones on its right. Points run offset by
offset, from the rightmost, and within an offset from the lowest height up: point i has
offset index i // n_heights and height index i % n_heights. A single offset sits on the
midpoint, and a single height halfway between min_height_m and max_height_m.
"""

import numpy as np
import numpy.typing as npt

from sightline.config import ContactConfig

FloatArray = npt.NDArray[np.float64]


def contact_points(a_xy: npt.ArrayLike, b_xy: npt.ArrayLike, cfg: ContactConfig) -> FloatArray:
    """Sample points (x_m, y_m, z_m) of the contact zone between A and B.

    a_xy, b_xy: (2,) pitch positions in metres, or (..., 2) for many duels at once.
    Returns (N, 3), or (..., N, 3), with N = cfg.n_points. Raises ValueError if A and B
    are at the same point, where the patch has no orientation.
    """
    a = np.asarray(a_xy, dtype=np.float64)
    b = np.asarray(b_xy, dtype=np.float64)
    if a.shape != b.shape or a.ndim == 0 or a.shape[-1] != 2:
        raise ValueError(f"a_xy and b_xy must both have shape (..., 2), not {a.shape}, {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("a_xy and b_xy must be finite")
    ab = b - a
    length = np.hypot(ab[..., 0], ab[..., 1])
    if (length == 0).any():
        raise ValueError("A and B are at the same point, so the contact zone has no orientation")
    left = np.stack([-ab[..., 1], ab[..., 0]], axis=-1) / length[..., None]
    midpoint = (a + b) / 2

    offsets_m = _spread(cfg.n_offsets, -cfg.half_width_m, cfg.half_width_m)
    heights_m = _spread(cfg.n_heights, cfg.min_height_m, cfg.max_height_m)
    xy = midpoint[..., None, :] + offsets_m[:, None] * left[..., None, :]  # (..., n_off, 2)
    batch = a.shape[:-1]
    points = np.empty((*batch, cfg.n_offsets, cfg.n_heights, 3))
    points[..., :2] = xy[..., :, None, :]
    points[..., 2] = heights_m
    return points.reshape(*batch, cfg.n_points, 3)


def _spread(n: int, lo: float, hi: float) -> FloatArray:
    """`n` evenly spaced values from `lo` to `hi`; a single one sits halfway."""
    if n == 1:
        return np.array([(lo + hi) / 2])
    return np.linspace(lo, hi, n)
