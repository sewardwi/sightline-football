"""Which sight lines a body blocks: segments against vertical cylinders.

A body is a solid vertical cylinder standing on the pitch: a disc of radius r around its
centre, from z = 0 up to its height h. A segment from a start point S to an end point E
is blocked by the body if any point of it lies inside that solid.

The test projects the segment onto the pitch plane and solves a quadratic for the
parameter interval [s1, s2] within [0, 1] where the projection lies within r of the
centre. Height changes linearly along the segment, so over that interval it ranges
between its values at s1 and s2: the body blocks if that range meets [0, h]. Touching
the solid's surface counts as blocked.

`segments_blocked_numpy` is the reference, in plain NumPy. `segments_blocked` and
`segments_blocked_batch` run the same arithmetic, in the same order, compiled with
Numba (without fast-math, so results match the reference exactly). All lengths are in
metres and every array is float64, apart from the boolean `exclude`.
"""

import math
from collections.abc import Callable
from typing import cast

import numba
import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def segments_blocked(
    starts: npt.ArrayLike,
    ends: npt.ArrayLike,
    centres: npt.ArrayLike,
    radii: npt.ArrayLike,
    heights: npt.ArrayLike,
    exclude: npt.ArrayLike,
) -> BoolArray:
    """Whether any body blocks each segment.

    starts, ends: (R, 3) segment end points, e.g. an eye and a contact sample point.
    centres: (K, 2) cylinder centres on the pitch; radii, heights: (K,).
    exclude: (R, K) bool, True where body k may not block segment r.
    Returns (R,) bool, True where some body that isn't excluded blocks the segment.
    """
    args = _as_arrays(starts, ends, centres, radii, heights, exclude, batch_ndim=0)
    blocked: BoolArray = segments_blocked_batch(*(a[None] for a in args))[0]
    return blocked


def segments_blocked_batch(
    starts: npt.ArrayLike,
    ends: npt.ArrayLike,
    centres: npt.ArrayLike,
    radii: npt.ArrayLike,
    heights: npt.ArrayLike,
    exclude: npt.ArrayLike,
) -> BoolArray:
    """`segments_blocked` for B independent scenes at once, along a leading axis.

    Shapes: starts and ends (B, R, 3), centres (B, K, 2), radii and heights (B, K),
    exclude (B, R, K). Returns (B, R).
    """
    args = _as_arrays(starts, ends, centres, radii, heights, exclude, batch_ndim=1)
    out = np.empty(args[0].shape[:2], dtype=np.bool_)
    _blocked_numba(*args, out)
    return out


def segments_blocked_numpy(
    starts: npt.ArrayLike,
    ends: npt.ArrayLike,
    centres: npt.ArrayLike,
    radii: npt.ArrayLike,
    heights: npt.ArrayLike,
    exclude: npt.ArrayLike,
) -> BoolArray:
    """The NumPy reference: shapes as `segments_blocked`, with any leading batch axes.

    Shapes: starts and ends (..., R, 3), centres (..., K, 2), radii and heights (..., K),
    exclude (..., R, K). Returns (..., R).
    """
    batch_ndim = np.ndim(starts) - 2
    s, e, c, radius, height, excluded = _as_arrays(
        starts, ends, centres, radii, heights, exclude, batch_ndim=batch_ndim
    )
    # Every quantity below is (..., R, K): segment r against body k.
    sx, sy, sz = (s[..., :, None, i] for i in range(3))
    dx, dy, dz = ((e[..., :, None, i] - s[..., :, None, i]) for i in range(3))
    fx = sx - c[..., None, :, 0]
    fy = sy - c[..., None, :, 1]
    r = radius[..., None, :]
    h = height[..., None, :]

    a = dx * dx + dy * dy
    half_b = fx * dx + fy * dy
    c_term = fx * fx + fy * fy - r * r
    vertical = a == 0.0
    disc = half_b * half_b - a * c_term
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.where(disc >= 0.0, disc, 0.0))
        s1 = np.where(vertical, 0.0, (-half_b - root) / a)
        s2 = np.where(vertical, 1.0, (-half_b + root) / a)
    s1 = np.where(s1 < 0.0, 0.0, s1)
    s2 = np.where(s2 > 1.0, 1.0, s2)
    meets_disc = np.where(vertical, c_term <= 0.0, (disc >= 0.0) & (s1 <= s2))
    z1 = sz + s1 * dz
    z2 = sz + s2 * dz
    meets_height = (np.minimum(z1, z2) <= h) & (np.maximum(z1, z2) >= 0.0)
    blocked: BoolArray = (meets_disc & meets_height & ~excluded).any(axis=-1)
    return blocked


def _blocked_kernel(
    starts: FloatArray,
    ends: FloatArray,
    centres: FloatArray,
    radii: FloatArray,
    heights: FloatArray,
    exclude: BoolArray,
    out: BoolArray,
) -> None:
    """Loop form of `segments_blocked_numpy` for Numba, writing (B, R) results to `out`."""
    n_batch, n_rays = starts.shape[0], starts.shape[1]
    n_bodies = centres.shape[1]
    for b in range(n_batch):
        for r in range(n_rays):
            sx, sy, sz = starts[b, r, 0], starts[b, r, 1], starts[b, r, 2]
            dx = ends[b, r, 0] - sx
            dy = ends[b, r, 1] - sy
            dz = ends[b, r, 2] - sz
            a = dx * dx + dy * dy
            blocked = False
            for k in range(n_bodies):
                if exclude[b, r, k]:
                    continue
                fx = sx - centres[b, k, 0]
                fy = sy - centres[b, k, 1]
                radius = radii[b, k]
                half_b = fx * dx + fy * dy
                c_term = fx * fx + fy * fy - radius * radius
                if a == 0.0:
                    if c_term > 0.0:
                        continue
                    s1, s2 = 0.0, 1.0
                else:
                    disc = half_b * half_b - a * c_term
                    if disc < 0.0:
                        continue
                    root = math.sqrt(disc)
                    s1 = (-half_b - root) / a
                    s2 = (-half_b + root) / a
                    if s1 < 0.0:
                        s1 = 0.0
                    if s2 > 1.0:
                        s2 = 1.0
                    if s1 > s2:
                        continue
                z1 = sz + s1 * dz
                z2 = sz + s2 * dz
                if min(z1, z2) <= heights[b, k] and max(z1, z2) >= 0.0:
                    blocked = True
                    break
            out[b, r] = blocked


_blocked_numba = cast(
    Callable[
        [FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, BoolArray, BoolArray], None
    ],
    numba.njit(cache=True, nogil=True)(_blocked_kernel),
)


def _as_arrays(
    starts: npt.ArrayLike,
    ends: npt.ArrayLike,
    centres: npt.ArrayLike,
    radii: npt.ArrayLike,
    heights: npt.ArrayLike,
    exclude: npt.ArrayLike,
    batch_ndim: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, BoolArray]:
    """Check shapes and values, and return C-contiguous float64 (and bool) arrays."""
    s = np.ascontiguousarray(starts, dtype=np.float64)
    e = np.ascontiguousarray(ends, dtype=np.float64)
    c = np.ascontiguousarray(centres, dtype=np.float64)
    r = np.ascontiguousarray(radii, dtype=np.float64)
    h = np.ascontiguousarray(heights, dtype=np.float64)
    x = np.ascontiguousarray(exclude, dtype=np.bool_)
    if batch_ndim < 0 or s.ndim != batch_ndim + 2 or s.shape[-1] != 3:
        raise ValueError(f"starts must have shape (..., R, 3) with {batch_ndim} batch axes")
    batch, n_rays = s.shape[:batch_ndim], s.shape[batch_ndim]
    if c.ndim != batch_ndim + 2 or c.shape[-1] != 2 or c.shape[:batch_ndim] != batch:
        raise ValueError(f"centres must have shape {(*batch, 'K', 2)}, not {c.shape}")
    n_bodies = c.shape[batch_ndim]
    expected = {
        "ends": (e, (*batch, n_rays, 3)),
        "radii": (r, (*batch, n_bodies)),
        "heights": (h, (*batch, n_bodies)),
        "exclude": (x, (*batch, n_rays, n_bodies)),
    }
    for name, (array, shape) in expected.items():
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, not {array.shape}")
    for name, array in (("starts", s), ("ends", e), ("centres", c), ("radii", r), ("heights", h)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite")
    if (r < 0).any() or (h < 0).any():
        raise ValueError("radii and heights must not be negative")
    return s, e, c, r, h, x
