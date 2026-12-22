"""Position jitter: the Monte Carlo behind the uncertainty range on V.

Tracking positions carry real error. Each draw adds independent Gaussian noise of
`jitter_sigma_m` to both coordinates of every position, for every person and frame;
scoring the draws shows how far V moves under that noise.
"""

import numpy as np
import numpy.typing as npt

from sightline.config import UncertaintyConfig

FloatArray = npt.NDArray[np.float64]


def jitter_positions(
    xy: npt.ArrayLike, cfg: UncertaintyConfig, rng: np.random.Generator
) -> FloatArray:
    """`cfg.n_draws` jittered copies of the positions `xy`.

    xy: (..., 2) positions in metres; NaN marks a missing position, which stays NaN.
    Returns (n_draws, ..., 2).
    """
    base = np.asarray(xy, dtype=np.float64)
    noise = rng.normal(0.0, cfg.jitter_sigma_m, size=(cfg.n_draws, *base.shape))
    jittered: FloatArray = base + noise
    return jittered
