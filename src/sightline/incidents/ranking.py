"""The tagging queue: an order that mixes sources, matches and pitch zones.

Candidates are grouped by source, then by match, then by pitch zone. The queue takes the
sources in turn, most trusted first; each source's turn takes its matches in turn; each
match's turn takes its zones in turn. Matches and zones rotate in a shuffled order, and
within a zone candidates come shuffled too, all from one seed so the queue is
reproducible. A source, match or zone that runs out drops out of the rotation, so the head
of the queue covers everything and the tail is whatever was most plentiful.

`rank_score` is 1 for the first candidate in the queue and falls by 1/n per place, so
sorting by it, highest first, gives the queue.
"""

import math
from collections import defaultdict
from collections.abc import Hashable, Sequence

import numpy as np

from sightline.config import PitchConfig, RankingConfig


def pitch_zone(x_m: float, y_m: float, pitch: PitchConfig, cfg: RankingConfig) -> str:
    """The zone holding a point, as "x{i}-y{j}" counted from 1 at the (-x, -y) corner.

    The pitch is cut into `cfg.zones_along_length` equal strips along x and
    `cfg.zones_across_width` across y, fixed to the stadium (teams swap ends at half-time;
    zones don't). A zone includes its lower edges; a point off the pitch is in the nearest.
    """
    i = _strip(x_m, pitch.length_m, cfg.zones_along_length)
    j = _strip(y_m, pitch.width_m, cfg.zones_across_width)
    return f"x{i + 1}-y{j + 1}"


def _strip(value_m: float, size_m: float, n: int) -> int:
    return min(max(math.floor((value_m + size_m / 2) / (size_m / n)), 0), n - 1)


def interleave(keys: Sequence[tuple[Hashable, ...]], seed: int) -> list[int]:
    """Indices into `keys` in queue order.

    Each key is a tuple such as (source priority, match, zone). The queue takes the groups
    of the first element in turn, in sorted order; within each, the groups of the second
    element in turn, in a shuffled order; and so on. Candidates sharing a whole key are
    shuffled too. Every shuffle comes from `seed`.
    """
    if not keys:
        return []
    rng = np.random.default_rng(seed)
    return _interleave(list(range(len(keys))), keys, 0, rng)


def _interleave(
    indices: list[int], keys: Sequence[tuple[Hashable, ...]], depth: int, rng: np.random.Generator
) -> list[int]:
    if depth == len(keys[indices[0]]):
        return [indices[i] for i in rng.permutation(len(indices))]
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for i in indices:
        groups[keys[i][depth]].append(i)
    names = sorted(groups)  # type: ignore[type-var]
    if depth > 0:  # the first level keeps its order: sources by trust
        names = [names[i] for i in rng.permutation(len(names))]
    turns = [_interleave(groups[k], keys, depth + 1, rng) for k in names]
    return [turn[n] for n in range(max(map(len, turns))) for turn in turns if n < len(turn)]


def rank_scores(order: Sequence[int]) -> list[float]:
    """Each index's rank score, given the queue `order`: 1 first, falling by 1/n a place."""
    n = len(order)
    scores = [0.0] * n
    for place, i in enumerate(order):
        scores[i] = 1 - place / n
    return scores
