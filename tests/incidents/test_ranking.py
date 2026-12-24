"""The tagging queue: pitch zones, and an order that mixes sources, matches and zones."""

from collections import Counter

import pytest

from sightline.config import RankingConfig, load_config
from sightline.incidents.ranking import interleave, pitch_zone, rank_scores

CFG = load_config()
THIRDS = RankingConfig(zones_along_length=3, zones_across_width=3, seed=0)


@pytest.mark.parametrize(
    ("x_m", "y_m", "zone"),
    [
        pytest.param(0.0, 0.0, "x2-y2", id="centre spot"),
        pytest.param(-52.5, -34.0, "x1-y1", id="corner at the origin's far end"),
        pytest.param(52.5, 34.0, "x3-y3", id="opposite corner"),
        pytest.param(-17.5, 0.0, "x2-y2", id="a zone includes its lower edge"),
        pytest.param(-17.51, 0.0, "x1-y2", id="and excludes its upper edge"),
        pytest.param(-60.0, 40.0, "x1-y3", id="off the pitch: the nearest zone"),
    ],
)
def test_pitch_zone(x_m: float, y_m: float, zone: str) -> None:
    assert pitch_zone(x_m, y_m, CFG.pitch, THIRDS) == zone


def test_pitch_zone_follows_the_config() -> None:
    halves = RankingConfig(zones_along_length=2, zones_across_width=1, seed=0)
    assert pitch_zone(-1.0, 30.0, CFG.pitch, halves) == "x1-y1"
    assert pitch_zone(1.0, -30.0, CFG.pitch, halves) == "x2-y1"


def _keys() -> list[tuple[int, str, str]]:
    """A lopsided pool: many tackles in one match, a few fouls, proximity in two zones."""
    keys = [(1, "M1", "x2-y2")] * 30 + [(1, "M2", "x1-y1")] * 10
    keys += [(0, "M1", "x3-y1")] * 3 + [(0, "M2", "x3-y1")] * 2
    keys += [(2, "M1", "x1-y1")] * 8 + [(2, "M2", "x2-y3")] * 8
    return keys


def test_interleave_uses_every_candidate_once() -> None:
    keys = _keys()
    order = interleave(keys, seed=0)
    assert sorted(order) == list(range(len(keys)))


def test_interleave_takes_sources_in_turn() -> None:
    keys = _keys()
    order = interleave(keys, seed=0)
    assert [keys[i][0] for i in order[:9]] == [0, 1, 2] * 3
    # Once the 5 fouls run out, tackles and proximity alternate.
    assert [keys[i][0] for i in order[15:19]] == [1, 2, 1, 2]


def test_interleave_takes_matches_in_turn_within_a_source() -> None:
    keys = _keys()
    order = interleave(keys, seed=0)
    tackles = [keys[i][1] for i in order if keys[i][0] == 1]
    assert set(tackles[:2]) == {"M1", "M2"}
    assert tackles[:20] == tackles[:2] * 10  # alternating, in a seeded order
    assert tackles[20:] == ["M1"] * 20  # M2 has only 10 tackles


def test_interleave_takes_zones_in_turn_within_a_match() -> None:
    keys = [(0, "M1", "x1-y1")] * 4 + [(0, "M1", "x2-y2")] * 2 + [(0, "M1", "x3-y3")] * 1
    zones = [keys[i][2] for i in interleave(keys, seed=0)]
    assert set(zones[:3]) == {"x1-y1", "x2-y2", "x3-y3"}
    assert zones[3:5] == [z for z in zones[:3] if z != "x3-y3"]  # x3-y3 has run out
    assert zones[5:] == ["x1-y1", "x1-y1"]


def test_zones_rotate_in_a_seeded_order() -> None:
    zones = [f"x{i}-y{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
    keys = [(0, "M1", z) for z in zones for _ in range(3)]
    firsts = {tuple(keys[i][2] for i in interleave(keys, seed)[:9]) for seed in range(5)}
    assert all(sorted(first) == zones for first in firsts)  # each zone once per round
    assert len(firsts) > 1  # and not always starting from the same corner


def test_interleave_is_reproducible_and_seeded() -> None:
    keys = [(0, "M1", "x1-y1")] * 20
    assert interleave(keys, seed=0) == interleave(keys, seed=0)
    assert interleave(keys, seed=0) != interleave(keys, seed=1)


def test_interleave_handles_nothing() -> None:
    assert interleave([], seed=0) == []


def test_rank_scores_put_the_queue_in_order() -> None:
    keys = _keys()
    order = interleave(keys, seed=0)
    scores = rank_scores(order)
    assert len(scores) == len(keys)
    assert scores[order[0]] == 1.0
    queue = sorted(range(len(keys)), key=lambda i: -scores[i])
    assert queue == order
    assert all(0 < s <= 1 for s in scores)
    assert len(Counter(scores)) == len(scores)
