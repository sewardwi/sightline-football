"""Five real DFL incidents, each scored for all three officials, against stored V series.

A failure here means the engine's answers changed. If that was deliberate, regenerate with
`uv run python tests/fixtures/make_visibility_snapshots.py` and log why in
docs/DECISIONS.md, as the roadmap requires.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sightline.config import load_config
from sightline.data.tracks import HalfTrack
from sightline.incidents.model import Incident
from sightline.visibility.engine import visibility_series

FIXTURES = Path(__file__).parents[1] / "fixtures" / "dfl"
DOCUMENT = json.loads((FIXTURES / "visibility_snapshots.json").read_text(encoding="utf-8"))
SNAPSHOTS: list[dict[str, Any]] = DOCUMENT["snapshots"]
CFG = load_config()


@pytest.fixture(scope="module")
def track() -> HalfTrack:
    return HalfTrack.read(FIXTURES / "clip_tracks.parquet")


def test_five_incidents_for_three_officials() -> None:
    incidents = {(s["t0_frame"], s["player_a"], s["player_b"]) for s in SNAPSHOTS}
    assert len(incidents) == 5
    assert {s["official_role"] for s in SNAPSHOTS} == {"referee", "assistant_referee"}
    assert len(SNAPSHOTS) == 15


@pytest.mark.parametrize(
    "snapshot",
    SNAPSHOTS,
    ids=[f"t0={s['t0_frame']}-official={s['official_track_id']}" for s in SNAPSHOTS],
)
def test_v_series_is_unchanged(track: HalfTrack, snapshot: dict[str, Any]) -> None:
    incident = Incident(
        DOCUMENT["match_id"],
        DOCUMENT["half"],
        snapshot["t0_frame"],
        snapshot["player_a"],
        snapshot["player_b"],
    )
    series = visibility_series(track, incident, snapshot["official_track_id"], CFG)
    expected = np.array([np.nan if v is None else v for v in snapshot["v"]])
    np.testing.assert_allclose(series.v, expected, atol=1e-6, equal_nan=True)
    assert series.official_role == snapshot["official_role"]
    assert series.v_mean == pytest.approx(snapshot["v_mean"], abs=1e-8)
    draws = series.v_mean_draws
    assert np.percentile(draws, 10) == pytest.approx(snapshot["v_mean_draws_p10"], abs=1e-8)
    assert np.percentile(draws, 90) == pytest.approx(snapshot["v_mean_draws_p90"], abs=1e-8)


def test_the_early_incident_misses_the_frames_before_the_clip(track: HalfTrack) -> None:
    first = min(SNAPSHOTS, key=lambda s: s["t0_frame"])
    clip_start = int(track.table["frame"].min())
    n_missing = clip_start - (first["t0_frame"] - CFG.window_frames + 1)
    assert n_missing > 0
    assert first["v"][:n_missing] == [None] * n_missing
    assert None not in first["v"][n_missing:]
