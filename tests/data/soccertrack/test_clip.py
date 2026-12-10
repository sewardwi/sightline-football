"""SoccerTrack v2: the committed 30 s real-data clip, and invariants later milestones rely on."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sightline.data.soccertrack.bas import EVENT_SCHEMA
from sightline.data.tracks import TRACK_SCHEMA

FIXTURES = Path(__file__).parents[2] / "fixtures" / "soccertrack"
FIRST_FRAME, N_FRAMES = 60_282, 750


@pytest.fixture(scope="module")
def tracks() -> pl.DataFrame:
    return pl.read_parquet(FIXTURES / "clip_tracks.parquet").cast(TRACK_SCHEMA)


def test_covers_750_contiguous_frames(tracks: pl.DataFrame) -> None:
    frames = tracks["frame"].unique().sort().to_numpy()
    assert frames[0] == FIRST_FRAME
    assert len(frames) == N_FRAMES
    assert np.all(np.diff(frames) == 1)


def test_has_both_teams_and_no_officials(tracks: pl.DataFrame) -> None:
    per_frame = tracks.group_by("frame").len()["len"]
    assert per_frame.median() == 22
    assert set(tracks["team"].unique()) == {"left", "right"}
    officials = tracks.filter(pl.col("role").is_in(["referee", "assistant_referee"]))
    assert officials.height == 0  # SoccerTrack v2 tracks no officials: docs/DATA_NOTES.md


def test_positions_sit_on_the_provider_grid(tracks: pl.DataFrame) -> None:
    measured = tracks.filter(~pl.col("interpolated"))
    for column, cell_m in (("x_m", 1.05), ("y_m", 0.68)):
        values = measured[column].to_numpy().astype(np.float64)
        assert np.allclose(np.round(values / cell_m) * cell_m, values, atol=1e-4)


def test_events_fall_inside_the_clip() -> None:
    events = pl.read_parquet(FIXTURES / "clip_events.parquet").cast(EVENT_SCHEMA)
    assert events["frame"].is_between(FIRST_FRAME, FIRST_FRAME + N_FRAMES - 1).all()
    labels = set(events["label"].cast(pl.String))
    assert {"FREE KICK", "BALL PLAYER BLOCK"} <= labels
