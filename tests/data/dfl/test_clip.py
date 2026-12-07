"""DFL: the committed 30 s real-data clip, with officials, and what later milestones rely on."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sightline.data.dfl.events import EVENT_SCHEMA
from sightline.data.dfl.positions import BALL_SCHEMA
from sightline.data.tracks import TRACK_SCHEMA

FIXTURES = Path(__file__).parents[2] / "fixtures" / "dfl"
FIRST_FRAME, N_FRAMES = 37_509, 750


@pytest.fixture(scope="module")
def tracks() -> pl.DataFrame:
    return pl.read_parquet(FIXTURES / "clip_tracks.parquet").cast(TRACK_SCHEMA)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def events() -> pl.DataFrame:
    return pl.read_parquet(FIXTURES / "clip_events.parquet").cast(EVENT_SCHEMA)  # type: ignore[arg-type]


def test_covers_750_contiguous_frames(tracks: pl.DataFrame) -> None:
    frames = tracks["frame"].unique().sort().to_numpy()
    assert frames[0] == FIRST_FRAME
    assert len(frames) == N_FRAMES
    assert np.all(np.diff(frames) == 1)
    assert tracks["match_id"].unique().to_list() == ["DFL-MAT-J03WN1"]


def test_officials_and_both_teams_in_every_frame(tracks: pl.DataFrame) -> None:
    per_frame = tracks.group_by("frame").agg(
        (pl.col("role") == "referee").sum().alias("referees"),
        (pl.col("role") == "assistant_referee").sum().alias("assistants"),
        pl.col("team").is_not_null().sum().alias("players"),
    )
    assert per_frame["referees"].unique().to_list() == [1]
    assert per_frame["assistants"].unique().to_list() == [2]
    assert per_frame["players"].unique().to_list() == [21]  # a red card in the first half
    assert (
        tracks.filter(pl.col("role").is_in(["referee", "assistant_referee"]))["team"]
        .is_null()
        .all()
    )


def test_positions_are_continuous_not_gridded(tracks: pl.DataFrame) -> None:
    referee = tracks.filter(pl.col("role") == "referee")
    assert referee["x_m"].n_unique() > 300  # SoccerTrack v2's 1.05 m grid would give a handful
    speed = np.hypot(referee["vx_mps"].to_numpy(), referee["vy_mps"].to_numpy())
    assert np.nanmax(speed) < 10  # a real official's speed, not grid jumps


def test_ball_is_tracked_in_every_frame() -> None:
    ball = pl.read_parquet(FIXTURES / "clip_ball.parquet").cast(BALL_SCHEMA)  # type: ignore[arg-type]
    assert ball["frame"].to_list() == list(range(FIRST_FRAME, FIRST_FRAME + N_FRAMES))


def test_the_foul_names_two_tracked_opponents(tracks: pl.DataFrame, events: pl.DataFrame) -> None:
    assert events["frame"].is_between(FIRST_FRAME, FIRST_FRAME + N_FRAMES - 1).all()
    labels = events["label"].to_list()
    assert labels.count("Foul") == 1
    assert labels.count("TacklingGame") == 5
    foul = json.loads(events.filter(pl.col("label") == "Foul")["attributes"][0])["Foul"]
    teams = dict(tracks.select("person_id", "team").unique().iter_rows())
    assert {teams[foul["Fouler"]], teams[foul["Fouled"]]} == {"left", "right"}
