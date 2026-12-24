"""The committed DFL clip as an ingested data/parquet/dfl/ folder, for end-to-end tests.

The clip is J03WN1, second half, frames 37,509 to 38,258 (tests/fixtures/dfl/). Beside it
goes a made-up match, `NO_OFFICIALS`: the same clip with its officials removed, like the
DFL matches that track none.
"""

import shutil
from pathlib import Path

import polars as pl

from sightline.data.dfl.ingest import ball_path, events_path
from sightline.data.tracks import OFFICIAL_ROLES, half_path

FIXTURES = Path(__file__).parents[1] / "fixtures" / "dfl"
MATCH, HALF = "DFL-MAT-J03WN1", 2
NO_OFFICIALS = "DFL-MAT-NOREFS"


def write_clip(parquet_dir: Path) -> None:
    """Write the clip, and the match without officials, as `sightline ingest dfl` would."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "clip_tracks.parquet", half_path(parquet_dir, MATCH, HALF))
    shutil.copy(FIXTURES / "clip_ball.parquet", ball_path(parquet_dir, MATCH, HALF))
    shutil.copy(FIXTURES / "clip_events.parquet", events_path(parquet_dir, MATCH))
    tracks = pl.read_parquet(FIXTURES / "clip_tracks.parquet")
    players = tracks.filter(~pl.col("role").cast(pl.String).is_in(OFFICIAL_ROLES))
    players.with_columns(match_id=pl.lit(NO_OFFICIALS)).write_parquet(
        half_path(parquet_dir, NO_OFFICIALS, HALF)
    )
    shutil.copy(FIXTURES / "clip_events.parquet", events_path(parquet_dir, NO_OFFICIALS))
