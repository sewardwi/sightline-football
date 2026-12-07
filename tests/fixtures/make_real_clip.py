"""Regenerate the 30 s real-data fixture from ingested data.

Run `uv run python tests/fixtures/make_real_clip.py` after `make ingest`. The clip is
match 132877, first half, frames 60,282 to 61,031 (750 frames at 25 fps): the 30 s
window with the most tackles, blocks and free kicks in the dataset (a free kick, two
blocks and a header). It is adapted from SoccerTrack v2 (CC BY 4.0); see ATTRIBUTION.md.
"""

from pathlib import Path

import polars as pl

from sightline.data.ingest import events_path
from sightline.data.tracks import half_path, read_frames
from sightline.paths import PARQUET_DIR

MATCH_ID, HALF, FIRST_FRAME, N_FRAMES = "132877", 1, 60_282, 750
HERE = Path(__file__).parent
TRACKS = HERE / "real_clip_tracks.parquet"
EVENTS = HERE / "real_clip_events.parquet"


def main() -> None:
    last = FIRST_FRAME + N_FRAMES - 1
    tracks = read_frames(half_path(PARQUET_DIR, MATCH_ID, HALF), FIRST_FRAME, last)
    events = (
        pl.read_parquet(events_path(PARQUET_DIR, MATCH_ID))
        .filter((pl.col("half") == HALF) & pl.col("frame").is_between(FIRST_FRAME, last))
        .sort("frame")
    )
    tracks.write_parquet(TRACKS, compression="zstd")
    events.write_parquet(EVENTS, compression="zstd")
    print(f"{TRACKS.name}: {tracks.height} rows; {EVENTS.name}: {events.height} events")


if __name__ == "__main__":
    main()
