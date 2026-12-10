"""Regenerate the 30 s real-data clips in tests/fixtures/<dataset>/ from ingested Parquet.

Run `uv run python tests/fixtures/make_clips.py` after `make ingest`. Each clip is 750
frames (30 s at 25 fps) cut from one half; both datasets are CC BY 4.0, credited in
ATTRIBUTION.md.

- soccertrack/: SoccerTrack v2 match 132877, first half, frames 60,282 to 61,031: the
  30 s with the most tackles, blocks and free kicks in that dataset (a free kick, two
  blocks and a header). No officials: SoccerTrack v2 tracks none.
- dfl/: DFL match DFL-MAT-J03WN1, second half, frames 37,509 to 38,258: of the windows
  that end 6 s after a foul, in the two matches that track officials, the one with the
  most fouls and tackling games (a foul, a caution and five tackling games). It has the
  referee and both assistants in every frame, 21 players (one was sent off in the first
  half), and the ball.
"""

from pathlib import Path

import polars as pl

from sightline.data.datasets import Dataset, dataset_dir
from sightline.data.dfl.ingest import ball_path
from sightline.data.dfl.ingest import events_path as dfl_events_path
from sightline.data.soccertrack.ingest import events_path as soccertrack_events_path
from sightline.data.tracks import half_path, read_frames
from sightline.paths import PARQUET_DIR

N_FRAMES = 750
CLIPS = {
    Dataset.SOCCERTRACK: ("132877", 1, 60_282),
    Dataset.DFL: ("DFL-MAT-J03WN1", 2, 37_509),
}
HERE = Path(__file__).parent


def main() -> None:
    for dataset, (match_id, half, first) in CLIPS.items():
        last = first + N_FRAMES - 1
        source, out = dataset_dir(PARQUET_DIR, dataset), HERE / dataset.value
        out.mkdir(exist_ok=True)
        in_clip = (pl.col("half") == half) & pl.col("frame").is_between(first, last)
        tables = {"tracks": read_frames(half_path(source, match_id, half), first, last)}
        if dataset is Dataset.DFL:
            ball = pl.read_parquet(ball_path(source, match_id, half))
            tables["ball"] = ball.filter(in_clip).sort("frame")
            events = pl.read_parquet(dfl_events_path(source, match_id))
        else:
            events = pl.read_parquet(soccertrack_events_path(source, match_id))
        tables["events"] = events.filter(in_clip).sort("frame")
        for name, table in tables.items():
            table.write_parquet(out / f"clip_{name}.parquet", compression="zstd")
        sizes = ", ".join(f"{name} {table.height:,} rows" for name, table in tables.items())
        print(f"{dataset.display_name}: {sizes}")


if __name__ == "__main__":
    main()
