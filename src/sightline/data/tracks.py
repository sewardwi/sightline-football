"""The tracking table: its schema, cleaning, and Parquet storage.

Every dataset's ingest produces this same table, so later milestones never need to know
which dataset a half came from. One table per match half, one row per tracked person
per frame. `person_id` is the dataset's own identifier for the person, as a string:
SoccerTrack v2's integer `player_id`, or a DFL `PersonId` such as "DFL-OBJ-0002DR".
Cleaning sorts and
de-duplicates rows, fills short gaps by linear interpolation (marking the filled rows),
and adds velocity by centred difference. Every threshold comes from `TrackingConfig`.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from sightline.config import TrackingConfig

ROLES = ("player", "goalkeeper", "referee", "assistant_referee", "other")
OFFICIAL_ROLES = ("referee", "assistant_referee")
TEAMS = ("left", "right")  # the side of the pitch (x < 0 or x > 0) a team defends that half

# Columns every dataset's loader must provide, before cleaning adds the rest.
RAW_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String(),
    "half": pl.Int8(),
    "frame": pl.Int32(),
    "track_id": pl.Int32(),
    "person_id": pl.String(),
    "role": pl.Enum(ROLES),
    "jersey": pl.Int8(),
    "team": pl.Enum(TEAMS),
    "x_m": pl.Float32(),
    "y_m": pl.Float32(),
}

TRACK_SCHEMA: dict[str, pl.DataType] = {
    **RAW_SCHEMA,
    "interpolated": pl.Boolean(),
    "vx_mps": pl.Float32(),
    "vy_mps": pl.Float32(),
}

_TRACK_KEY = ["match_id", "half", "track_id"]


@dataclass(frozen=True)
class CleanStats:
    """What cleaning changed in one half."""

    rows_in: int
    duplicates_dropped: int
    rows_interpolated: int
    gap_lengths: tuple[int, ...]  # missing frames in every gap within a track, before filling
    max_interp_gap_frames: int

    @property
    def gaps_filled(self) -> int:
        return sum(1 for g in self.gap_lengths if g <= self.max_interp_gap_frames)

    @property
    def long_gaps(self) -> tuple[int, ...]:
        """Lengths of the gaps left unfilled."""
        return tuple(g for g in self.gap_lengths if g > self.max_interp_gap_frames)


def clean_tracks(raw: pl.DataFrame, cfg: TrackingConfig) -> tuple[pl.DataFrame, CleanStats]:
    """Sort, de-duplicate, fill short gaps and add velocity.

    Duplicate (track, frame) rows keep the first occurrence in input order. A gap of up to
    `cfg.max_interp_gap_frames` missing frames is filled by linear interpolation between
    the rows either side, copying identity columns from the row before the gap; longer
    gaps are left as they are and reported. Velocity is a centred difference over
    `cfg.velocity_window_frames` frames, and null wherever that window isn't contiguous.
    """
    df = raw.select(list(RAW_SCHEMA)).cast(RAW_SCHEMA)  # type: ignore[arg-type]
    rows_in = df.height
    df = df.sort([*_TRACK_KEY, "frame"], maintain_order=True).unique(
        subset=[*_TRACK_KEY, "frame"], keep="first", maintain_order=True
    )
    duplicates = rows_in - df.height

    df = df.with_columns(
        (pl.col("frame").shift(-1).over(_TRACK_KEY) - pl.col("frame") - 1).alias("_gap"),
        pl.col("x_m").shift(-1).over(_TRACK_KEY).alias("_next_x"),
        pl.col("y_m").shift(-1).over(_TRACK_KEY).alias("_next_y"),
    )
    max_gap = cfg.max_interp_gap_frames
    to_fill = df.filter(pl.col("_gap").is_between(1, max_gap)) if max_gap > 0 else df.clear()
    step = pl.col("_k") / (pl.col("_gap") + 1)
    filled = (
        to_fill.with_columns(pl.int_ranges(1, pl.col("_gap") + 1).alias("_k"))
        .explode("_k")
        .with_columns(
            (pl.col("frame") + pl.col("_k")).cast(pl.Int32),
            (pl.col("x_m") + (pl.col("_next_x") - pl.col("x_m")) * step).cast(pl.Float32),
            (pl.col("y_m") + (pl.col("_next_y") - pl.col("y_m")) * step).cast(pl.Float32),
        )
        .drop("_k")
    )
    gap_lengths = tuple(int(g) for g in df.filter(pl.col("_gap") > 0)["_gap"])

    df = pl.concat(
        [
            df.with_columns(pl.lit(False).alias("interpolated")),
            filled.with_columns(pl.lit(True).alias("interpolated")),
        ]
    )
    df = df.drop("_gap", "_next_x", "_next_y").sort([*_TRACK_KEY, "frame"])
    df = df.with_columns(*_velocity(cfg)).select(list(TRACK_SCHEMA))

    stats = CleanStats(
        rows_in=rows_in,
        duplicates_dropped=duplicates,
        rows_interpolated=filled.height,
        gap_lengths=gap_lengths,
        max_interp_gap_frames=max_gap,
    )
    return df, stats


def _velocity(cfg: TrackingConfig) -> tuple[pl.Expr, pl.Expr]:
    half_window = cfg.velocity_window_frames // 2
    dt_s = 2 * half_window / cfg.fps
    frame = pl.col("frame")
    contiguous = (frame.shift(-half_window).over(_TRACK_KEY) == frame + half_window) & (
        frame.shift(half_window).over(_TRACK_KEY) == frame - half_window
    )

    def centred(col: str) -> pl.Expr:
        ahead = pl.col(col).shift(-half_window).over(_TRACK_KEY)
        behind = pl.col(col).shift(half_window).over(_TRACK_KEY)
        return pl.when(contiguous).then((ahead - behind) / dt_s).cast(pl.Float32)

    return centred("x_m").alias("vx_mps"), centred("y_m").alias("vy_mps")


def half_path(parquet_dir: Path, match_id: str, half: int) -> Path:
    """Where one half's cleaned tracking table lives."""
    return parquet_dir / f"{match_id}_{half}.parquet"


def write_half(df: pl.DataFrame, path: Path) -> None:
    """Write a cleaned tracking table to Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.select(list(TRACK_SCHEMA)).write_parquet(path, compression="zstd", statistics=True)


def read_half(path: Path) -> pl.DataFrame:
    """Read a cleaned tracking table, restoring the exact schema."""
    return pl.read_parquet(path).cast(TRACK_SCHEMA)  # type: ignore[arg-type]


def read_frames(path: Path, first: int, last: int) -> pl.DataFrame:
    """Read only frames `first` to `last` (inclusive) of a half, sorted by frame then track."""
    frames = pl.scan_parquet(path).filter(pl.col("frame").is_between(first, last))
    return frames.collect().cast(TRACK_SCHEMA).sort("frame", "track_id")  # type: ignore[arg-type]
