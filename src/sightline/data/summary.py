"""Per-half summaries and report tables shared by every dataset's ingest report."""

import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl

from sightline.config import Config
from sightline.data.tracks import OFFICIAL_ROLES, ROLES, CleanStats, read_half


@dataclass(frozen=True)
class HalfSummary:
    """What one half's tracking table looked like after ingest."""

    match_id: str
    half: int
    half_frames: int  # frames in the half according to the source (video or tracking frames)
    first_frame: int
    last_frame: int
    frames_with_people: int
    rows: int
    median_per_frame: dict[str, float]  # role -> median people per frame
    min_per_frame: dict[str, int]  # role -> fewest people in any frame with anyone in it
    max_per_frame: dict[str, int]
    tracks_per_role: dict[str, int]
    off_pitch_share: float
    records_skipped: int  # source records dropped before cleaning (e.g. a null position)
    clean: CleanStats
    load_seconds: float

    @property
    def frame_holes(self) -> int:
        """Frames between the first and last with nobody in them."""
        return self.last_frame - self.first_frame + 1 - self.frames_with_people


class IngestOutcome(Protocol):
    """What every dataset's `ingest` returns, whatever else it reports."""

    @property
    def halves(self) -> tuple[HalfSummary, ...]: ...

    @property
    def peak_memory_bytes(self) -> int: ...

    @property
    def report_path(self) -> Path: ...


def summarize_half(
    path: Path,
    match_id: str,
    half: int,
    half_frames: int,
    clean: CleanStats,
    cfg: Config,
    records_skipped: int = 0,
) -> HalfSummary:
    """Load a written half back from Parquet (timing it) and summarise it."""
    start = time.perf_counter()
    df = read_half(path)
    load_seconds = time.perf_counter() - start

    frames = df["frame"].unique()
    per_frame = df.group_by("frame", "role").len()
    median_per_frame, min_per_frame, max_per_frame = {}, {}, {}
    for role in ROLES:
        counts = per_frame.filter(pl.col("role") == role)["len"].to_numpy()
        padded = np.concatenate([counts, np.zeros(frames.len() - counts.size, dtype=counts.dtype)])
        median_per_frame[role] = float(np.median(padded)) if padded.size else 0.0
        min_per_frame[role] = int(padded.min()) if padded.size else 0
        max_per_frame[role] = int(padded.max()) if padded.size else 0
    tracks = df.group_by("role").agg(pl.col("track_id").n_unique())
    tracks_per_role = dict.fromkeys(ROLES, 0) | dict(tracks.iter_rows())
    half_length, half_width = cfg.pitch.length_m / 2, cfg.pitch.width_m / 2
    off_pitch = (pl.col("x_m").abs() > half_length) | (pl.col("y_m").abs() > half_width)

    return HalfSummary(
        match_id=match_id,
        half=half,
        half_frames=half_frames,
        first_frame=int(frames.min()),  # type: ignore[arg-type]
        last_frame=int(frames.max()),  # type: ignore[arg-type]
        frames_with_people=frames.len(),
        rows=df.height,
        median_per_frame=median_per_frame,
        min_per_frame=min_per_frame,
        max_per_frame=max_per_frame,
        tracks_per_role=tracks_per_role,
        off_pitch_share=float(df.select(off_pitch.mean()).item()),
        records_skipped=records_skipped,
        clean=clean,
        load_seconds=load_seconds,
    )


def peak_memory_bytes() -> int:
    """Peak resident memory of this process so far."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux reports kilobytes


def people_table(halves: Sequence[HalfSummary], cfg: Config, frames_header: str) -> list[str]:
    """Markdown: frames, people per role and off-pitch share for each half."""
    lines = [
        "Medians are people per frame over frames with anyone in them. Off pitch is the share "
        f"of positions outside the {cfg.pitch.length_m:g} x {cfg.pitch.width_m:g} m pitch.",
        "",
        "Span is the first to last frame with anyone in it; holes are empty frames inside it.",
        "",
        f"| Match | Half | {frames_header} | Frames with people | Span | Holes | Rows "
        "| Players | Goalkeepers | Referees | Assistant referees | Other | Off pitch | Load (s) |",
        "| --- | ---: | ---: | ---: | --- | " + " | ".join(["---:"] * 9) + " |",
    ]
    for h in halves:
        m = h.median_per_frame
        lines.append(
            f"| {h.match_id} | {h.half} | {h.half_frames:,} | {h.frames_with_people:,} "
            f"| {h.first_frame:,} to {h.last_frame:,} | {h.frame_holes} | {h.rows:,} "
            f"| {m['player']:g} | {m['goalkeeper']:g} | {m['referee']:g} "
            f"| {m['assistant_referee']:g} | {m['other']:g} "
            f"| {h.off_pitch_share:.1%} | {h.load_seconds:.2f} |"
        )
    return lines


def tracks_table(halves: Sequence[HalfSummary]) -> list[str]:
    """Markdown: number of tracks per role in each half, then the officials' total."""
    headers = ["Player", "Goalkeeper", "Referee", "Assistant referee", "Other"]
    lines = [
        "| Match | Half | " + " | ".join(headers) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in headers) + " |",
    ]
    lines += [
        f"| {h.match_id} | {h.half} | "
        + " | ".join(str(h.tracks_per_role[role]) for role in ROLES)
        + " |"
        for h in halves
    ]
    official_tracks = sum(h.tracks_per_role[role] for h in halves for role in OFFICIAL_ROLES)
    return [*lines, "", f"Official tracks across all halves: **{official_tracks}**."]


def gap_table(halves: Sequence[HalfSummary], max_gap: int, fps: int) -> list[str]:
    """Markdown histogram of gap lengths within tracks, and how each was handled."""
    lengths = np.array([g for h in halves for g in h.clean.gap_lengths], dtype=np.int64)
    bins: list[tuple[str, int, int, str]] = [
        (f"{n} frame{'s' if n > 1 else ''}", n, n, "filled") for n in range(1, max_gap + 1)
    ]
    bins += [
        (f"{max_gap + 1} frames to 1 s", max_gap + 1, fps, "left"),
        ("1 s to 10 s", fps + 1, 10 * fps, "left"),
        ("over 10 s", 10 * fps + 1, np.iinfo(np.int64).max, "left"),
    ]
    rows = ["| Gap length | Gaps | Handling |", "| --- | ---: | --- |"]
    for label, low, high, handling in bins:
        count = int(((lengths >= low) & (lengths <= high)).sum())
        rows.append(f"| {label} | {count:,} | {handling} |")
    rows += [
        "",
        f"Duplicate rows dropped: {sum(h.clean.duplicates_dropped for h in halves):,}. "
        f"Rows filled by interpolation: {sum(h.clean.rows_interpolated for h in halves):,}. "
        f"Source records skipped: {sum(h.records_skipped for h in halves):,}.",
    ]
    return rows
