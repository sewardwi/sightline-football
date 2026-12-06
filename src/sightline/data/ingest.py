"""`sightline ingest`: downloaded GSR halves and BAS events to Parquet, plus a report.

Each half is streamed, cleaned and written on its own, so memory stays at about one
half's table (under 1 GB) however many halves there are.
"""

import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from sightline.config import Config
from sightline.data.bas import BAS_LABELS, read_bas
from sightline.data.gsr import read_gsr
from sightline.data.tracks import ROLES, CleanStats, clean_tracks, half_path, read_half, write_half

_HALF_BY_SUFFIX = {"1st": 1, "2nd": 2}
REPORT_NAME = "ingest_report.md"


@dataclass(frozen=True)
class HalfSummary:
    """What one half looked like after ingest."""

    match_id: str
    half: int
    video_frames: int
    first_frame: int
    last_frame: int
    frames_with_people: int
    rows: int
    median_per_frame: dict[str, float]  # role -> median people per frame
    tracks_per_role: dict[str, int]
    off_pitch_share: float
    null_positions_skipped: int
    clean: CleanStats
    load_seconds: float

    @property
    def frame_holes(self) -> int:
        """Frames between the first and last with nobody in them."""
        return self.last_frame - self.first_frame + 1 - self.frames_with_people


@dataclass(frozen=True)
class IngestResult:
    halves: tuple[HalfSummary, ...]
    events: pl.DataFrame
    peak_memory_bytes: int
    report_path: Path


def find_halves(raw_dir: Path, matches: Sequence[str] = ()) -> list[tuple[str, int, Path]]:
    """Downloaded GSR files as (match_id, half, path), in match then half order."""
    found = []
    for path in sorted((raw_dir / "gsr").glob("*/*.json")):
        match_id, _, suffix = path.stem.rpartition("_")
        if suffix not in _HALF_BY_SUFFIX or path.parent.name != match_id:
            raise ValueError(f"unexpected GSR file name: {path}")
        if not matches or match_id in matches:
            found.append((match_id, _HALF_BY_SUFFIX[suffix], path))
    return found


def ingest(
    cfg: Config,
    raw_dir: Path,
    parquet_dir: Path,
    reports_dir: Path,
    matches: Sequence[str] = (),
    on_half: Callable[[HalfSummary], None] | None = None,
) -> IngestResult:
    """Ingest every downloaded half (or only `matches`) and write the report."""
    halves = find_halves(raw_dir, matches)
    if not halves:
        raise FileNotFoundError(f"no GSR files under {raw_dir / 'gsr'}: run `sightline download`")

    summaries = []
    for match_id, half, path in halves:
        summary = _ingest_half(path, match_id, half, cfg, parquet_dir)
        summaries.append(summary)
        if on_half is not None:
            on_half(summary)

    match_ids = sorted({match_id for match_id, _, _ in halves})
    events = pl.concat([_ingest_events(raw_dir, parquet_dir, m, cfg) for m in match_ids])

    result = IngestResult(
        halves=tuple(summaries),
        events=events,
        peak_memory_bytes=peak_memory_bytes(),
        report_path=reports_dir / REPORT_NAME,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    result.report_path.write_text(render_report(result, cfg), encoding="utf-8")
    return result


def events_path(parquet_dir: Path, match_id: str) -> Path:
    """Where one match's ball-action events live."""
    return parquet_dir / f"{match_id}_events.parquet"


def _ingest_events(raw_dir: Path, parquet_dir: Path, match_id: str, cfg: Config) -> pl.DataFrame:
    events = read_bas(
        raw_dir / "bas" / match_id / f"{match_id}_12_class_events.json", cfg.tracking.fps
    )
    events.write_parquet(events_path(parquet_dir, match_id), compression="zstd")
    return events


def _ingest_half(
    path: Path, match_id: str, half: int, cfg: Config, parquet_dir: Path
) -> HalfSummary:
    read = read_gsr(path, match_id, half)
    if read.info.frame_rate != cfg.tracking.fps:
        raise ValueError(
            f"{path}: frame rate {read.info.frame_rate}, config says {cfg.tracking.fps}"
        )
    video_frames, skipped = read.info.seq_length, read.null_positions_skipped
    cleaned, clean_stats = clean_tracks(read.table, cfg.tracking)
    out = half_path(parquet_dir, match_id, half)
    write_half(cleaned, out)
    del cleaned, read

    start = time.perf_counter()
    df = read_half(out)
    load_seconds = time.perf_counter() - start

    frames = df["frame"].unique()
    per_frame = df.group_by("frame", "role").len()
    median_per_frame = {}
    for role in ROLES:
        counts = per_frame.filter(pl.col("role") == role)["len"].to_numpy()
        padded = np.concatenate([counts, np.zeros(frames.len() - counts.size)])
        median_per_frame[role] = float(np.median(padded)) if padded.size else 0.0
    tracks = df.group_by("role").agg(pl.col("track_id").n_unique())
    tracks_per_role = dict.fromkeys(ROLES, 0) | dict(tracks.iter_rows())
    half_length, half_width = cfg.pitch.length_m / 2, cfg.pitch.width_m / 2
    off_pitch = (pl.col("x_m").abs() > half_length) | (pl.col("y_m").abs() > half_width)

    return HalfSummary(
        match_id=match_id,
        half=half,
        video_frames=video_frames,
        first_frame=int(frames.min()),  # type: ignore[arg-type]
        last_frame=int(frames.max()),  # type: ignore[arg-type]
        frames_with_people=frames.len(),
        rows=df.height,
        median_per_frame=median_per_frame,
        tracks_per_role=tracks_per_role,
        off_pitch_share=float(df.select(off_pitch.mean()).item()),
        null_positions_skipped=skipped,
        clean=clean_stats,
        load_seconds=load_seconds,
    )


def peak_memory_bytes() -> int:
    """Peak resident memory of this process so far."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux reports kilobytes


def render_report(result: IngestResult, cfg: Config) -> str:
    """The ingest report as Markdown."""
    halves = result.halves
    fps = cfg.tracking.fps
    lines = [
        "# Ingest report",
        "",
        f"Generated by `sightline ingest` on {date.today().isoformat()} from SoccerTrack v2 "
        f"revision `{cfg.dataset.revision[:12]}`: {len(halves)} halves, "
        f"{sum(h.rows for h in halves):,} rows. Peak memory "
        f"{result.peak_memory_bytes / 1e9:.2f} GB; slowest half to load from Parquet "
        f"{max(h.load_seconds for h in halves):.2f} s.",
        "",
        "## Frames and people per half",
        "",
        "Medians are people per frame over frames with anyone in them. Off pitch is the share "
        f"of positions outside the {cfg.pitch.length_m:g} x {cfg.pitch.width_m:g} m pitch.",
        "",
        "Span is the first to last frame with anyone in it; holes are empty frames inside it.",
        "",
        "| Match | Half | Video frames | Frames with people | Span | Holes | Rows "
        "| Players | Goalkeepers | Referees | Other | Off pitch | Load (s) |",
        "| --- | ---: | ---: | ---: | --- | " + " | ".join(["---:"] * 8) + " |",
    ]
    for h in halves:
        m = h.median_per_frame
        lines.append(
            f"| {h.match_id} | {h.half} | {h.video_frames:,} | {h.frames_with_people:,} "
            f"| {h.first_frame:,} to {h.last_frame:,} | {h.frame_holes} | {h.rows:,} "
            f"| {m['player']:g} | {m['goalkeeper']:g} | {m['referee']:g} | {m['other']:g} "
            f"| {h.off_pitch_share:.1%} | {h.load_seconds:.2f} |"
        )

    lines += [
        "",
        "## Tracks by role",
        "",
        "| Match | Half | Player | Goalkeeper | Referee | Other |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {h.match_id} | {h.half} | "
        + " | ".join(str(h.tracks_per_role[role]) for role in ROLES)
        + " |"
        for h in halves
    ]
    referee_tracks = sum(h.tracks_per_role["referee"] for h in halves)
    lines += ["", f"Referee tracks across all halves: **{referee_tracks}**."]

    lines += [
        "",
        "## Gaps within tracks",
        "",
        *_gap_table(halves, cfg.tracking.max_interp_gap_frames, fps),
    ]
    lines += [
        "",
        f"Duplicate rows dropped: {sum(h.clean.duplicates_dropped for h in halves):,}. "
        f"Rows filled by interpolation: {sum(h.clean.rows_interpolated for h in halves):,}. "
        f"Records skipped for a null position: {sum(h.null_positions_skipped for h in halves):,}.",
        "",
        "## Ball-action events",
        "",
        *_event_table(result.events),
        "",
    ]
    return "\n".join(lines)


def _gap_table(halves: Sequence[HalfSummary], max_gap: int, fps: int) -> list[str]:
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
    return rows


def _event_table(events: pl.DataFrame) -> list[str]:
    counts = events.group_by("match_id", "label").len()
    labels = list(BAS_LABELS)
    rows = [
        "| Match | " + " | ".join(label.title() for label in labels) + " | Total |",
        "| --- | " + " | ".join("---:" for _ in labels) + " | ---: |",
    ]
    for match_id in sorted(events["match_id"].unique()):
        by_label = dict(
            counts.filter(pl.col("match_id") == match_id).select("label", "len").iter_rows()
        )
        cells = [str(by_label.get(label, 0)) for label in labels]
        total = sum(by_label.values())
        rows.append(f"| {match_id} | " + " | ".join(cells) + f" | {total:,} |")
    return rows
