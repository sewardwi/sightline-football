"""`sightline ingest dfl`: DFL positions, ball and events to Parquet, plus a report.

Reads data/raw/dfl/ and writes data/parquet/dfl/ and reports/ingest_report_dfl.md. For
each match and half it writes the shared tracking table (players, goalkeepers, the
referee and both assistant referees) as `{match_id}_{half}.parquet`, and the ball as
`{match_id}_{half}_ball.parquet`; each match's events go to `{match_id}_events.parquet`.
Matches are read one at a time, so memory stays at about one match (under 1 GB).
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sightline.config import Config
from sightline.data.datasets import Dataset, report_name
from sightline.data.dfl.download import FILE_NAME, match_id
from sightline.data.dfl.events import read_events, read_kickoff_sides
from sightline.data.dfl.matchinfo import read_match_info
from sightline.data.dfl.positions import build_ball, build_tracks, read_positions
from sightline.data.summary import (
    HalfSummary,
    gap_table,
    peak_memory_bytes,
    people_table,
    summarize_half,
    tracks_table,
)
from sightline.data.tracks import clean_tracks, half_path, write_half

REPORT_NAME = report_name(Dataset.DFL)
_KINDS = ("matchinformation", "events_raw", "positions_raw_observed")
# Event labels the report counts on their own (the ones duel and foul work needs).
REPORTED_LABELS = ("Foul", "TacklingGame", "FreeKick", "Caution", "Penalty")


@dataclass(frozen=True)
class MatchFiles:
    match_id: str
    info: Path
    events: Path
    positions: Path


@dataclass(frozen=True)
class MatchSummary:
    """What one match's ball and events looked like after ingest."""

    match_id: str
    competition_id: str
    ball_frames: dict[int, int]  # half -> frames
    ball_alive_share: dict[int, float]  # half -> share of frames with the ball in play
    event_counts: dict[str, int]  # label -> events
    events: int
    synced_events: int  # events with DFL's synchronised frame
    outside_halves: int
    deleted: int


@dataclass(frozen=True)
class IngestResult:
    halves: tuple[HalfSummary, ...]
    matches: tuple[MatchSummary, ...]
    peak_memory_bytes: int
    report_path: Path


def find_matches(raw_dir: Path, matches: Sequence[str] = ()) -> list[MatchFiles]:
    """Downloaded matches with all three files, in match order."""
    by_match: dict[str, dict[str, Path]] = {}
    for path in sorted(raw_dir.glob("DFL_*.xml")):
        found = FILE_NAME.match(path.name)
        if found is None:
            raise ValueError(f"unexpected DFL file name: {path}")
        by_match.setdefault(found["match_id"], {})[found[1]] = path
    wanted = {match_id(m) for m in matches}
    result = []
    for mid, files in sorted(by_match.items()):
        if wanted and mid not in wanted:
            continue
        missing = [kind for kind in _KINDS if kind not in files]
        if missing:
            raise FileNotFoundError(
                f"{mid} is missing its {', '.join(missing)} file: run `sightline download dfl`"
            )
        result.append(
            MatchFiles(
                mid, files["matchinformation"], files["events_raw"], files["positions_raw_observed"]
            )
        )
    return result


def ingest(
    cfg: Config,
    raw_dir: Path,
    parquet_dir: Path,
    reports_dir: Path,
    matches: Sequence[str] = (),
    on_half: Callable[[HalfSummary], None] | None = None,
) -> IngestResult:
    """Ingest every downloaded match (or only `matches`) and write the report.

    `raw_dir` and `parquet_dir` are this dataset's own folders (data/raw/dfl/ and
    data/parquet/dfl/).
    """
    found = find_matches(raw_dir, matches)
    if not found:
        raise FileNotFoundError(f"no DFL files under {raw_dir}: run `sightline download dfl`")

    halves: list[HalfSummary] = []
    summaries = []
    for files in found:
        match_halves, summary = _ingest_match(files, cfg, parquet_dir)
        for h in match_halves:
            if on_half is not None:
                on_half(h)
        halves += match_halves
        summaries.append(summary)

    result = IngestResult(
        halves=tuple(halves),
        matches=tuple(summaries),
        peak_memory_bytes=peak_memory_bytes(),
        report_path=reports_dir / REPORT_NAME,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    result.report_path.write_text(render_report(result, cfg), encoding="utf-8")
    return result


def ball_path(parquet_dir: Path, match_id: str, half: int) -> Path:
    """Where one half's ball table lives."""
    return parquet_dir / f"{match_id}_{half}_ball.parquet"


def events_path(parquet_dir: Path, match_id: str) -> Path:
    """Where one match's events live."""
    return parquet_dir / f"{match_id}_events.parquet"


def _ingest_match(
    files: MatchFiles, cfg: Config, parquet_dir: Path
) -> tuple[list[HalfSummary], MatchSummary]:
    info = read_match_info(files.info)
    positions = read_positions(files.positions, cfg.tracking.fps)
    for name, found_id in (("match information", info.match_id), ("positions", positions.match_id)):
        if found_id != files.match_id:
            raise ValueError(f"{files.match_id}: its {name} file is for {found_id}")
    sizes = {
        "position file": (positions.pitch_length_m, positions.pitch_width_m),
        "match information": (info.pitch_length_m, info.pitch_width_m),
        "config": (cfg.pitch.length_m, cfg.pitch.width_m),
    }
    if len(set(sizes.values())) != 1:
        raise ValueError(f"{files.match_id}: pitch sizes (length, width) disagree: {sizes}")
    sides = read_kickoff_sides(files.events)

    halves, ball_frames, alive_share = [], {}, {}
    for half, clock in sorted(positions.clocks.items()):
        if half not in sides:
            raise ValueError(f"{files.match_id}: no kick-off event names the sides in half {half}")
        raw = build_tracks(positions, half, info, sides[half])
        cleaned, stats = clean_tracks(raw, cfg.tracking)
        out = half_path(parquet_dir, files.match_id, half)
        write_half(cleaned, out)
        del raw, cleaned
        halves.append(summarize_half(out, files.match_id, half, clock.n_frames, stats, cfg))

        ball = build_ball(positions, half, info, sides[half])
        ball.write_parquet(ball_path(parquet_dir, files.match_id, half), compression="zstd")
        ball_frames[half] = ball.height
        alive_share[half] = float(ball["alive"].mean() or 0.0)  # type: ignore[arg-type]

    events = read_events(
        files.events,
        files.match_id,
        positions.clocks,
        positions.pitch_length_m,
        positions.pitch_width_m,
    )
    events.table.write_parquet(events_path(parquet_dir, files.match_id), compression="zstd")
    summary = MatchSummary(
        match_id=files.match_id,
        competition_id=info.competition_id,
        ball_frames=ball_frames,
        ball_alive_share=alive_share,
        event_counts=dict(Counter(events.table["label"].to_list())),
        events=events.table.height,
        synced_events=int(events.table["synced_frame"].is_not_null().sum()),
        outside_halves=events.outside_halves,
        deleted=events.deleted,
    )
    return halves, summary


def render_report(result: IngestResult, cfg: Config) -> str:
    """The DFL ingest report as Markdown."""
    halves, matches = result.halves, result.matches
    dfl = cfg.datasets.dfl
    lines = [
        "# Ingest report: DFL open data (Bassek et al. 2025)",
        "",
        f"Generated by `sightline ingest dfl` on {date.today().isoformat()} from figshare "
        f"article {dfl.figshare_article_id} version {dfl.figshare_version}: "
        f"{len(matches)} matches, {len(halves)} halves, {sum(h.rows for h in halves):,} rows. "
        f"Peak memory {result.peak_memory_bytes / 1e9:.2f} GB; slowest half to load from "
        f"Parquet {max(h.load_seconds for h in halves):.2f} s.",
        "",
        "## Frames and people per half",
        "",
        *people_table(halves, cfg, "Tracking frames"),
        "",
        "## Officials",
        "",
        "Officials per frame, fewest to most, over every frame with anyone tracked.",
        "",
        "| Match | Competition | Half | Referee | Assistant referees |",
        "| --- | --- | ---: | --- | --- |",
    ]
    competition = {m.match_id: m.competition_id for m in matches}
    for h in halves:
        lines.append(
            f"| {h.match_id} | {competition[h.match_id]} | {h.half} "
            f"| {_range(h, 'referee')} | {_range(h, 'assistant_referee')} |"
        )
    lines += [
        "",
        "## Tracks by role",
        "",
        *tracks_table(halves),
        "",
        "## Gaps within tracks",
        "",
        *gap_table(halves, cfg.tracking.max_interp_gap_frames, cfg.tracking.fps),
        "",
        "## Ball",
        "",
        "| Match | Half | Frames | Ball in play |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m in matches:
        lines += [
            f"| {m.match_id} | {half} | {frames:,} | {m.ball_alive_share[half]:.1%} |"
            for half, frames in sorted(m.ball_frames.items())
        ]
    headers = ["Fouls", "Tackling games", "Free kicks", "Cautions", "Penalties"]
    lines += [
        "",
        "## Events",
        "",
        "Synced is events with DFL's own synchronised frame. Outside is events logged at a "
        "time outside both halves' tracking (their `frame` is null). Deleted is `Delete` "
        "placeholders, which are dropped.",
        "",
        "| Match | " + " | ".join(headers) + " | All events | Synced | Outside | Deleted |",
        "| --- | " + " | ".join("---:" for _ in range(len(headers) + 4)) + " |",
    ]
    for m in matches:
        counts = " | ".join(str(m.event_counts.get(label, 0)) for label in REPORTED_LABELS)
        lines.append(
            f"| {m.match_id} | {counts} | {m.events:,} | {m.synced_events} "
            f"| {m.outside_halves} | {m.deleted} |"
        )
    return "\n".join([*lines, ""])


def _range(h: HalfSummary, role: str) -> str:
    low, high = h.min_per_frame[role], h.max_per_frame[role]
    return str(low) if low == high else f"{low} to {high}"
