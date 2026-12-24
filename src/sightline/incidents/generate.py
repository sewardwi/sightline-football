"""`sightline candidates`: candidates from the DFL halves that track officials.

Reads data/parquet/dfl/ and writes data/sightline.db and reports/candidates_report.md.
Only halves whose tracking includes the referee give candidates, since an incident no
official is tracked for can't be scored; in the DFL open data that is the two Bundesliga
matches. For each such half: tackle, foul and handball candidates from the events
(`incidents.dfl`) and proximity candidates from the tracking (`incidents.candidates`).
Then, across every half,
duplicates are merged, the tagging queue is ranked (`incidents.ranking`), and the store is
rewritten.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from sightline import __version__
from sightline.config import Config, config_hash
from sightline.data.datasets import Dataset
from sightline.data.dfl.events import EVENT_SCHEMA
from sightline.data.dfl.ingest import ball_path, events_path
from sightline.data.tracks import HalfTrack, half_path
from sightline.incidents.candidates import Roster, deduplicate, proximity_candidates
from sightline.incidents.dfl import Outcomes, dfl_candidates
from sightline.incidents.model import Candidate, Source
from sightline.incidents.ranking import interleave, rank_scores
from sightline.incidents.report import render_report
from sightline.incidents.search import Ball
from sightline.incidents.store import StoredCandidate, write_candidates

REPORT_NAME = "candidates_report.md"
HALVES = (1, 2)
_EVENTS_SUFFIX = "_events.parquet"


class NoOfficialsError(ValueError):
    """No ingested half tracks the referee, so no candidate could be scored."""


@dataclass(frozen=True)
class HalfCandidates:
    """One half's candidates before duplicates are merged, and what became of its events."""

    match_id: str
    half: int
    candidates: tuple[Candidate, ...]
    outcomes: Outcomes


@dataclass(frozen=True)
class CandidatesResult:
    stored: tuple[StoredCandidate, ...]  # by incident id: match, half and t0 order
    halves: tuple[HalfCandidates, ...]
    skipped: tuple[str, ...]  # matches with no half that tracks the referee
    merges: Counter[tuple[Source, Source]]
    db_path: Path
    report_path: Path

    @property
    def matches(self) -> tuple[str, ...]:
        """The matches candidates came from."""
        return tuple(dict.fromkeys(h.match_id for h in self.halves))


def generate(
    cfg: Config,
    parquet_dir: Path,
    db_path: Path,
    reports_dir: Path,
    on_half: Callable[[HalfCandidates], None] | None = None,
) -> CandidatesResult:
    """Generate, rank and store every candidate, then write the report.

    `parquet_dir` is the DFL Parquet folder (data/parquet/dfl/). Every half there that
    tracks the referee gives candidates. Raises FileNotFoundError if the folder holds no
    ingested matches, and NoOfficialsError if no half tracks the referee.
    """
    matches = find_matches(parquet_dir)
    if not matches:
        raise FileNotFoundError(f"no DFL Parquet under {parquet_dir}: run `sightline ingest dfl`")
    halves: list[HalfCandidates] = []
    skipped = []
    for match_id in matches:
        paths = [half_path(parquet_dir, match_id, half) for half in HALVES]
        usable = [path for path in paths if path.exists() and tracks_referee(path)]
        if not usable:
            skipped.append(match_id)
            continue
        events = pl.read_parquet(events_path(parquet_dir, match_id)).cast(EVENT_SCHEMA)  # type: ignore[arg-type]
        for path in usable:
            track = HalfTrack.read(path)
            found = half_candidates(
                track, ball_path(parquet_dir, match_id, track.half), events, cfg
            )
            halves.append(found)
            if on_half is not None:
                on_half(found)
    if not halves:
        raise NoOfficialsError(f"no DFL match under {parquet_dir} tracks the referee")

    pool = [c for h in halves for c in h.candidates]
    kept, merges = deduplicate(pool, cfg.frames(cfg.candidates.dedup_s))
    keys = [(c.source.priority, c.incident.match_id, c.zone) for c in kept]
    scores = rank_scores(interleave(keys, cfg.candidates.ranking.seed))
    info = {
        "candidates_generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "candidates_config_hash": config_hash(cfg),
        "candidates_sightline_version": __version__,
    }
    stored = write_candidates(db_path, Dataset.DFL.value, kept, scores, info)

    result = CandidatesResult(
        stored=tuple(stored),
        halves=tuple(halves),
        skipped=tuple(skipped),
        merges=merges,
        db_path=db_path,
        report_path=reports_dir / REPORT_NAME,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    result.report_path.write_text(render_report(result, cfg), encoding="utf-8")
    return result


def half_candidates(
    track: HalfTrack, ball: Path, events: pl.DataFrame, cfg: Config
) -> HalfCandidates:
    """Every candidate in one half, from its events and its tracking, before de-duplication."""
    half_ball = read_ball(ball, track)
    roster = Roster.of(track)
    found, outcomes = dfl_candidates(track, roster, half_ball, events, cfg)
    found += proximity_candidates(track, roster, half_ball.alive, cfg)
    return HalfCandidates(track.match_id, track.half, tuple(found), outcomes)


def find_matches(parquet_dir: Path) -> list[str]:
    """Ingested DFL matches, by their events files, in match order."""
    return sorted(
        p.name.removesuffix(_EVENTS_SUFFIX) for p in parquet_dir.glob(f"*{_EVENTS_SUFFIX}")
    )


def tracks_referee(path: Path) -> bool:
    """Whether a half's tracking table includes the referee."""
    referee = pl.scan_parquet(path).filter(pl.col("role").cast(pl.String) == "referee")
    return bool(referee.select(pl.len()).collect().item() > 0)


def read_ball(ball: Path, track: HalfTrack) -> Ball:
    """The half's ball, indexed by frame from 0 to the tracking's last frame.

    Frames the ball table doesn't cover are untracked (NaN) and dead. In the full DFL data
    the ball is tracked in every frame; a 30 s clip's ball starts mid-half.
    """
    table = pl.read_parquet(ball).filter(pl.col("half") == track.half)
    n_frames = max(int(track.table["frame"].max()), int(table["frame"].max())) + 1  # type: ignore[arg-type]
    frames = table["frame"].to_numpy()
    xyz_m = np.full((n_frames, 3), np.nan)
    xyz_m[frames] = table.select("x_m", "y_m", "z_m").cast(pl.Float64).to_numpy()
    alive = np.zeros(n_frames, dtype=bool)
    alive[frames] = table["alive"].to_numpy()
    return Ball(xyz_m, alive)
