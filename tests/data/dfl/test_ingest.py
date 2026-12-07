"""End-to-end DFL ingest on a tiny match: tracks with officials, ball, events and the report."""

from pathlib import Path

import polars as pl
import pytest

from sightline.config import load_config
from sightline.data.dfl.events import EVENT_SCHEMA
from sightline.data.dfl.ingest import ball_path, events_path, find_matches, ingest
from sightline.data.dfl.positions import BALL_SCHEMA
from sightline.data.tracks import TRACK_SCHEMA, half_path, read_half
from support.dfl_files import MATCH_ID, REFEREE, file_name


def test_ingest_writes_tracks_ball_events_and_report(match_dir: Path, tmp_path: Path) -> None:
    parquet, reports = tmp_path / "parquet" / "dfl", tmp_path / "reports"
    seen = []
    result = ingest(load_config(), match_dir, parquet, reports, on_half=seen.append)

    assert [(h.match_id, h.half) for h in result.halves] == [(MATCH_ID, 1), (MATCH_ID, 2)]
    assert seen == list(result.halves)
    tracks = read_half(half_path(parquet, MATCH_ID, 1))
    assert dict(tracks.schema) == TRACK_SCHEMA
    referee = tracks.filter(pl.col("person_id") == REFEREE)
    assert referee["vx_mps"].drop_nulls().to_list() == pytest.approx([2.5] * 6)  # 0.1 m/frame

    first = result.halves[0]
    assert (first.half_frames, first.frames_with_people, first.frame_holes) == (10, 10, 0)
    assert first.min_per_frame["referee"] == first.max_per_frame["referee"] == 1
    assert first.min_per_frame["assistant_referee"] == 2
    assert first.tracks_per_role["goalkeeper"] == 2

    ball = pl.read_parquet(ball_path(parquet, MATCH_ID, 2))
    assert dict(ball.cast(BALL_SCHEMA).schema) == BALL_SCHEMA  # type: ignore[arg-type]
    assert ball.height == 10
    events = pl.read_parquet(events_path(parquet, MATCH_ID)).cast(EVENT_SCHEMA)  # type: ignore[arg-type]
    assert events["label"].to_list() == ["KickOff", "Foul", "KickOff"]

    summary = result.matches[0]
    assert (summary.deleted, summary.event_counts["Foul"], summary.competition_id) == (
        1,
        1,
        "DFL-COM-000001",
    )
    report = result.report_path.read_text()
    assert result.report_path == reports / "ingest_report_dfl.md"
    assert report.startswith("# Ingest report: DFL open data (Bassek et al. 2025)")
    assert f"| {MATCH_ID} | DFL-COM-000001 | 1 | 1 | 2 |" in report
    assert "Official tracks across all halves: **6**." in report
    assert f"| {MATCH_ID} | 1 | 10 | 80.0% |" in report


def test_find_matches_selects_and_needs_all_three_files(match_dir: Path, tmp_path: Path) -> None:
    assert [m.match_id for m in find_matches(match_dir, ["TEST01"])] == [MATCH_ID]
    assert find_matches(match_dir, ["OTHER1"]) == []
    with pytest.raises(FileNotFoundError, match="sightline download dfl"):
        ingest(load_config(), match_dir, tmp_path / "p", tmp_path / "r", matches=["OTHER1"])
    (match_dir / file_name("events_raw")).unlink()
    with pytest.raises(FileNotFoundError, match="events_raw"):
        find_matches(match_dir)


def test_rejects_a_pitch_unlike_the_config(match_dir: Path, tmp_path: Path) -> None:
    info = match_dir / file_name("matchinformation")
    info.write_text(info.read_text().replace('PitchX="105.00"', 'PitchX="100.00"'))
    with pytest.raises(ValueError, match="pitch"):
        ingest(load_config(), match_dir, tmp_path / "p", tmp_path / "r")
