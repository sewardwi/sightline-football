"""End-to-end SoccerTrack v2 ingest on tiny files: Parquet per half, events per match, report."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sightline.config import load_config
from sightline.data.soccertrack.download import allow_patterns
from sightline.data.soccertrack.ingest import events_path, find_halves, ingest
from sightline.data.tracks import TRACK_SCHEMA, half_path, read_half


@pytest.fixture
def raw_dir(
    tmp_path: Path,
    gsr_writer: Callable[..., Path],
    bas_writer: Callable[..., Path],
    action: Callable[..., dict[str, Any]],
) -> Path:
    raw = tmp_path / "raw"
    for suffix, sequence_id in (("1st", "901"), ("2nd", "902")):
        objects = []
        for frame in range(20):
            objects.append((frame, 1, "player", "9", "left", 11, 0.1 * frame, 0.0))
            if not 5 <= frame <= 7:  # a 3-frame gap, filled by interpolation
                objects.append((frame, 2, "player", "4", "right", 22, 60.0, 1.0))  # off the pitch
            if frame % 10 != 9:  # 1-frame gaps
                objects.append((frame, 3, "referee", "", None, None, -5.0, -5.0))
        gsr_writer(
            raw / "gsr" / "900001" / f"900001_{suffix}.json", objects, sequence_id, seq_length=25
        )
    bas_writer(
        raw / "bas" / "900001" / "900001_12_class_events.json",
        "900001",
        [action(1, 3), action(2, 4, "FREE KICK")],
    )
    return raw


def test_ingest_writes_tracks_events_and_report(raw_dir: Path, tmp_path: Path) -> None:
    parquet, reports = tmp_path / "parquet", tmp_path / "reports"
    result = ingest(load_config(), raw_dir, parquet, reports)

    assert [(h.match_id, h.half) for h in result.halves] == [("900001", 1), ("900001", 2)]
    tracks = read_half(half_path(parquet, "900001", 1))
    assert dict(tracks.schema) == TRACK_SCHEMA
    assert tracks.filter(pl.col("track_id") == 2).height == 20  # 17 read + 3 interpolated
    assert tracks["interpolated"].sum() == 3 + 1  # track 2's gap and track 3's 1-frame gap

    first = result.halves[0]
    assert (first.half_frames, first.first_frame, first.last_frame, first.frame_holes) == (
        25,
        0,
        19,
        0,
    )
    assert first.tracks_per_role == {
        "player": 2,
        "goalkeeper": 0,
        "referee": 1,
        "assistant_referee": 0,
        "other": 0,
    }
    assert first.median_per_frame["referee"] == 1
    # 20 + 20 + 19 rows (track 3's last frame is missing, not a gap); track 2 is off the pitch.
    assert first.off_pitch_share == pytest.approx(20 / 59)

    events = pl.read_parquet(events_path(parquet, "900001"))
    assert events.select("half", "frame", "label").rows() == [(1, 3, "PASS"), (2, 4, "FREE KICK")]

    report = result.report_path.read_text()
    assert result.report_path == reports / "ingest_report_soccertrack.md"
    assert report.startswith("# Ingest report: SoccerTrack v2")
    assert "Official tracks across all halves: **2**." in report
    assert "| 900001 | 1 | 25 | 20 | 0 to 19 | 0 |" in report
    assert "| 3 frames | 2 | filled |" in report


def test_ingest_can_select_matches(raw_dir: Path, tmp_path: Path) -> None:
    assert find_halves(raw_dir, ["123"]) == []
    with pytest.raises(FileNotFoundError, match="sightline download soccertrack"):
        ingest(load_config(), raw_dir, tmp_path / "p", tmp_path / "r", matches=["123"])


def test_download_patterns_default_to_every_match() -> None:
    patterns = allow_patterns([], [])
    assert "gsr/*/*" in patterns
    assert "bas/*/*" in patterns
    assert not any(p.startswith("videos/") for p in patterns)
    selected = allow_patterns(["117093"], ["117093"])
    assert "gsr/117093/*" in selected
    assert "videos/117093/*" in selected
    assert "gsr/*/*" not in selected
