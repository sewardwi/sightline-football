"""SoccerTrack v2 BAS loader: half-relative 0-based frames; loud failure on anything unexpected."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sightline.data.soccertrack.bas import EVENT_SCHEMA, read_bas


def test_reads_events_with_zero_based_frames(
    tmp_path: Path, bas_writer: Callable[..., Path], action: Callable[..., dict[str, Any]]
) -> None:
    path = bas_writer(
        tmp_path / "e.json",
        "900001",
        [action(1, 16), action(2, 19, "PLAYER SUCCESSFUL TACKLE", "right", None)],
    )
    events = read_bas(path, fps=25)
    assert dict(events.schema) == EVENT_SCHEMA
    assert events.select("half", "frame", "position_ms", "label", "team", "person_id").rows() == [
        (1, 16, 640, "PASS", "left", "7"),
        (2, 19, 760, "PLAYER SUCCESSFUL TACKLE", "right", None),
    ]


def test_rejects_match_clock_files(tmp_path: Path, bas_writer: Callable[..., Path]) -> None:
    path = bas_writer(tmp_path / "e.json", "m", [], clock="ms from match start")
    with pytest.raises(ValueError, match="clock"):
        read_bas(path, fps=25)


def test_rejects_unknown_label(
    tmp_path: Path, bas_writer: Callable[..., Path], action: Callable[..., dict[str, Any]]
) -> None:
    path = bas_writer(tmp_path / "e.json", "m", [action(1, 5, "Pass")])
    with pytest.raises(ValueError, match="unknown label"):
        read_bas(path, fps=25)


def test_rejects_frame_that_disagrees_with_position(
    tmp_path: Path, bas_writer: Callable[..., Path], action: Callable[..., dict[str, Any]]
) -> None:
    bad = action(1, 100) | {"frame": 50}
    path = bas_writer(tmp_path / "e.json", "m", [bad])
    with pytest.raises(ValueError, match="doesn't match"):
        read_bas(path, fps=25)


def test_rejects_other_frame_rates(tmp_path: Path, bas_writer: Callable[..., Path]) -> None:
    path = bas_writer(tmp_path / "e.json", "m", [])
    with pytest.raises(ValueError, match="fps"):
        read_bas(path, fps=30)
