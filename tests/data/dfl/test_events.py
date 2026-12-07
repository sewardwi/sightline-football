"""DFL events: frames from times in another time zone, centre-origin positions, all attributes."""

import json
from pathlib import Path

import pytest

from sightline.data.dfl.events import EVENT_SCHEMA, read_events, read_kickoff_sides
from sightline.data.dfl.positions import HalfClock, read_positions
from support.dfl_files import (
    FIRST_N,
    GUEST,
    GUEST_PLAYER,
    HOME,
    HOME_PLAYER,
    MATCH_ID,
    event,
    event_time,
    kickoff,
    standard_events,
    standard_frame_sets,
    write_events,
    write_positions,
)


@pytest.fixture
def clocks(tmp_path: Path) -> dict[int, HalfClock]:
    path = write_positions(tmp_path / "pos.xml", standard_frame_sets(100))
    return read_positions(path, fps=25).clocks


def _read(tmp_path: Path, events: list[str], clocks: dict[int, HalfClock]):  # type: ignore[no-untyped-def]
    return read_events(write_events(tmp_path / "ev.xml", events), MATCH_ID, clocks, 105.0, 68.0)


def test_frame_is_the_nearest_to_event_time_across_time_zones(
    tmp_path: Path, clocks: dict[int, HalfClock]
) -> None:
    read = _read(tmp_path, [event(7, event_time(2, 41.6), "<RefereeBall/>")], clocks)
    assert dict(read.table.schema) == EVENT_SCHEMA
    row = read.table.row(0, named=True)
    assert (row["half"], row["frame"], row["label"]) == (2, 42, "RefereeBall")


def test_keeps_every_attribute_and_nested_element(
    tmp_path: Path, clocks: dict[int, HalfClock]
) -> None:
    read = _read(tmp_path, standard_events(), clocks)
    foul = read.table.filter(read.table["label"] == "Foul").row(0, named=True)
    assert (foul["half"], foul["frame"], foul["detail"]) == (1, 4, None)
    attributes = json.loads(foul["attributes"])
    assert attributes["Foul"]["Fouler"] == HOME_PLAYER
    assert attributes["Foul"]["Fouled"] == GUEST_PLAYER
    kick = read.table.filter(read.table["label"] == "KickOff").row(0, named=True)
    assert kick["detail"] == "Play/Pass"
    assert json.loads(kick["attributes"])["Play"]["Player"] == GUEST_PLAYER


def test_positions_move_to_the_centre_origin(tmp_path: Path, clocks: dict[int, HalfClock]) -> None:
    read = _read(
        tmp_path,
        [event(9, event_time(1, 3), "<Run/>", **{"X-Position": "15.00", "Y-Position": "42.31"})],
        clocks,
    )
    row = read.table.row(0, named=True)
    assert (row["x_m"], row["y_m"]) == pytest.approx((-37.5, 8.31))


def test_dfl_frames_become_half_frames(tmp_path: Path, clocks: dict[int, HalfClock]) -> None:
    shot = event(
        11,
        event_time(1, 60),
        "<ShotAtGoal><ShotWide/></ShotAtGoal>",
        CalculatedFrame=FIRST_N[1] + 35,
        StartFrame=FIRST_N[1] + 30,
        EndFrame=FIRST_N[1] + 50,
    )
    row = _read(tmp_path, [shot], clocks).table.row(0, named=True)
    assert (row["frame"], row["synced_frame"], row["start_frame"], row["end_frame"]) == (
        60,
        35,
        30,
        50,
    )
    assert "CalculatedFrame" not in json.loads(row["attributes"])["Event"]


def test_drops_deletions_and_counts_events_outside_the_halves(
    tmp_path: Path, clocks: dict[int, HalfClock]
) -> None:
    early = event(12, event_time(1, -30), "<Substitution/>")
    read = _read(tmp_path, [*standard_events(), early], clocks)
    assert read.deleted == 1
    assert read.outside_halves == 1
    assert "Delete" not in read.table["label"].to_list()
    sub = read.table.filter(read.table["label"] == "Substitution").row(0, named=True)
    assert (sub["half"], sub["frame"]) == (None, None)


def test_rejects_another_matchs_event(tmp_path: Path, clocks: dict[int, HalfClock]) -> None:
    other = event(13, event_time(1, 1), "<Run/>").replace(MATCH_ID, "DFL-MAT-OTHER0")
    with pytest.raises(ValueError, match="belongs to"):
        _read(tmp_path, [other], clocks)


def test_rejects_a_synced_frame_in_the_other_half(
    tmp_path: Path, clocks: dict[int, HalfClock]
) -> None:
    shot = event(14, event_time(1, 5), "<ShotAtGoal/>", CalculatedFrame=FIRST_N[2] + 5)
    with pytest.raises(ValueError, match="CalculatedFrame is in half 2"):
        _read(tmp_path, [shot], clocks)


def test_kickoffs_name_each_halfs_sides(tmp_path: Path) -> None:
    path = write_events(
        tmp_path / "ev.xml",
        [kickoff(1, 1, GUEST, HOME), kickoff(2, 2, HOME, GUEST), event(3, "x", "<KickOff/>")],
    )
    assert read_kickoff_sides(path) == {1: (GUEST, HOME), 2: (HOME, GUEST)}
