"""DFL position files: frames per half, the shared clock, sides, roles and the ball."""

import dataclasses
from pathlib import Path

import polars as pl
import pytest

from sightline.data.dfl.matchinfo import MatchInfo, read_match_info
from sightline.data.dfl.positions import (
    BALL_SCHEMA,
    PositionsRead,
    build_ball,
    build_tracks,
    read_positions,
)
from sightline.data.tracks import RAW_SCHEMA
from support.dfl_files import (
    ASSISTANT_1,
    BALL,
    FIRST_N,
    GUEST,
    GUEST_KEEPER,
    GUEST_PLAYER,
    HOME,
    HOME_PLAYER,
    MATCH_ID,
    REFEREE,
    START,
    FrameSetSpec,
    standard_frame_sets,
    write_match_info,
    write_positions,
)


@pytest.fixture
def info(tmp_path: Path) -> MatchInfo:
    return read_match_info(write_match_info(tmp_path / "info.xml"))


@pytest.fixture
def positions(tmp_path: Path) -> PositionsRead:
    return read_positions(write_positions(tmp_path / "pos.xml", standard_frame_sets(10)), fps=25)


def test_clocks_number_frames_from_each_half_start(positions: PositionsRead) -> None:
    assert positions.match_id == MATCH_ID
    assert (positions.pitch_length_m, positions.pitch_width_m) == (105.0, 68.0)
    for half in (1, 2):
        clock = positions.clocks[half]
        assert (clock.first_n, clock.n_frames, clock.start_time) == (FIRST_N[half], 10, START[half])
    people = positions.people
    assert people["frame"].min() == 0
    assert people["frame"].max() == 9
    assert people.height == 2 * 7 * 10  # seven people, both halves; the ball is separate


def test_track_ids_follow_first_appearance(positions: PositionsRead) -> None:
    first_half = positions.people.filter(pl.col("half") == 1)
    ids = dict(first_half.select("person_id", "track_id").unique().iter_rows())
    assert ids[ASSISTANT_1] == 1
    assert ids[REFEREE] == 3
    assert ids[HOME_PLAYER] == 7


def test_a_late_starter_starts_at_its_own_frame(tmp_path: Path) -> None:
    sets = [*standard_frame_sets(10), FrameSetSpec(1, GUEST, "DFL-OBJ-SUB000", [(1.0, 1.0)] * 4, 6)]
    positions = read_positions(write_positions(tmp_path / "pos.xml", sets), fps=25)
    sub = positions.people.filter(pl.col("person_id") == "DFL-OBJ-SUB000")
    assert sub["frame"].to_list() == [6, 7, 8, 9]


def test_rejects_frames_off_the_shared_clock(tmp_path: Path) -> None:
    sets = standard_frame_sets(10)
    sets[0] = dataclasses.replace(sets[0], clock_skew_ms=40)
    with pytest.raises(ValueError, match="1/25 s apart"):
        read_positions(write_positions(tmp_path / "pos.xml", sets), fps=25)


def test_rejects_unknown_game_section(tmp_path: Path) -> None:
    sets = [*standard_frame_sets(10), FrameSetSpec(3, HOME, HOME_PLAYER, [(0.0, 0.0)])]
    with pytest.raises(ValueError, match="GameSection"):
        read_positions(write_positions(tmp_path / "pos.xml", sets), fps=25)


def test_rejects_a_ball_missing_frames(tmp_path: Path) -> None:
    sets = standard_frame_sets(10)
    ball = next(s for s in sets if s.person_id == BALL)
    ball.xy, ball.ball_codes = ball.xy[:9], ball.ball_codes[:9]
    with pytest.raises(ValueError, match="ball"):
        read_positions(write_positions(tmp_path / "pos.xml", sets), fps=25)


def test_build_tracks_gives_roles_sides_and_jerseys(
    positions: PositionsRead, info: MatchInfo
) -> None:
    tracks = build_tracks(positions, 1, info, (GUEST, HOME))
    assert dict(tracks.schema) == RAW_SCHEMA
    rows = {
        r[0]: r[1:]
        for r in tracks.filter(pl.col("frame") == 0)
        .select("person_id", "role", "team", "jersey")
        .iter_rows()
    }
    assert rows[GUEST_KEEPER] == ("goalkeeper", "left", 1)
    assert rows[GUEST_PLAYER] == ("player", "left", 9)
    assert rows[HOME_PLAYER] == ("player", "right", 7)
    assert rows[REFEREE] == ("referee", None, None)
    assert rows[ASSISTANT_1] == ("assistant_referee", None, None)
    assert tracks["match_id"].unique().to_list() == [MATCH_ID]


def test_sides_swap_at_half_time(positions: PositionsRead, info: MatchInfo) -> None:
    tracks = build_tracks(positions, 2, info, (HOME, GUEST))
    keeper = tracks.filter(pl.col("person_id") == GUEST_KEEPER)
    assert keeper["team"].unique().to_list() == ["right"]


def test_rejects_sides_the_goalkeepers_contradict(
    positions: PositionsRead, info: MatchInfo
) -> None:
    with pytest.raises(ValueError, match="goalkeepers"):
        build_tracks(positions, 1, info, (HOME, GUEST))


def test_rejects_someone_missing_from_match_info(tmp_path: Path, info: MatchInfo) -> None:
    sets = [*standard_frame_sets(10), FrameSetSpec(1, HOME, "DFL-OBJ-NOBODY", [(0.0, 0.0)])]
    positions = read_positions(write_positions(tmp_path / "pos.xml", sets), fps=25)
    with pytest.raises(ValueError, match="missing from match info"):
        build_tracks(positions, 1, info, (GUEST, HOME))


def test_build_ball_maps_status_and_possession(positions: PositionsRead, info: MatchInfo) -> None:
    first = build_ball(positions, 1, info, (GUEST, HOME))
    assert dict(first.schema) == BALL_SCHEMA
    assert first["alive"].to_list() == [True] * 8 + [False] * 2
    assert first["possession"].unique().to_list() == ["left"]  # code 2: the guest, on the left
    second = build_ball(positions, 2, info, (HOME, GUEST))
    assert second["possession"].unique().to_list() == ["left"]  # code 1: the home team


def test_build_ball_rejects_unknown_codes(tmp_path: Path, info: MatchInfo) -> None:
    sets = standard_frame_sets(10)
    ball = next(s for s in sets if s.person_id == BALL and s.half == 1)
    ball.ball_codes = [(1, 3)] * 10
    positions = read_positions(write_positions(tmp_path / "pos.xml", sets), fps=25)
    with pytest.raises(ValueError, match="BallPossession"):
        build_ball(positions, 1, info, (GUEST, HOME))
