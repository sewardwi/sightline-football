"""DFL match information: roles from PlayingPosition and Referee Role, and no names."""

import dataclasses
from pathlib import Path

import pytest

from sightline.data.dfl.matchinfo import Person, read_match_info
from support.dfl_files import (
    ASSISTANT_1,
    ASSISTANT_2,
    GUEST,
    GUEST_KEEPER,
    GUEST_PLAYER,
    HOME,
    HOME_PLAYER,
    MATCH_ID,
    REFEREE,
    VIDEO_REFEREE,
    write_match_info,
)


def test_reads_teams_pitch_and_people(tmp_path: Path) -> None:
    info = read_match_info(write_match_info(tmp_path / "info.xml"))
    assert (info.match_id, info.home_team_id, info.guest_team_id) == (MATCH_ID, HOME, GUEST)
    assert (info.pitch_length_m, info.pitch_width_m) == (105.0, 68.0)
    assert info.people[GUEST_KEEPER] == Person(GUEST_KEEPER, "goalkeeper", GUEST, 1)
    assert info.people[GUEST_PLAYER] == Person(GUEST_PLAYER, "player", GUEST, 9)
    assert info.people[HOME_PLAYER].role == "player"  # no PlayingPosition: not a keeper


def test_officials_on_the_pitch_only(tmp_path: Path) -> None:
    info = read_match_info(write_match_info(tmp_path / "info.xml"))
    officials = {p.person_id: p.role for p in info.people.values() if p.team_id is None}
    assert officials == {
        REFEREE: "referee",
        ASSISTANT_1: "assistant_referee",
        ASSISTANT_2: "assistant_referee",
    }
    assert VIDEO_REFEREE not in info.people


def test_names_are_not_kept() -> None:
    assert {f.name for f in dataclasses.fields(Person)} == {
        "person_id",
        "role",
        "team_id",
        "jersey",
    }


def test_rejects_a_match_without_both_assistants(tmp_path: Path) -> None:
    path = write_match_info(tmp_path / "info.xml")
    path.write_text(path.read_text().replace('Role="secondAssistant"', 'Role="observer"'))
    with pytest.raises(ValueError, match="two assistants"):
        read_match_info(path)
