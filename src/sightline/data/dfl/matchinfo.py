"""Read a DFL match information file: teams, pitch size, and who each tracked person is.

The file is about 12 KB, so it is parsed whole. Names are never read: people are known
by their `PersonId` and role only. The layout is recorded in docs/DATA_NOTES.md (DFL).
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

GOALKEEPER_POSITION = "TW"  # DFL's PlayingPosition code for a goalkeeper (Torwart)

# Officials who can appear in the position data, by their Referee Role. The video
# referee and fourth official are listed in the file but never tracked.
_OFFICIAL_ROLES = {
    "referee": "referee",
    "firstAssistant": "assistant_referee",
    "secondAssistant": "assistant_referee",
}


@dataclass(frozen=True)
class Person:
    """Someone who may be tracked: a squad player or an on-pitch official."""

    person_id: str
    role: str  # a tracking-table role: player, goalkeeper, referee or assistant_referee
    team_id: str | None  # the club's TeamId; None for officials
    jersey: int | None


@dataclass(frozen=True)
class MatchInfo:
    match_id: str
    competition_id: str
    home_team_id: str
    guest_team_id: str
    pitch_length_m: float
    pitch_width_m: float
    people: dict[str, Person]  # by person_id


def read_match_info(path: Path) -> MatchInfo:
    """Parse one match information file."""
    root = ET.parse(path).getroot()
    info = root.find("MatchInformation")
    if info is None:
        raise ValueError(f"{path}: no MatchInformation element")
    general, environment = info.find("General"), info.find("Environment")
    if general is None or environment is None:
        raise ValueError(f"{path}: MatchInformation lacks General or Environment")

    people: dict[str, Person] = {}
    for team in info.iterfind("Teams/Team"):
        team_id = team.attrib["TeamId"]
        for player in team.iterfind("Players/Player"):
            position = player.attrib.get("PlayingPosition")
            person = Person(
                person_id=player.attrib["PersonId"],
                role="goalkeeper" if position == GOALKEEPER_POSITION else "player",
                team_id=team_id,
                jersey=_jersey(player.attrib.get("ShirtNumber")),
            )
            people[person.person_id] = person
    for referee in info.iterfind("Referees/Referee"):
        role = _OFFICIAL_ROLES.get(referee.attrib["Role"])
        if role is not None:
            person_id = referee.attrib["PersonId"]
            people[person_id] = Person(person_id, role, team_id=None, jersey=None)

    officials = sorted(p.role for p in people.values() if p.team_id is None)
    if officials != ["assistant_referee", "assistant_referee", "referee"]:
        raise ValueError(f"{path}: expected a referee and two assistants, found {officials}")

    return MatchInfo(
        match_id=general.attrib["MatchId"],
        competition_id=general.attrib["CompetitionId"],
        home_team_id=general.attrib["HomeTeamId"],
        guest_team_id=general.attrib["GuestTeamId"],
        pitch_length_m=float(environment.attrib["PitchX"]),
        pitch_width_m=float(environment.attrib["PitchY"]),
        people=people,
    )


def _jersey(value: str | None) -> int | None:
    """Shirt numbers 0-99 as ints; anything else is missing."""
    return int(value) if value is not None and value.isdigit() and int(value) <= 99 else None
