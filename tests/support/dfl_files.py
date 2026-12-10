"""DFL: small files with the exact shape of the real ones (see docs/DATA_NOTES.md, DFL).

A tiny match: home club H and guest club G with one goalkeeper and one outfield player
each, a referee and two assistants. Times in the position file are UTC, as in the real
files; times in the event file carry a +02:00 offset, also as in the real files.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from xml.sax.saxutils import quoteattr

MATCH_ID = "DFL-MAT-TEST01"
HOME, GUEST = "DFL-CLU-00000H", "DFL-CLU-00000G"
HOME_KEEPER, HOME_PLAYER = "DFL-OBJ-0000H1", "DFL-OBJ-0000H2"
GUEST_KEEPER, GUEST_PLAYER = "DFL-OBJ-0000G1", "DFL-OBJ-0000G2"
REFEREE, ASSISTANT_1, ASSISTANT_2 = "DFL-OBJ-00REF0", "DFL-OBJ-00AR01", "DFL-OBJ-00AR02"
VIDEO_REFEREE = "DFL-OBJ-00VAR0"
BALL = "DFL-OBJ-0000XT"
START = {1: datetime(2023, 5, 27, 13, 30, 12, 600000, tzinfo=UTC)}
START[2] = START[1] + timedelta(hours=1)
FIRST_N = {1: 10000, 2: 100000}
SECTION = {1: "firstHalf", 2: "secondHalf"}
EVENT_TZ_OFFSET = timedelta(hours=2)


def _attrs(values: dict[str, object]) -> str:
    return " ".join(f"{k}={quoteattr(str(v))}" for k, v in values.items())


def write_match_info(path: Path, pitch: tuple[float, float] = (105.0, 68.0)) -> Path:
    def player(person: str, shirt: int, position: str | None) -> str:
        values: dict[str, object] = {
            "PersonId": person,
            "ShirtNumber": shirt,
            "FirstName": "Not",
            "LastName": "Read",
            "Starting": "true",
        }
        if position is not None:
            values["PlayingPosition"] = position
        return f"<Player {_attrs(values)} />"

    def team(team_id: str, role: str, players: Sequence[str]) -> str:
        return (
            f'<Team TeamId="{team_id}" TeamName="Club" Role="{role}"><Players>'
            + "".join(players)
            + "</Players><TrainerStaff/><OfficialStaff/></Team>"
        )

    referees = [
        (VIDEO_REFEREE, "videoReferee"),
        (ASSISTANT_1, "firstAssistant"),
        (ASSISTANT_2, "secondAssistant"),
        (REFEREE, "referee"),
        ("DFL-OBJ-004TH0", "fourthOfficial"),
    ]
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n<PutDataRequest>'
        "<MatchInformation>"
        f'<General MatchId="{MATCH_ID}" CompetitionId="DFL-COM-000001" HomeTeamId="{HOME}" '
        f'GuestTeamId="{GUEST}" MatchTitle="H:G" />'
        f'<Environment PitchX="{pitch[0]:.2f}" PitchY="{pitch[1]:.2f}" />'
        "<Teams>"
        + team(GUEST, "guest", [player(GUEST_KEEPER, 1, "TW"), player(GUEST_PLAYER, 9, "STZ")])
        + team(
            HOME,
            "home",
            [player(HOME_KEEPER, 30, "TW"), player(HOME_PLAYER, 7, None), player("X", 5, "IVL")],
        )
        + "</Teams><Referees>"
        + "".join(f'<Referee PersonId="{p}" Role="{r}" FirstName="Not" />' for p, r in referees)
        + "</Referees></MatchInformation></PutDataRequest>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return path


@dataclass
class FrameSetSpec:
    """One person's (or the ball's) positions in one half, from frame `first` onwards."""

    half: int
    team_id: str
    person_id: str
    xy: Sequence[tuple[float, float]]
    first: int = 0  # 0-based frame of the first position
    ball_codes: Sequence[tuple[int, int]] = field(default_factory=list)  # (status, possession)
    clock_skew_ms: int = 0  # added to every T, to break the clock


def standard_frame_sets(frames: int = 10) -> list[FrameSetSpec]:
    """Everyone tracked in every frame of both halves; guest on the left in half 1."""
    sets = []
    for half in (1, 2):
        sign = 1 if half == 1 else -1  # teams swap ends at half-time
        sets += [
            FrameSetSpec(half, "referee", ASSISTANT_1, [(20.0, -34.4)] * frames),
            FrameSetSpec(half, "referee", ASSISTANT_2, [(-20.0, 34.4)] * frames),
            FrameSetSpec(half, "referee", REFEREE, [(0.1 * f, 5.0) for f in range(frames)]),
            FrameSetSpec(half, GUEST, GUEST_KEEPER, [(-50.0 * sign, 0.0)] * frames),
            FrameSetSpec(half, GUEST, GUEST_PLAYER, [(-5.0 * sign, 2.0)] * frames),
            FrameSetSpec(half, HOME, HOME_KEEPER, [(50.0 * sign, 0.0)] * frames),
            FrameSetSpec(half, HOME, HOME_PLAYER, [(56.0 * sign, -1.0)] * frames),  # off pitch
            FrameSetSpec(
                half,
                "BALL",
                BALL,
                [(0.0, 0.0)] * frames,
                ball_codes=[
                    (1 if f < frames - 2 else 0, 2 if half == 1 else 1) for f in range(frames)
                ],
            ),
        ]
    return sets


def frame_time(half: int, frame: int) -> datetime:
    return START.get(half, START[1]) + timedelta(milliseconds=40 * frame)


def write_positions(
    path: Path, sets: Sequence[FrameSetSpec], pitch: tuple[float, float] = (105.0, 68.0)
) -> Path:
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>',
        "<PutDataRequest>",
        f'<Positions EventTime="{START[1].isoformat(timespec="milliseconds")}">',
        f'<MetaData MatchId="{MATCH_ID}" Type="pitch-size">',
        f'<PitchSize X="{pitch[0]:.2f}" Y="{pitch[1]:.2f}" />',
        "</MetaData>",
    ]
    for s in sets:
        lines.append(
            f'<FrameSet GameSection="{SECTION.get(s.half, "overtime")}" MatchId="{MATCH_ID}" '
            f'TeamId="{s.team_id}" PersonId="{s.person_id}">'
        )
        for i, (x, y) in enumerate(s.xy):
            frame = s.first + i
            t = frame_time(s.half, frame) + timedelta(milliseconds=s.clock_skew_ms)
            values: dict[str, object] = {
                "N": FIRST_N.get(s.half, 0) + frame,
                "T": t.isoformat(timespec="milliseconds"),
                "X": f"{x:.2f}",
                "Y": f"{y:.2f}",
            }
            if s.team_id == "BALL":
                status, possession = s.ball_codes[i]
                values |= {"Z": "0.00", "D": "0.00", "S": "0.00", "A": "0.00", "M": 1}
                values |= {"BallPossession": possession, "BallStatus": status}
            else:
                values |= {"D": "0.00", "S": "0.00", "A": "0.00", "M": 1}
            lines.append(f"<Frame {_attrs(values)}/>")
        lines.append("</FrameSet>")
    lines += ["</Positions>", "</PutDataRequest>"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def event_time(half: int, frame: float) -> str:
    """The EventTime of a moment, written with the event files' +02:00 offset."""
    t = START[half] + timedelta(milliseconds=40 * frame)
    return t.astimezone(timezone(EVENT_TZ_OFFSET)).isoformat(timespec="milliseconds")


def event(event_id: int, time: str, inner: str, **event_attrs: object) -> str:
    values = {"MatchId": MATCH_ID, "EventTime": time, "EventId": event_id} | event_attrs
    return f"<Event {_attrs(values)}>{inner}</Event>"


def kickoff(event_id: int, half: int, left: str, right: str) -> str:
    return event(
        event_id,
        event_time(half, 0),
        f'<KickOff TeamLeft="{left}" TeamRight="{right}" GameSection="{SECTION[half]}">'
        f'<Play Player="{GUEST_PLAYER}" Team="{GUEST}"><Pass/></Play></KickOff>',
        **{"X-Position": "52.50", "Y-Position": "34.00"},
    )


def standard_events() -> list[str]:
    return [
        kickoff(1, 1, GUEST, HOME),
        kickoff(2, 2, HOME, GUEST),
        event(
            3,
            event_time(1, 4),
            f'<Foul TeamFouler="{HOME}" Fouler="{HOME_PLAYER}" Fouled="{GUEST_PLAYER}" '
            f'TeamFouled="{GUEST}" FoulType="foul"/>',
        ),
        event(4, event_time(1, 5), "<Delete/>"),
    ]


def write_events(path: Path, events: Sequence[str]) -> Path:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n'
        '<PutDataRequest DataStatus="postmatch">\n' + "\n".join(events) + "\n</PutDataRequest>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return path


def file_name(kind: str, match_id: str = MATCH_ID) -> str:
    prefix = {
        "matchinformation": "DFL_02_01",
        "events_raw": "DFL_03_02",
        "positions_raw_observed": "DFL_04_03",
    }[kind]
    return f"{prefix}_{kind}_DFL-COM-000001_{match_id}.xml"


def write_match(raw_dir: Path, frames: int = 10) -> Path:
    """A whole tiny match in `raw_dir`, named like the figshare files."""
    write_match_info(raw_dir / file_name("matchinformation"))
    write_events(raw_dir / file_name("events_raw"), standard_events())
    write_positions(raw_dir / file_name("positions_raw_observed"), standard_frame_sets(frames))
    return raw_dir
