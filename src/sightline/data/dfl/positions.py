"""Stream a DFL position file into tracking rows and a ball table.

A match's position file is about 400 MB of XML: one `<FrameSet>` per person (or the
ball) per half, each holding one `<Frame N T X Y ...>` per frame. It is streamed with
`iterparse` and every element is cleared once read, so memory stays at the size of the
output arrays. Python's bundled expat (2.4.1+) refuses entity-expansion attacks, and
ElementTree never fetches external entities. The layout is recorded in
docs/DATA_NOTES.md (DFL); anything that doesn't match it raises.
"""

import xml.etree.ElementTree as ET
from array import array
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from sightline.data.dfl.matchinfo import MatchInfo
from sightline.data.tracks import RAW_SCHEMA, TEAMS

HALF_BY_SECTION = {"firstHalf": 1, "secondHalf": 2}
OFFICIALS_TEAM_ID = "referee"  # the FrameSet TeamId shared by the referee and assistants
BALL_TEAM_ID = "BALL"
_CLOCK_TOLERANCE = timedelta(milliseconds=1)  # T is written to the millisecond

# DFL's ball codes, as found in every match: BallStatus 1 in play, 0 dead;
# BallPossession 1 home, 2 guest (see docs/DATA_NOTES.md, DFL).
_BALL_ALIVE, _BALL_DEAD = 1, 0
_POSSESSION_HOME, _POSSESSION_GUEST = 1, 2

BALL_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String(),
    "half": pl.Int8(),
    "frame": pl.Int32(),
    "x_m": pl.Float32(),
    "y_m": pl.Float32(),
    "z_m": pl.Float32(),
    "alive": pl.Boolean(),
    "possession": pl.Enum(TEAMS),  # the side of the team in possession
}


@dataclass(frozen=True)
class HalfClock:
    """How one half's DFL frame numbers (`N`) and times map to tracking-table frames."""

    half: int
    first_n: int  # N of tracking-table frame 0
    last_n: int
    start_time: datetime  # T of frame 0, timezone-aware
    frame_s: float

    @property
    def n_frames(self) -> int:
        return self.last_n - self.first_n + 1

    def frame_of_n(self, n: int) -> int | None:
        """The 0-based frame for DFL frame number `n`, or None if it's outside this half."""
        return n - self.first_n if self.first_n <= n <= self.last_n else None

    def frame_at(self, time: datetime) -> int | None:
        """The nearest frame to `time`, or None if that's outside this half."""
        frame = round((time - self.start_time).total_seconds() / self.frame_s)
        return frame if 0 <= frame < self.n_frames else None


@dataclass(frozen=True)
class PositionsRead:
    """Everything in one match's position file.

    `people` has a row per tracked person per frame: half, frame, track_id, person_id,
    team_id (the FrameSet's TeamId: a club, or "referee" for officials), x_m, y_m.
    `ball` has a row per frame: half, frame, x_m, y_m, z_m, and the raw DFL `status` and
    `possession` codes.
    """

    match_id: str
    pitch_length_m: float
    pitch_width_m: float
    clocks: dict[int, HalfClock]
    people: pl.DataFrame
    ball: pl.DataFrame


@dataclass
class _FrameSet:
    half: int
    team_id: str
    person_id: str
    frames: int = 0
    first_n: int = -1
    last_n: int = -1
    first_t: str = ""
    last_t: str = ""


@dataclass
class _Buffers:
    set_index: array[int] = field(default_factory=lambda: array("i"))
    n: array[int] = field(default_factory=lambda: array("i"))
    x: array[float] = field(default_factory=lambda: array("f"))
    y: array[float] = field(default_factory=lambda: array("f"))
    z: array[float] = field(default_factory=lambda: array("f"))
    status: array[int] = field(default_factory=lambda: array("b"))
    possession: array[int] = field(default_factory=lambda: array("b"))


def read_positions(path: Path, fps: int) -> PositionsRead:
    """Stream one match's position file. Frames must be 1/fps apart in every FrameSet."""
    sets: list[_FrameSet] = []
    people, ball = _Buffers(), _Buffers()
    match_id: str | None = None
    pitch: tuple[float, float] | None = None
    current: _FrameSet | None = None
    is_ball = False

    for event, el in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            if el.tag == "FrameSet":
                current = _frame_set(path, el.attrib)
                is_ball = current.team_id == BALL_TEAM_ID
                sets.append(current)
            continue
        if el.tag == "Frame":
            if current is None:
                raise ValueError(f"{path}: a Frame outside any FrameSet")
            a = el.attrib
            n = int(a["N"])
            if current.frames == 0:
                current.first_n, current.first_t = n, a["T"]
            current.last_n, current.last_t = n, a["T"]
            current.frames += 1
            buffers = ball if is_ball else people
            buffers.set_index.append(len(sets) - 1)
            buffers.n.append(n)
            buffers.x.append(float(a["X"]))
            buffers.y.append(float(a["Y"]))
            if is_ball:
                buffers.z.append(float(a["Z"]))
                buffers.status.append(int(a["BallStatus"]))
                buffers.possession.append(int(a["BallPossession"]))
            el.clear()
        elif el.tag == "FrameSet":
            current = None
            el.clear()
        elif el.tag == "PitchSize":
            pitch = (float(el.attrib["X"]), float(el.attrib["Y"]))
        elif el.tag == "MetaData":
            match_id = el.attrib["MatchId"]

    if match_id is None or pitch is None:
        raise ValueError(f"{path}: no MetaData with a MatchId and PitchSize")
    clocks = _half_clocks(path, sets, 1 / fps)
    for s in sets:
        if s.team_id != BALL_TEAM_ID:
            continue
        clock = clocks[s.half]
        if (s.first_n, s.last_n, s.frames) != (clock.first_n, clock.last_n, clock.n_frames):
            raise ValueError(f"{path}: the ball isn't tracked in every frame of half {s.half}")
    if sorted(s.half for s in sets if s.team_id == BALL_TEAM_ID) != sorted(clocks):
        raise ValueError(f"{path}: expected one ball FrameSet per half")

    return PositionsRead(
        match_id=match_id,
        pitch_length_m=pitch[0],
        pitch_width_m=pitch[1],
        clocks=clocks,
        people=_people_table(sets, people, clocks),
        ball=_ball_table(sets, ball, clocks),
    )


def _frame_set(path: Path, attrib: dict[str, str]) -> _FrameSet:
    section = attrib["GameSection"]
    if section not in HALF_BY_SECTION:
        raise ValueError(f"{path}: unknown GameSection {section!r}")
    return _FrameSet(HALF_BY_SECTION[section], attrib["TeamId"], attrib["PersonId"])


def _half_clocks(path: Path, sets: list[_FrameSet], frame_s: float) -> dict[int, HalfClock]:
    """Each half's frame-0 number and time, checking every FrameSet runs on that clock."""
    clocks = {}
    for half in sorted({s.half for s in sets if s.frames}):
        in_half = [s for s in sets if s.half == half and s.frames]
        first = min(in_half, key=lambda s: s.first_n)
        clock = HalfClock(
            half=half,
            first_n=first.first_n,
            last_n=max(s.last_n for s in in_half),
            start_time=datetime.fromisoformat(first.first_t),
            frame_s=frame_s,
        )
        for s in in_half:
            for n, t in ((s.first_n, s.first_t), (s.last_n, s.last_t)):
                expected = clock.start_time + timedelta(seconds=(n - clock.first_n) * frame_s)
                if abs(datetime.fromisoformat(t) - expected) > _CLOCK_TOLERANCE:
                    raise ValueError(
                        f"{path}: frame {n} of {s.person_id} is at {t}, but frames 1/"
                        f"{round(1 / frame_s)} s apart from {first.first_t} put it at "
                        f"{expected.isoformat()}"
                    )
        clocks[half] = clock
    return clocks


def _people_table(
    sets: list[_FrameSet], buffers: _Buffers, clocks: dict[int, HalfClock]
) -> pl.DataFrame:
    # track_id: per half, people numbered from 1 in the order they first appear.
    track_ids: dict[tuple[int, str], int] = {}
    for s in sets:
        if s.team_id != BALL_TEAM_ID and (s.half, s.person_id) not in track_ids:
            track_ids[(s.half, s.person_id)] = 1 + sum(1 for h, _ in track_ids if h == s.half)
    lookup = pl.DataFrame(
        {
            "set_index": np.arange(len(sets), dtype=np.int32),
            "half": [s.half for s in sets],
            "track_id": [track_ids.get((s.half, s.person_id), 0) for s in sets],
            "person_id": [s.person_id for s in sets],
            "team_id": [s.team_id for s in sets],
            "first_n": [clocks[s.half].first_n if s.frames else 0 for s in sets],
        },
        schema_overrides={"half": pl.Int8, "track_id": pl.Int32, "first_n": pl.Int32},
    )
    rows = pl.DataFrame(
        {
            "set_index": np.frombuffer(buffers.set_index, dtype=np.int32),
            "n": np.frombuffer(buffers.n, dtype=np.int32),
            "x_m": np.frombuffer(buffers.x, dtype=np.float32),
            "y_m": np.frombuffer(buffers.y, dtype=np.float32),
        }
    )
    return (
        rows.join(lookup, on="set_index", how="left")
        .with_columns((pl.col("n") - pl.col("first_n")).alias("frame"))
        .select("half", "frame", "track_id", "person_id", "team_id", "x_m", "y_m")
    )


def _ball_table(
    sets: list[_FrameSet], buffers: _Buffers, clocks: dict[int, HalfClock]
) -> pl.DataFrame:
    set_index = np.frombuffer(buffers.set_index, dtype=np.int32)
    halves = np.array([s.half for s in sets], dtype=np.int8)[set_index]
    first_n = np.array([clocks[h].first_n for h in halves.tolist()], dtype=np.int32)
    return pl.DataFrame(
        {
            "half": halves,
            "frame": np.frombuffer(buffers.n, dtype=np.int32) - first_n,
            "x_m": np.frombuffer(buffers.x, dtype=np.float32),
            "y_m": np.frombuffer(buffers.y, dtype=np.float32),
            "z_m": np.frombuffer(buffers.z, dtype=np.float32),
            "status": np.frombuffer(buffers.status, dtype=np.int8),
            "possession": np.frombuffer(buffers.possession, dtype=np.int8),
        }
    )


def build_tracks(
    positions: PositionsRead, half: int, info: MatchInfo, sides: tuple[str, str]
) -> pl.DataFrame:
    """One half's people as a raw tracking table (`RAW_SCHEMA`).

    Role and jersey come from the match information file. `sides` is the (left, right)
    pair of club TeamIds for this half, from the kick-off event; the goalkeepers'
    positions must agree with it.
    """
    if set(sides) != {info.home_team_id, info.guest_team_id} or len(set(sides)) != 2:
        raise ValueError(f"{positions.match_id} half {half}: sides {sides} aren't the two teams")
    people = positions.people.filter(pl.col("half") == half)
    roster = pl.DataFrame(
        {
            "person_id": list(info.people),
            "role": [p.role for p in info.people.values()],
            "club_id": [p.team_id for p in info.people.values()],
            "jersey": [p.jersey for p in info.people.values()],
        },
        schema_overrides={"club_id": pl.String, "jersey": pl.Int8},
    )
    df = people.join(roster, on="person_id", how="left")
    unknown = df.filter(pl.col("role").is_null())["person_id"].unique().sort().to_list()
    if unknown:
        raise ValueError(f"{positions.match_id}: tracked people missing from match info: {unknown}")
    expected_team = pl.coalesce(pl.col("club_id"), pl.lit(OFFICIALS_TEAM_ID))
    mismatched = df.filter(pl.col("team_id") != expected_team)["person_id"].unique().to_list()
    if mismatched:
        raise ValueError(
            f"{positions.match_id}: FrameSet TeamId disagrees with match info for {mismatched}"
        )

    left, right = sides
    side = {left: "left", right: "right"}
    df = df.with_columns(
        pl.lit(positions.match_id).alias("match_id"),
        pl.col("club_id").replace_strict(side, default=None).alias("team"),
    ).select(list(RAW_SCHEMA))
    tracks = df.cast(RAW_SCHEMA)  # type: ignore[arg-type]
    _check_sides(tracks, positions.match_id, half)
    return tracks


def _check_sides(tracks: pl.DataFrame, match_id: str, half: int) -> None:
    keepers = (
        tracks.filter(pl.col("role") == "goalkeeper").group_by("team").agg(pl.col("x_m").mean())
    )
    mean_x = dict(keepers.iter_rows())
    if not (mean_x.get("left", 0.0) < 0 < mean_x.get("right", 0.0)):
        raise ValueError(
            f"{match_id} half {half}: goalkeepers' mean x {mean_x} doesn't match the "
            "kick-off event's left and right teams"
        )


def build_ball(
    positions: PositionsRead, half: int, info: MatchInfo, sides: tuple[str, str]
) -> pl.DataFrame:
    """One half's ball table (`BALL_SCHEMA`), with possession as a pitch side."""
    ball = positions.ball.filter(pl.col("half") == half)
    bad_status = set(ball["status"].unique()) - {_BALL_ALIVE, _BALL_DEAD}
    bad_possession = set(ball["possession"].unique()) - {_POSSESSION_HOME, _POSSESSION_GUEST}
    if bad_status or bad_possession:
        raise ValueError(
            f"{positions.match_id} half {half}: unknown BallStatus {sorted(bad_status)} "
            f"or BallPossession {sorted(bad_possession)}"
        )
    left, _right = sides
    home_side, guest_side = ("left", "right") if info.home_team_id == left else ("right", "left")
    table = ball.with_columns(
        pl.lit(positions.match_id).alias("match_id"),
        (pl.col("status") == _BALL_ALIVE).alias("alive"),
        pl.when(pl.col("possession") == _POSSESSION_HOME)
        .then(pl.lit(home_side))
        .otherwise(pl.lit(guest_side))
        .alias("possession"),
    ).select(list(BALL_SCHEMA))
    return table.cast(BALL_SCHEMA)  # type: ignore[arg-type]
