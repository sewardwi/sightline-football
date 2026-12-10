"""Stream SoccerTrack v2 game-state (GSR) files into the raw tracking table.

Each half is about 2.7 GB of SoccerNet-COCO JSON, so it is streamed with ijson and
never loaded whole. The layout this parser expects is recorded in docs/DATA_NOTES.md;
anything that doesn't match it raises rather than being guessed at.
"""

from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ijson
import numpy as np
import polars as pl

from sightline.data.tracks import RAW_SCHEMA, ROLES, TEAMS

_ROLE_CODE = {role: i for i, role in enumerate(ROLES)}
_TEAM_CODE = {team: i for i, team in enumerate(TEAMS)}
_FRAME_DIGITS = 6


@dataclass(frozen=True)
class GsrInfo:
    """The `info` block of a GSR file."""

    sequence_id: str  # unique per half in v1.2, e.g. "903"
    seq_length: int  # video frames in the half
    frame_rate: float


@dataclass(frozen=True)
class GsrRead:
    """One half's object records as a raw tracking table, plus what was skipped."""

    info: GsrInfo
    table: pl.DataFrame
    null_positions_skipped: int


def read_gsr_info(path: Path) -> GsrInfo:
    """Read only the `info` block, which comes first in the file."""
    with path.open("rb") as f:
        info: dict[str, Any] | None = next(ijson.items(f, "info"), None)
    if info is None:
        raise ValueError(f"{path} has no `info` block")
    return GsrInfo(
        sequence_id=str(info["id"]),
        seq_length=int(info["seq_length"]),
        frame_rate=float(info["frame_rate"]),
    )


def read_gsr(path: Path, match_id: str, half: int) -> GsrRead:
    """Stream every `object` annotation of one half into the raw tracking table.

    Frame is the 0-based video frame, from the last six digits of `image_id` minus one.
    `person_id` is the record's integer `player_id` written as a string. Records with a
    null pitch position are skipped and counted.
    """
    info = read_gsr_info(path)
    prefix = "3" + info.sequence_id

    frames, tracks, player_ids = array("i"), array("i"), array("q")  # player_id: GSR's int
    roles, jerseys, teams = array("b"), array("b"), array("b")
    xs, ys = array("f"), array("f")
    skipped = 0

    with path.open("rb") as f:
        for ann in ijson.items(f, "annotations.item", use_float=True):
            if ann["supercategory"] != "object":
                continue
            pitch = ann["bbox_pitch"]
            if pitch is None or pitch["x_bottom_middle"] is None:
                skipped += 1
                continue
            image_id = ann["image_id"]
            if len(image_id) != len(prefix) + _FRAME_DIGITS or not image_id.startswith(prefix):
                raise ValueError(f"{path}: image_id {image_id!r} doesn't match prefix {prefix!r}")
            attrs = ann["attributes"]
            role = attrs["role"]
            if role not in _ROLE_CODE:
                raise ValueError(f"{path}: unknown role {role!r}")
            team = attrs.get("team")
            if team is not None and team not in _TEAM_CODE:
                raise ValueError(f"{path}: unknown team {team!r}")

            frames.append(int(image_id[-_FRAME_DIGITS:]) - 1)
            tracks.append(int(ann["track_id"]))
            player_id = attrs.get("player_id")
            player_ids.append(-1 if player_id is None else int(player_id))
            roles.append(_ROLE_CODE[role])
            jerseys.append(_jersey(attrs.get("jersey")))
            teams.append(-1 if team is None else _TEAM_CODE[team])
            xs.append(pitch["x_bottom_middle"])
            ys.append(pitch["y_bottom_middle"])

    n = len(frames)
    raw = pl.DataFrame(
        {
            "match_id": np.full(n, match_id),
            "half": np.full(n, half, dtype=np.int8),
            "frame": np.frombuffer(frames, dtype=np.int32),
            "track_id": np.frombuffer(tracks, dtype=np.int32),
            "person_id": np.frombuffer(player_ids, dtype=np.int64),
            "role": np.asarray(ROLES)[np.frombuffer(roles, dtype=np.int8)],
            "jersey": np.frombuffer(jerseys, dtype=np.int8),
            "team": np.asarray(("", *TEAMS))[np.frombuffer(teams, dtype=np.int8) + 1],
            "x_m": np.frombuffer(xs, dtype=np.float32),
            "y_m": np.frombuffer(ys, dtype=np.float32),
        }
    )
    table = raw.with_columns(
        pl.when(pl.col("person_id") >= 0).then(pl.col("person_id")).cast(pl.String),
        pl.when(pl.col("jersey") >= 0).then(pl.col("jersey")).alias("jersey"),
        pl.when(pl.col("team") != "").then(pl.col("team")).alias("team"),
    ).cast(RAW_SCHEMA)  # type: ignore[arg-type]
    return GsrRead(info=info, table=table, null_positions_skipped=skipped)


def _jersey(value: object) -> int:
    """Jersey numbers arrive as strings; anything that isn't 0-99 becomes missing (-1)."""
    text = str(value) if value is not None else ""
    return int(text) if text.isdigit() and int(text) <= 99 else -1
