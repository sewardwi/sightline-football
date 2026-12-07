"""Load SoccerTrack v2 ball-action (BAS) events with half-relative frame numbers.

Each match's file is under 1 MB, so it is read whole. Only v1.1+ files are accepted: in
v1.0 `position` ran on the match clock, which would put every second-half event 45
minutes late. See docs/DATA_NOTES.md for the layout.
"""

import json
from pathlib import Path

import polars as pl

from sightline.data.tracks import TEAMS

BAS_LABELS = (
    "PASS",
    "DRIVE",
    "HEADER",
    "HIGH PASS",
    "OUT",
    "CROSS",
    "THROW IN",
    "SHOT",
    "BALL PLAYER BLOCK",
    "PLAYER SUCCESSFUL TACKLE",
    "FREE KICK",
    "GOAL",
)

EVENT_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String(),
    "half": pl.Int8(),
    "frame": pl.Int32(),
    "position_ms": pl.Int32(),
    "label": pl.Enum(BAS_LABELS),
    "team": pl.Enum(TEAMS),
    "person_id": pl.String(),  # the same identifier as the tracking table's person_id
}

_HALF_RELATIVE_CLOCK = "ms from the first frame of the half's released video"


def read_bas(path: Path, fps: int) -> pl.DataFrame:
    """Read one match's events. `frame` is 0-based within the half, like the tracking table."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("clock") != _HALF_RELATIVE_CLOCK:
        raise ValueError(f"{path}: expected clock {_HALF_RELATIVE_CLOCK!r} (release v1.1+)")
    if float(data["fps"]) != fps:
        raise ValueError(f"{path}: fps is {data['fps']}, config says {fps}")
    frame_ms = 1000 / fps

    rows = []
    for action in data["actions"]:
        half_text, _, _clock = str(action["gameTime"]).partition(" - ")
        label = action["label"]
        if label not in BAS_LABELS:
            raise ValueError(f"{path}: unknown label {label!r}")
        position_ms = int(action["position"])
        frame = int(action["frame"]) - 1
        if abs(frame - position_ms / frame_ms) > 1:
            raise ValueError(f"{path}: frame {frame + 1} doesn't match position {position_ms} ms")
        player_id = action.get("player_id")  # digits, the same ids as GSR's int player_id
        rows.append(
            {
                "match_id": str(data["match_id"]),
                "half": int(half_text),
                "frame": frame,
                "position_ms": position_ms,
                "label": label,
                "team": action.get("team"),
                "person_id": str(int(player_id)) if player_id not in (None, "") else None,
            }
        )
    return pl.DataFrame(rows, schema=EVENT_SCHEMA)
