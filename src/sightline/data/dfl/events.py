"""Read a DFL event file into an events table on the tracking table's frames.

Event files are under 1 MB, so they are parsed whole. Each `<Event>` holds one element
naming what happened (`Foul`, `TacklingGame`, `FreeKick`, ...), sometimes with nested
detail (`Play/Pass`). Every attribute is kept, as JSON, so later milestones can use
fields this module doesn't name.

`EventTime` is when the event was logged, not a synchronised time: it runs a median of
1 s, and up to about 7 s, behind DFL's own synchronised times. `frame` is therefore
only the nearest frame to `EventTime`; `synced_frame` is DFL's synchronised frame where
DFL gives one (shots and a few others). See docs/DATA_NOTES.md (DFL).
"""

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from sightline.data.dfl.positions import HALF_BY_SECTION, HalfClock

EVENT_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String(),
    "event_id": pl.Int64(),
    "half": pl.Int8(),  # from EventTime, else from a DFL frame below; null if neither fits
    "frame": pl.Int32(),  # nearest frame to EventTime; null if outside both halves
    "event_time": pl.Datetime("ms", "UTC"),
    "label": pl.String(),  # the event's element, e.g. "Foul"
    "detail": pl.String(),  # nested elements, e.g. "Play/Pass"; null if none
    "x_m": pl.Float32(),  # centre-origin metres, from X-Position; null if not given
    "y_m": pl.Float32(),
    "synced_frame": pl.Int32(),  # DFL's CalculatedFrame, where given
    "start_frame": pl.Int32(),  # DFL's StartFrame and EndFrame, given for some set pieces
    "end_frame": pl.Int32(),
    "attributes": pl.String(),  # JSON: {element name: {attribute: value as written}}
}

DELETED_LABEL = "Delete"  # an empty placeholder left where an event was deleted
_COLUMN_ATTRIBUTES = {
    "MatchId",
    "EventId",
    "EventTime",
    "X-Position",
    "Y-Position",
    "CalculatedFrame",
    "StartFrame",
    "EndFrame",
}


@dataclass(frozen=True)
class EventsRead:
    table: pl.DataFrame
    deleted: int  # `Delete` placeholders, dropped
    outside_halves: int  # events whose EventTime is outside both halves' tracking


def read_events(
    path: Path,
    match_id: str,
    clocks: Mapping[int, HalfClock],
    pitch_length_m: float,
    pitch_width_m: float,
) -> EventsRead:
    """Read one match's events onto the frames of its position file (`clocks`).

    Event positions are in metres from a pitch corner; they are shifted to the tracking
    table's centre origin with the pitch size from the position file.
    """
    rows = []
    deleted = 0
    for event in ET.parse(path).getroot().iterfind("Event"):
        a = event.attrib
        if a["MatchId"] != match_id:
            raise ValueError(f"{path}: event {a['EventId']} belongs to {a['MatchId']}")
        children = list(event)
        if len(children) != 1:
            raise ValueError(f"{path}: event {a['EventId']} has {len(children)} elements, not 1")
        (what,) = children
        if what.tag == DELETED_LABEL:
            deleted += 1
            continue

        time = datetime.fromisoformat(a["EventTime"]).astimezone(UTC)
        half, frame = _half_and_frame(time, clocks)
        frames = {}
        for column, attribute in (
            ("synced_frame", "CalculatedFrame"),
            ("start_frame", "StartFrame"),
            ("end_frame", "EndFrame"),
        ):
            frames[column], frame_half = _frame_of_n(a.get(attribute), clocks)
            if frame_half is not None and half is not None and frame_half != half:
                raise ValueError(
                    f"{path}: event {a['EventId']} is logged in half {half} but its "
                    f"{attribute} is in half {frame_half}"
                )
            half = half if half is not None else frame_half

        attributes = {"Event": {k: v for k, v in a.items() if k not in _COLUMN_ATTRIBUTES}}
        nested = []
        for element in what.iter():
            if element.tag in attributes:
                raise ValueError(f"{path}: event {a['EventId']} repeats <{element.tag}>")
            attributes[element.tag] = dict(element.attrib)
            if element is not what:
                nested.append(element.tag)
        rows.append(
            {
                "match_id": match_id,
                "event_id": int(a["EventId"]),
                "half": half,
                "frame": frame,
                "event_time": time,
                "label": what.tag,
                "detail": "/".join(nested) or None,
                "x_m": _shift(a.get("X-Position"), pitch_length_m),
                "y_m": _shift(a.get("Y-Position"), pitch_width_m),
                **frames,
                "attributes": json.dumps(attributes),
            }
        )
    table = pl.DataFrame(rows, schema=EVENT_SCHEMA).sort("event_time", "event_id")
    outside = table.filter(pl.col("frame").is_null()).height
    return EventsRead(table=table, deleted=deleted, outside_halves=outside)


def read_kickoff_sides(path: Path) -> dict[int, tuple[str, str]]:
    """Each half's (left, right) club TeamIds, from its kick-off event."""
    sides = {}
    for kickoff in ET.parse(path).getroot().iterfind("Event/KickOff"):
        section = kickoff.attrib.get("GameSection")  # only a half's first kick-off has one
        if section is None:
            continue
        if section not in HALF_BY_SECTION:
            raise ValueError(f"{path}: unknown GameSection {section!r}")
        sides[HALF_BY_SECTION[section]] = (kickoff.attrib["TeamLeft"], kickoff.attrib["TeamRight"])
    return sides


def _half_and_frame(
    time: datetime, clocks: Mapping[int, HalfClock]
) -> tuple[int | None, int | None]:
    for half, clock in clocks.items():
        frame = clock.frame_at(time)
        if frame is not None:
            return half, frame
    return None, None


def _frame_of_n(
    value: str | None, clocks: Mapping[int, HalfClock]
) -> tuple[int | None, int | None]:
    """A DFL frame number as (frame, half), or (None, None) if absent or outside the halves."""
    if value is None:
        return None, None
    for half, clock in clocks.items():
        frame = clock.frame_of_n(int(value))
        if frame is not None:
            return frame, half
    return None, None


def _shift(value: str | None, pitch_size_m: float) -> float | None:
    """A corner-origin event coordinate as a centre-origin one."""
    return None if value is None else float(value) - pitch_size_m / 2
