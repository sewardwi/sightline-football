"""DFL events tables (`EVENT_SCHEMA`) built by hand, shaped like the ingested ones.

Event times run on a 25 fps clock from `START`; attributes are JSON keyed by element, as
the ingest writes them. Times inside attributes (a free kick's `DecisionTimestamp`) carry
the +02:00 offset of the real files.
"""

import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import polars as pl

from sightline.data.dfl.events import EVENT_SCHEMA

START = datetime(2023, 5, 27, 13, 30, tzinfo=UTC)
FRAME = timedelta(milliseconds=40)
_LOCAL = timezone(timedelta(hours=2))


def at(frame: int) -> datetime:
    """The UTC time of a frame."""
    return START + frame * FRAME


def stamp(frame: int) -> str:
    """A frame's time as the event files write attribute times, e.g. DecisionTimestamp."""
    return at(frame).astimezone(_LOCAL).isoformat(timespec="milliseconds")


def event(
    event_id: int,
    label: str,
    frame: int | None,
    fields: dict[str, str] | None = None,
    half: int = 1,
    match_id: str = "SYNTHETIC",
) -> dict[str, Any]:
    """One events-table row; `fields` are the attributes of the element naming the event."""
    return {
        "match_id": match_id,
        "event_id": event_id,
        "half": half,
        "frame": frame,
        "event_time": at(frame if frame is not None else -1000),
        "label": label,
        "detail": None,
        "x_m": None,
        "y_m": None,
        "synced_frame": None,
        "start_frame": None,
        "end_frame": None,
        "attributes": json.dumps({"Event": {}, label: fields or {}}),
    }


def tackle(
    event_id: int, frame: int | None, winner: str, loser: str, result: str = "ballClaimed"
) -> dict[str, Any]:
    fields = {"Winner": winner, "Loser": loser, "WinnerResult": result}
    return event(event_id, "TacklingGame", frame, fields)


def foul(
    event_id: int,
    frame: int | None,
    fouler: str,
    fouled: str | None,
    foul_type: str | None = None,
) -> dict[str, Any]:
    """A `Foul`; with no `fouled` player it is a handball unless `foul_type` says otherwise."""
    fields = {"Fouler": fouler, "FoulType": foul_type or ("foul" if fouled else "handBall")}
    if fouled is not None:
        fields["Fouled"] = fouled
    return event(event_id, "Foul", frame, fields)


def free_kick(event_id: int, frame: int, decided_frame: int) -> dict[str, Any]:
    return event(event_id, "FreeKick", frame, {"DecisionTimestamp": stamp(decided_frame)})


def events_table(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=EVENT_SCHEMA)
