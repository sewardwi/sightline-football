"""Hand-tagged labels (M4): the `labels` table of data/sightline.db.

One label per candidate, saved from the tagger and replaced if the candidate is tagged
again. A label says whether the candidate is a real duel (for a handball, a real touch of
the ball), and if so its contact frame t0, players A and B as track ids of the half (B
null when the ball stands in for it), the referee's decision, and the kind of contact.
Every label carries the tagger's confidence (1 to 3) and how long tagging it took.

The table points at `incidents`, so once it holds rows `sightline candidates` refuses to
regenerate them (`store.write_candidates`).
"""

import csv
import sqlite3
import statistics
from collections.abc import Collection, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class Outcome(StrEnum):
    """What the referee decided about the contact."""

    FOUL_GIVEN = "foul_given"
    PLAY_ON = "play_on"
    UNCLEAR = "unclear"


class ContactType(StrEnum):
    """The kind of contact, as the tagger sees it from above."""

    TACKLE = "tackle"
    CHALLENGE = "challenge"  # shoulder to shoulder, body on body
    HOLDING = "holding"
    PUSHING = "pushing"
    AERIAL = "aerial"
    HANDBALL = "handball"
    OTHER = "other"


CONFIDENCE = (1, 2, 3)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    incident_id INTEGER PRIMARY KEY REFERENCES incidents (incident_id),
    is_duel INTEGER NOT NULL CHECK (is_duel IN (0, 1)),
    t0_frame INTEGER CHECK (t0_frame >= 0),
    player_a INTEGER,
    player_b INTEGER,
    person_a TEXT,
    person_b TEXT,
    outcome TEXT,
    contact_type TEXT,
    confidence INTEGER NOT NULL CHECK (confidence BETWEEN 1 AND 3),
    notes TEXT NOT NULL,
    seconds_spent REAL CHECK (seconds_spent >= 0),
    tagged_at TEXT NOT NULL
)
"""
_COLUMNS = (
    "incident_id",
    "is_duel",
    "t0_frame",
    "player_a",
    "player_b",
    "person_a",
    "person_b",
    "outcome",
    "contact_type",
    "confidence",
    "notes",
    "seconds_spent",
    "tagged_at",
)


@dataclass(frozen=True)
class Label:
    """One candidate as tagged. Players are track ids of the candidate's half."""

    incident_id: int
    is_duel: bool
    confidence: int  # 1 (a guess) to 3 (sure)
    tagged_at: str  # ISO 8601, UTC
    t0_frame: int | None = None
    player_a: int | None = None
    player_b: int | None = None  # in a duel, None means the ball stands in for B
    person_a: str | None = None
    person_b: str | None = None
    outcome: Outcome | None = None
    contact_type: ContactType | None = None
    notes: str = ""
    seconds_spent: float | None = None  # from opening the candidate to saving it

    def __post_init__(self) -> None:
        if self.confidence not in CONFIDENCE:
            raise ValueError(f"confidence must be 1, 2 or 3, not {self.confidence}")
        if self.seconds_spent is not None and self.seconds_spent < 0:
            raise ValueError(f"seconds_spent must not be negative, not {self.seconds_spent}")
        if not self.is_duel:
            named = (self.t0_frame, self.player_a, self.player_b, self.outcome, self.contact_type)
            if any(value is not None for value in named):
                raise ValueError("a label for not a duel has no t0, players, outcome or contact")
        if (self.player_a is None) != (self.person_a is None) or (self.player_b is None) != (
            self.person_b is None
        ):
            raise ValueError("each player needs its person id, and each person id its player")
        if not self.is_duel:
            return
        if self.t0_frame is None or self.t0_frame < 0:
            raise ValueError(f"a duel needs a t0 frame of 0 or more, not {self.t0_frame}")
        if self.player_a is None:
            raise ValueError("a duel needs player A")
        if self.player_a == self.player_b:
            raise ValueError(f"players A and B must differ, not both track {self.player_a}")
        if self.outcome is None:
            raise ValueError("a duel needs the referee's outcome")

    @property
    def b_is_ball(self) -> bool:
        """Whether the ball stands in for player B (a handball)."""
        return self.is_duel and self.player_b is None


@dataclass(frozen=True)
class Progress:
    total: int  # candidates in the store
    tagged: int
    duels: int
    not_duels: int
    median_seconds_spent: float | None


def save_label(db_path: Path, label: Label) -> None:
    """Save a candidate's label, replacing any earlier one. LookupError if no such candidate."""
    with _connect(db_path) as db:
        _ensure_table(db)
        if (
            db.execute(
                "SELECT 1 FROM incidents WHERE incident_id = ?", (label.incident_id,)
            ).fetchone()
            is None
        ):
            raise LookupError(f"no candidate {label.incident_id} in {db_path}")
        placeholders = ", ".join("?" * len(_COLUMNS))
        db.execute(
            f"INSERT OR REPLACE INTO labels ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
            _row(label),
        )


def read_label(db_path: Path, incident_id: int) -> Label | None:
    """A candidate's label, or None if it hasn't been tagged."""
    with _connect(db_path) as db:
        _ensure_table(db)
        row = db.execute(
            f"SELECT {', '.join(_COLUMNS)} FROM labels WHERE incident_id = ?", (incident_id,)
        ).fetchone()
    return None if row is None else _label(row)


def read_labels(db_path: Path) -> list[Label]:
    """Every label, by incident id."""
    with _connect(db_path) as db:
        _ensure_table(db)
        rows = db.execute(f"SELECT {', '.join(_COLUMNS)} FROM labels ORDER BY incident_id")
        return [_label(row) for row in rows]


def next_unlabelled(db_path: Path, skip: Collection[int] = ()) -> int | None:
    """The first untagged candidate in queue order (highest rank score), not in `skip`."""
    with _connect(db_path) as db:
        _ensure_table(db)
        rows = db.execute(
            "SELECT incident_id FROM incidents WHERE incident_id NOT IN "
            "(SELECT incident_id FROM labels) ORDER BY rank_score DESC, incident_id"
        )
        return next((row[0] for row in rows if row[0] not in skip), None)


def progress(db_path: Path) -> Progress:
    """How far tagging has got."""
    with _connect(db_path) as db:
        _ensure_table(db)
        (total,) = db.execute("SELECT COUNT(*) FROM incidents").fetchone()
        labels = db.execute("SELECT is_duel, seconds_spent FROM labels").fetchall()
    seconds = [s for _, s in labels if s is not None]
    duels = sum(1 for is_duel, _ in labels if is_duel)
    return Progress(
        total=total,
        tagged=len(labels),
        duels=duels,
        not_duels=len(labels) - duels,
        median_seconds_spent=statistics.median(seconds) if seconds else None,
    )


EXPORT_COLUMNS = (
    "incident_id",
    "match_id",
    "half",
    "source",
    "is_duel",
    "t0_frame",
    "player_a",
    "player_b",
    "person_a",
    "person_b",
    "b_is_ball",
    "outcome",
    "contact_type",
    "confidence",
    "notes",
    "seconds_spent",
    "tagged_at",
    "candidate_t0_frame",
    "candidate_player_a",
    "candidate_player_b",
)


def export_labels(db_path: Path, out_path: Path) -> int:
    """Write every label, beside its candidate's match, source, t0, A and B, as CSV.

    Returns the number of labels written. Booleans are `true` / `false`; missing values
    are empty.
    """
    with _connect(db_path) as db:
        _ensure_table(db)
        candidates = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT incident_id, match_id, half, source, t0_frame, player_a, player_b "
                "FROM incidents"
            )
        }
    labels = read_labels(db_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(EXPORT_COLUMNS)
        for label in labels:
            match_id, half, source, t0, a, b = candidates[label.incident_id]
            writer.writerow(
                _csv(value)
                for value in (
                    label.incident_id,
                    match_id,
                    half,
                    source,
                    label.is_duel,
                    label.t0_frame,
                    label.player_a,
                    label.player_b,
                    label.person_a,
                    label.person_b,
                    label.b_is_ball,
                    label.outcome,
                    label.contact_type,
                    label.confidence,
                    label.notes,
                    label.seconds_spent,
                    label.tagged_at,
                    t0,
                    a,
                    b,
                )
            )
    return len(labels)


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """A connection that commits when the block succeeds."""
    if not db_path.exists():
        raise FileNotFoundError(f"no store at {db_path}: run `sightline candidates`")
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            yield db


def _ensure_table(db: sqlite3.Connection) -> None:
    db.execute(_SCHEMA)


def _row(label: Label) -> tuple[object, ...]:
    return (
        label.incident_id,
        int(label.is_duel),
        label.t0_frame,
        label.player_a,
        label.player_b,
        label.person_a,
        label.person_b,
        None if label.outcome is None else label.outcome.value,
        None if label.contact_type is None else label.contact_type.value,
        label.confidence,
        label.notes,
        label.seconds_spent,
        label.tagged_at,
    )


def _label(row: Sequence[Any]) -> Label:
    values = dict(zip(_COLUMNS, row, strict=True))
    return Label(
        incident_id=values["incident_id"],
        is_duel=bool(values["is_duel"]),
        confidence=values["confidence"],
        tagged_at=values["tagged_at"],
        t0_frame=values["t0_frame"],
        player_a=values["player_a"],
        player_b=values["player_b"],
        person_a=values["person_a"],
        person_b=values["person_b"],
        outcome=None if values["outcome"] is None else Outcome(values["outcome"]),
        contact_type=None
        if values["contact_type"] is None
        else ContactType(values["contact_type"]),
        notes=values["notes"],
        seconds_spent=values["seconds_spent"],
    )


def _csv(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, StrEnum):
        return value.value
    return value
