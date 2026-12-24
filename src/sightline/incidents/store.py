"""The SQLite store of candidate incidents, in data/sightline.db.

Tables:

- `incidents`: one row per candidate, with the roadmap's fields (incident_id, match_id,
  half, t0_frame, player_a, player_b, source, rank_score) and the evidence behind its t0.
  Players are the half's track ids, plus the dataset's person ids. In a handball the ball
  stands in for B: player_b and person_b are NULL, and ball_dx_m, ball_dy_m (the ball's
  position minus A's at t0) and ball_z_m (its height) say where the ball was.
- `incident_events`: the dataset events each candidate was built from or absorbed.
- `meta`: what wrote the candidates (config hash, sightline version, time).

Writing replaces every candidate at once, in one transaction. Once tagging has begun (a
`labels` table with rows, from M4) it refuses, because labels point at incident ids.
"""

import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sightline.incidents.model import Candidate, Incident, Source, SourceEvent

_SOURCES = ", ".join(f"'{s.value}'" for s in Source)
_SCHEMA = f"""
CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    match_id TEXT NOT NULL,
    half INTEGER NOT NULL CHECK (half IN (1, 2)),
    t0_frame INTEGER NOT NULL CHECK (t0_frame >= 0),
    player_a INTEGER NOT NULL,
    player_b INTEGER CHECK (player_b != player_a),
    person_a TEXT NOT NULL,
    person_b TEXT CHECK ((person_b IS NULL) = (player_b IS NULL)),
    source TEXT NOT NULL CHECK (source IN ({_SOURCES})),
    rank_score REAL NOT NULL CHECK (rank_score > 0 AND rank_score <= 1),
    distance_m REAL NOT NULL,
    x_m REAL NOT NULL,
    y_m REAL NOT NULL,
    zone TEXT NOT NULL,
    search_first_frame INTEGER NOT NULL,
    search_last_frame INTEGER NOT NULL,
    logged_frame INTEGER,
    whistle_frame INTEGER,
    closing_speed_mps REAL,
    ball_dx_m REAL CHECK ((ball_dx_m IS NULL) = (player_b IS NOT NULL)),
    ball_dy_m REAL CHECK ((ball_dy_m IS NULL) = (ball_dx_m IS NULL)),
    ball_z_m REAL,
    UNIQUE (match_id, half, t0_frame, player_a, player_b)
);
CREATE INDEX incidents_by_rank ON incidents (rank_score DESC);
CREATE TABLE incident_events (
    incident_id INTEGER NOT NULL REFERENCES incidents (incident_id) ON DELETE CASCADE,
    event_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    PRIMARY KEY (incident_id, event_id)
);
"""
_COLUMNS = (
    "incident_id, dataset, match_id, half, t0_frame, player_a, player_b, person_a, person_b, "
    "source, rank_score, distance_m, x_m, y_m, zone, search_first_frame, search_last_frame, "
    "logged_frame, whistle_frame, closing_speed_mps, ball_dx_m, ball_dy_m, ball_z_m"
)


class LabelsExistError(RuntimeError):
    """Candidates can't be replaced once tagging has begun."""


@dataclass(frozen=True)
class StoredCandidate:
    """A candidate with its id and place in the tagging queue."""

    incident_id: int
    dataset: str
    rank_score: float
    candidate: Candidate


def write_candidates(
    db_path: Path,
    dataset: str,
    candidates: Sequence[Candidate],
    rank_scores: Sequence[float],
    info: Mapping[str, str],
) -> list[StoredCandidate]:
    """Replace every stored candidate with `candidates`, numbered from 1 in the order given.

    `rank_scores[i]` is candidate i's rank score; `info` is written to `meta`. Raises
    `LabelsExistError` if a `labels` table holds any rows.
    """
    if len(rank_scores) != len(candidates):
        raise ValueError(f"{len(candidates)} candidates but {len(rank_scores)} rank scores")
    stored = [
        StoredCandidate(incident_id=i, dataset=dataset, rank_score=score, candidate=c)
        for i, (c, score) in enumerate(zip(candidates, rank_scores, strict=True), start=1)
    ]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _transaction(db_path) as db:
        labels = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'labels'"
        ).fetchone()
        if labels and db.execute("SELECT EXISTS (SELECT 1 FROM labels)").fetchone()[0]:
            raise LabelsExistError(
                f"{db_path} already holds labels for these candidates; regenerating would "
                "change incident ids under them"
            )
        db.execute("DROP TABLE IF EXISTS incident_events")
        db.execute("DROP TABLE IF EXISTS incidents")
        for statement in _SCHEMA.split(";"):
            if statement.strip():
                db.execute(statement)
        placeholders = ", ".join("?" * len(_COLUMNS.split(", ")))
        db.executemany(
            f"INSERT INTO incidents ({_COLUMNS}) VALUES ({placeholders})", map(_row, stored)
        )
        db.executemany(
            "INSERT INTO incident_events (incident_id, event_id, label) VALUES (?, ?, ?)",
            [(s.incident_id, e.event_id, e.label) for s in stored for e in s.candidate.events],
        )
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", info.items())
    return stored


def read_candidates(db_path: Path) -> list[StoredCandidate]:
    """Every stored candidate, in tagging-queue order (highest rank score first)."""
    with closing(_connect(db_path)) as db:
        events: dict[int, list[SourceEvent]] = {}
        for incident_id, event_id, label in db.execute(
            "SELECT incident_id, event_id, label FROM incident_events ORDER BY rowid"
        ):
            events.setdefault(incident_id, []).append(SourceEvent(event_id, label))
        rows = db.execute(f"SELECT {_COLUMNS} FROM incidents ORDER BY rank_score DESC").fetchall()
    return [_stored(row, tuple(events.get(row[0], ()))) for row in rows]


def read_candidate(db_path: Path, incident_id: int) -> StoredCandidate | None:
    """One stored candidate, or None if there is no such id."""
    with closing(_connect(db_path)) as db:
        events = [
            SourceEvent(event_id, label)
            for event_id, label in db.execute(
                "SELECT event_id, label FROM incident_events WHERE incident_id = ? ORDER BY rowid",
                (incident_id,),
            )
        ]
        row = db.execute(
            f"SELECT {_COLUMNS} FROM incidents WHERE incident_id = ?", (incident_id,)
        ).fetchone()
    return None if row is None else _stored(row, tuple(events))


def queue_place(db_path: Path, incident_id: int) -> int:
    """A candidate's place in the tagging queue, from 1. LookupError if there is no such id."""
    with closing(_connect(db_path)) as db:
        row = db.execute(
            "SELECT rank_score FROM incidents WHERE incident_id = ?", (incident_id,)
        ).fetchone()
        if row is None:
            raise LookupError(f"no candidate {incident_id} in {db_path}")
        (ahead,) = db.execute(
            "SELECT COUNT(*) FROM incidents WHERE rank_score > ? "
            "OR (rank_score = ? AND incident_id < ?)",
            (row[0], row[0], incident_id),
        ).fetchone()
    return int(ahead) + 1


def read_info(db_path: Path) -> dict[str, str]:
    """The `meta` table: what wrote the stored candidates."""
    with closing(_connect(db_path)) as db:
        return dict(db.execute("SELECT key, value FROM meta").fetchall())


def _connect(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"no store at {db_path}: run `sightline candidates`")
    db = sqlite3.connect(db_path, isolation_level=None)
    db.execute("PRAGMA foreign_keys = ON")
    return db


@contextmanager
def _transaction(db_path: Path) -> Iterator[sqlite3.Connection]:
    """A connection inside one transaction: committed if the block succeeds, else undone."""
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")


def _row(s: StoredCandidate) -> tuple[object, ...]:
    c, i = s.candidate, s.candidate.incident
    return (
        s.incident_id,
        s.dataset,
        i.match_id,
        i.half,
        i.t0_frame,
        i.player_a,
        i.player_b,
        c.person_a,
        c.person_b,
        c.source.value,
        s.rank_score,
        c.distance_m,
        c.x_m,
        c.y_m,
        c.zone,
        c.search_first_frame,
        c.search_last_frame,
        c.logged_frame,
        c.whistle_frame,
        c.closing_speed_mps,
        *(i.ball_offset_m or (None, None)),
        c.ball_z_m,
    )


def _stored(row: Sequence[Any], events: tuple[SourceEvent, ...]) -> StoredCandidate:
    (incident_id, dataset, match_id, half, t0_frame, player_a, player_b, person_a, person_b) = row[
        :9
    ]
    (source, rank_score, distance_m, x_m, y_m, zone, first, last, logged, whistle) = row[9:19]
    closing, ball_dx_m, ball_dy_m, ball_z_m = row[19:23]
    offset = None if ball_dx_m is None else (ball_dx_m, ball_dy_m)
    candidate = Candidate(
        incident=Incident(match_id, half, t0_frame, player_a, player_b, offset),
        source=Source(source),
        person_a=person_a,
        person_b=person_b,
        distance_m=distance_m,
        x_m=x_m,
        y_m=y_m,
        zone=zone,
        search_first_frame=first,
        search_last_frame=last,
        logged_frame=logged,
        whistle_frame=whistle,
        closing_speed_mps=closing,
        ball_z_m=ball_z_m,
        events=events,
    )
    return StoredCandidate(incident_id, dataset, rank_score, candidate)
