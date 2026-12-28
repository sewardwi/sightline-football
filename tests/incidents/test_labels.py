"""Hand-tagged labels: they round-trip, replace each other, drive the queue, and export."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from sightline.incidents.labels import (
    ContactType,
    Label,
    Outcome,
    export_labels,
    next_unlabelled,
    progress,
    read_label,
    read_labels,
    save_label,
)
from sightline.incidents.model import Candidate, Incident, Source, SourceEvent
from sightline.incidents.store import LabelsExistError, write_candidates


def _candidate(t0: int, a: int, b: int | None, source: Source) -> Candidate:
    return Candidate(
        incident=Incident("DFL-MAT-X", 1, t0, a, b, None if b else (0.2, 0.0)),
        source=source,
        person_a=f"DFL-OBJ-{a}",
        person_b=None if b is None else f"DFL-OBJ-{b}",
        distance_m=0.5,
        x_m=0.0,
        y_m=0.0,
        zone="x2-y2",
        search_first_frame=t0,
        search_last_frame=t0,
        ball_z_m=None if b else 1.2,
        events=(SourceEvent(t0, "Foul"),) if source is not Source.PROXIMITY else (),
    )


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Three candidates; the queue runs 2 (the handball), 3, then 1."""
    path = tmp_path / "sightline.db"
    candidates = [
        _candidate(100, 4, 17, Source.DFL_FOUL),
        _candidate(200, 8, None, Source.DFL_HANDBALL),
        _candidate(300, 9, 3, Source.PROXIMITY),
    ]
    write_candidates(path, "dfl", candidates, [1 / 3, 1.0, 2 / 3], {})
    return path


DUEL = Label(
    incident_id=1,
    is_duel=True,
    confidence=3,
    t0_frame=98,
    player_a=17,
    player_b=4,
    person_a="DFL-OBJ-17",
    person_b="DFL-OBJ-4",
    outcome=Outcome.FOUL_GIVEN,
    contact_type=ContactType.TACKLE,
    notes="A and B swapped: 17 went through 4",
    seconds_spent=31.5,
    tagged_at="2026-12-24T10:00:00+00:00",
)
HANDBALL = Label(
    incident_id=2,
    is_duel=True,
    confidence=2,
    t0_frame=200,
    player_a=8,
    person_a="DFL-OBJ-8",
    outcome=Outcome.FOUL_GIVEN,
    contact_type=ContactType.HANDBALL,
    seconds_spent=12.0,
    tagged_at="2026-12-24T10:01:00+00:00",
)
NOT_A_DUEL = Label(
    incident_id=3,
    is_duel=False,
    confidence=1,
    seconds_spent=8.0,
    tagged_at="2026-12-24T10:02:00+00:00",
)


def test_labels_round_trip(db: Path) -> None:
    for label in (DUEL, HANDBALL, NOT_A_DUEL):
        save_label(db, label)
    assert read_labels(db) == [DUEL, HANDBALL, NOT_A_DUEL]
    assert read_label(db, 2) == HANDBALL
    assert HANDBALL.player_b is None  # the ball stands in for B


def test_saving_again_replaces_the_label(db: Path) -> None:
    save_label(db, DUEL)
    changed = replace(DUEL, outcome=Outcome.UNCLEAR, notes="", tagged_at="2026-12-24T11:00:00")
    save_label(db, changed)
    assert read_labels(db) == [changed]


def test_no_label_reads_as_none(db: Path) -> None:
    assert read_label(db, 1) is None
    assert read_labels(db) == []


def test_a_label_needs_its_incident(db: Path) -> None:
    with pytest.raises(LookupError, match="99"):
        save_label(db, replace(NOT_A_DUEL, incident_id=99))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"confidence": 0}, "confidence", id="confidence 0"),
        pytest.param({"confidence": 4}, "confidence", id="confidence 4"),
        pytest.param({"t0_frame": None}, "t0", id="a duel without t0"),
        pytest.param({"player_a": None, "person_a": None}, "player A", id="a duel without A"),
        pytest.param({"outcome": None}, "outcome", id="a duel without an outcome"),
        pytest.param({"player_b": 17, "person_b": "DFL-OBJ-17"}, "differ", id="A is B"),
        pytest.param({"person_b": None}, "person", id="B without a person id"),
        pytest.param({"t0_frame": -1}, "t0", id="negative t0"),
        pytest.param({"seconds_spent": -1.0}, "seconds", id="negative time"),
        pytest.param({"is_duel": False}, "not a duel", id="not a duel, with players"),
    ],
)
def test_rejects_an_impossible_label(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(DUEL, **changes)  # type: ignore[arg-type]


def test_the_queue_skips_labelled_candidates(db: Path) -> None:
    assert next_unlabelled(db) == 2  # the highest rank score first
    save_label(db, HANDBALL)
    assert next_unlabelled(db) == 3
    assert next_unlabelled(db, skip={3}) == 1
    save_label(db, DUEL)
    save_label(db, NOT_A_DUEL)
    assert next_unlabelled(db) is None


def test_progress_counts_labels_and_time(db: Path) -> None:
    empty = progress(db)
    assert (empty.total, empty.tagged, empty.median_seconds_spent) == (3, 0, None)
    for label in (DUEL, HANDBALL, NOT_A_DUEL):
        save_label(db, label)
    done = progress(db)
    assert (done.total, done.tagged, done.duels, done.not_duels) == (3, 3, 2, 1)
    assert done.median_seconds_spent == 12.0


def test_export_writes_every_label_beside_its_candidate(db: Path, tmp_path: Path) -> None:
    save_label(db, DUEL)
    save_label(db, HANDBALL)
    out = tmp_path / "exports" / "labels.csv"
    assert export_labels(db, out) == 2
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    duel, handball = rows
    assert duel["incident_id"] == "1"
    assert (duel["match_id"], duel["half"], duel["source"]) == ("DFL-MAT-X", "1", "dfl_foul")
    assert (duel["t0_frame"], duel["candidate_t0_frame"]) == ("98", "100")
    assert (duel["player_a"], duel["candidate_player_a"]) == ("17", "4")
    assert (duel["outcome"], duel["contact_type"], duel["confidence"]) == (
        "foul_given",
        "tackle",
        "3",
    )
    assert duel["b_is_ball"] == "false"
    assert (handball["player_b"], handball["person_b"], handball["b_is_ball"]) == ("", "", "true")


def test_export_with_no_labels_writes_the_header(db: Path, tmp_path: Path) -> None:
    out = tmp_path / "labels.csv"
    assert export_labels(db, out) == 0
    assert out.read_text(encoding="utf-8").startswith("incident_id,")


def test_candidates_can_be_regenerated_while_no_label_is_saved(db: Path) -> None:
    assert read_label(db, 1) is None  # the labels table now exists, empty
    write_candidates(db, "dfl", [_candidate(500, 4, 17, Source.DFL_FOUL)], [1.0], {})
    save_label(db, Label(incident_id=1, is_duel=False, confidence=2, tagged_at="t"))
    assert next_unlabelled(db) is None


def test_candidates_are_locked_once_a_label_is_saved(db: Path) -> None:
    save_label(db, NOT_A_DUEL)
    with pytest.raises(LabelsExistError):
        write_candidates(db, "dfl", [], [], {})
