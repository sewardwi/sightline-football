"""The SQLite store: candidates survive a round trip, and tagging locks them."""

import sqlite3
from pathlib import Path

import pytest

from sightline.incidents.model import Candidate, Incident, Source, SourceEvent
from sightline.incidents.store import (
    LabelsExistError,
    queue_place,
    read_candidate,
    read_candidates,
    read_info,
    write_candidates,
)


def _candidates() -> list[Candidate]:
    foul = Candidate(
        incident=Incident("DFL-MAT-X", 1, 1200, 4, 17),
        source=Source.DFL_FOUL,
        person_a="DFL-OBJ-A",
        person_b="DFL-OBJ-B",
        distance_m=0.42,
        x_m=-12.5,
        y_m=20.25,
        zone="x2-y3",
        search_first_frame=1080,
        search_last_frame=1230,
        logged_frame=1236,
        whistle_frame=1230,
        events=(
            SourceEvent(11, "Foul"),
            SourceEvent(10, "TacklingGame"),
            SourceEvent(12, "FreeKick"),
        ),
    )
    near = Candidate(
        incident=Incident("DFL-MAT-X", 2, 50, 9, 3),
        source=Source.PROXIMITY,
        person_a="DFL-OBJ-C",
        person_b="DFL-OBJ-D",
        distance_m=0.8,
        x_m=40.0,
        y_m=-30.0,
        zone="x3-y1",
        search_first_frame=45,
        search_last_frame=58,
        closing_speed_mps=2.7,
    )
    return [foul, near]


def _handball() -> Candidate:
    return Candidate(
        incident=Incident("DFL-MAT-X", 2, 900, 8, None, ball_offset_m=(0.15, -0.1)),
        source=Source.DFL_HANDBALL,
        person_a="DFL-OBJ-E",
        person_b=None,
        distance_m=0.18,
        x_m=10.0,
        y_m=5.0,
        zone="x2-y2",
        search_first_frame=760,
        search_last_frame=910,
        logged_frame=930,
        whistle_frame=910,
        ball_z_m=1.25,
        events=(SourceEvent(20, "Foul"),),
    )


def test_a_handball_round_trips_with_the_ball_for_b(tmp_path: Path) -> None:
    db = tmp_path / "sightline.db"
    write_candidates(db, "dfl", [*_candidates(), _handball()], [1.0, 0.5, 0.25], {})
    assert read_candidates(db)[-1].candidate == _handball()
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT player_b, person_b, ball_z_m FROM incidents WHERE incident_id = 3"
        )
        assert row.fetchone() == (None, None, 1.25)


def test_candidates_round_trip_in_queue_order(tmp_path: Path) -> None:
    db = tmp_path / "data" / "sightline.db"
    candidates = _candidates()
    stored = write_candidates(db, "dfl", candidates, [0.5, 1.0], {"config_hash": "abc"})
    assert [s.incident_id for s in stored] == [1, 2]  # numbered in the order given
    read = read_candidates(db)
    assert [s.incident_id for s in read] == [2, 1]  # the queue: highest rank score first
    assert [s.candidate for s in read] == candidates[::-1]
    assert read[1].candidate.events[2] == SourceEvent(12, "FreeKick")
    assert {s.dataset for s in read} == {"dfl"}
    assert read_info(db) == {"config_hash": "abc"}


def test_one_candidate_and_its_place_in_the_queue(tmp_path: Path) -> None:
    db = tmp_path / "sightline.db"
    candidates = _candidates()
    write_candidates(db, "dfl", candidates, [0.5, 1.0], {})
    one = read_candidate(db, 1)
    assert one is not None
    assert one.candidate == candidates[0]
    assert one.candidate.events[0] == SourceEvent(11, "Foul")
    assert read_candidate(db, 3) is None
    assert (queue_place(db, 2), queue_place(db, 1)) == (1, 2)
    with pytest.raises(LookupError):
        queue_place(db, 3)


def test_writing_again_replaces_every_candidate(tmp_path: Path) -> None:
    db = tmp_path / "sightline.db"
    first, second = _candidates()
    write_candidates(db, "dfl", [first, second], [1.0, 0.5], {"run": "1"})
    write_candidates(db, "dfl", [second], [1.0], {"run": "2"})
    (only,) = read_candidates(db)
    assert (only.incident_id, only.candidate) == (1, second)
    assert read_info(db) == {"run": "2"}
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM incident_events").fetchone() == (0,)


def test_candidates_cant_be_replaced_once_tagging_has_begun(tmp_path: Path) -> None:
    db = tmp_path / "sightline.db"
    write_candidates(db, "dfl", _candidates(), [1.0, 0.5], {})
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE labels (incident_id INTEGER, is_duel INTEGER)")
    write_candidates(db, "dfl", _candidates(), [1.0, 0.5], {})  # an empty labels table is fine
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO labels VALUES (1, 1)")
    with pytest.raises(LabelsExistError):
        write_candidates(db, "dfl", _candidates()[:1], [1.0], {})
    assert len(read_candidates(db)) == 2  # untouched


def test_a_failed_write_changes_nothing(tmp_path: Path) -> None:
    db = tmp_path / "sightline.db"
    write_candidates(db, "dfl", _candidates(), [1.0, 0.5], {"run": "1"})
    duplicate = [_candidates()[0], _candidates()[0]]  # breaks the store's uniqueness rule
    with pytest.raises(sqlite3.IntegrityError):
        write_candidates(db, "dfl", duplicate, [1.0, 0.5], {"run": "2"})
    assert len(read_candidates(db)) == 2
    assert read_info(db) == {"run": "1"}


def test_rank_scores_must_match_the_candidates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rank scores"):
        write_candidates(tmp_path / "db", "dfl", _candidates(), [1.0], {})


def test_reading_without_a_store_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="sightline candidates"):
        read_candidates(tmp_path / "missing.db")
