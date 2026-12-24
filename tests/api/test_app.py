"""The tagger's API, end to end on the committed DFL clip (J03WN1, second half).

The clip's candidates come from `generate`, as `sightline candidates` makes them: one foul,
four tackles and three proximity encounters.
"""

import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sightline.api.app import create_app
from sightline.config import load_config
from sightline.data.tracks import read_frames
from sightline.incidents.generate import generate
from sightline.incidents.model import Source
from sightline.incidents.store import StoredCandidate, read_candidates
from support.dfl_clip import HALF, MATCH, write_clip

CFG = load_config()
REFEREE = 1  # the clip's referee track
CLIP_LAST = 38_258


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """(parquet root, store) holding the clip's candidates, generated once."""
    root = tmp_path_factory.mktemp("tagger")
    write_clip(root / "parquet" / "dfl")
    generate(CFG, root / "parquet" / "dfl", root / "sightline.db", root / "reports")
    return root / "parquet", root / "sightline.db"


@pytest.fixture
def paths(built: tuple[Path, Path], tmp_path: Path) -> tuple[Path, Path]:
    """(parquet root, a fresh copy of the store), so each test's labels are its own."""
    parquet, store = built
    shutil.copy(store, tmp_path / "sightline.db")
    return parquet, tmp_path / "sightline.db"


@pytest.fixture
def client(paths: tuple[Path, Path]) -> TestClient:
    parquet, db = paths
    return TestClient(create_app(CFG, parquet, db))


def _queue(db: Path) -> list[StoredCandidate]:
    return read_candidates(db)


def _of(db: Path, source: Source) -> StoredCandidate:
    return next(s for s in _queue(db) if s.candidate.source is source)


def _duel_label(view: dict[str, Any], **changes: Any) -> dict[str, Any]:
    suggested = view["suggested"]
    label = {
        "is_duel": True,
        "confidence": 3,
        "t0_frame": suggested["t0_frame"],
        "player_a": suggested["player_a"],
        "player_b": suggested["player_b"],
        "outcome": suggested["outcome"],
        "contact_type": "tackle",
        "notes": "clear contact",
        "seconds_spent": 21.5,
    }
    return label | changes


def test_next_is_the_head_of_the_queue(client: TestClient, paths: tuple[Path, Path]) -> None:
    queue = _queue(paths[1])
    assert client.get("/api/next").json() == {"incident_id": queue[0].incident_id}
    skipped = client.get("/api/next", params={"skip": [queue[0].incident_id]}).json()
    assert skipped == {"incident_id": queue[1].incident_id}


def test_an_incident_replays_its_window(client: TestClient, paths: tuple[Path, Path]) -> None:
    foul = _of(paths[1], Source.DFL_FOUL)
    t0 = foul.candidate.incident.t0_frame
    view = client.get(f"/api/incidents/{foul.incident_id}").json()
    assert (view["match_id"], view["half"], view["source"]) == (MATCH, HALF, "dfl_foul")
    assert view["fps"] == CFG.tracking.fps
    assert (view["pitch_length_m"], view["pitch_width_m"]) == (105.0, 68.0)
    assert view["first_frame"] == t0 - CFG.frames(CFG.tagger.before_s)
    assert view["last_frame"] == min(t0 + CFG.frames(CFG.tagger.after_s), CLIP_LAST)
    n_frames = view["last_frame"] - view["first_frame"] + 1
    roles = sorted(p["role"] for p in view["people"])
    assert roles.count("referee") == 1
    assert roles.count("assistant_referee") == 2
    for person in view["people"]:
        assert len(person["x_m"]) == len(person["y_m"]) == n_frames
    assert len(view["ball"]["z_m"]) == len(view["ball"]["alive"]) == n_frames
    ids = {p["track_id"] for p in view["people"]}
    assert {foul.candidate.incident.player_a, foul.candidate.incident.player_b} <= ids
    assert view["place"] == [s.incident_id for s in _queue(paths[1])].index(foul.incident_id) + 1
    assert view["total"] == len(_queue(paths[1]))
    assert {e["label"] for e in view["events"]} >= {"Foul", "TacklingGame"}
    assert view["label"] is None


def test_positions_match_the_tracking(client: TestClient, paths: tuple[Path, Path]) -> None:
    parquet, db = paths
    tackle = _of(db, Source.DFL_TACKLE)
    view = client.get(f"/api/incidents/{tackle.incident_id}").json()
    t0 = tackle.candidate.incident.t0_frame
    row = read_frames(parquet / "dfl" / f"{MATCH}_{HALF}.parquet", t0, t0).filter(
        track_id=tackle.candidate.incident.player_a
    )
    a = next(p for p in view["people"] if p["track_id"] == tackle.candidate.incident.player_a)
    i = t0 - view["first_frame"]
    assert a["x_m"][i] == pytest.approx(row["x_m"][0], abs=0.006)
    assert a["y_m"][i] == pytest.approx(row["y_m"][0], abs=0.006)
    assert a["jersey"] is not None


def test_the_referees_decision_comes_from_dfl(client: TestClient, paths: tuple[Path, Path]) -> None:
    db = paths[1]
    foul = client.get(f"/api/incidents/{_of(db, Source.DFL_FOUL).incident_id}").json()
    tackle = client.get(f"/api/incidents/{_of(db, Source.DFL_TACKLE).incident_id}").json()
    near = client.get(f"/api/incidents/{_of(db, Source.PROXIMITY).incident_id}").json()
    assert foul["suggested"]["outcome"] == "foul_given"
    assert tackle["suggested"]["outcome"] == "play_on"
    assert near["suggested"]["outcome"] == "play_on"
    i = _of(db, Source.DFL_FOUL).candidate.incident
    assert (foul["suggested"]["t0_frame"], foul["suggested"]["player_a"]) == (
        i.t0_frame,
        i.player_a,
    )


def test_saving_a_label(client: TestClient, paths: tuple[Path, Path]) -> None:
    foul = _of(paths[1], Source.DFL_FOUL)
    view = client.get(f"/api/incidents/{foul.incident_id}").json()
    response = client.put(f"/api/incidents/{foul.incident_id}/label", json=_duel_label(view))
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["tagged_at"]
    assert saved["outcome"] == "foul_given"
    assert client.get(f"/api/incidents/{foul.incident_id}").json()["label"] == saved
    assert client.get("/api/progress").json()["tagged"] == 1
    assert client.get("/api/next").json()["incident_id"] != foul.incident_id


def test_labels_survive_a_restart(paths: tuple[Path, Path]) -> None:
    parquet, db = paths
    tackle = _of(db, Source.DFL_TACKLE)
    first = TestClient(create_app(CFG, parquet, db))
    view = first.get(f"/api/incidents/{tackle.incident_id}").json()
    saved = first.put(f"/api/incidents/{tackle.incident_id}/label", json=_duel_label(view)).json()
    restarted = TestClient(create_app(CFG, parquet, db))
    assert restarted.get(f"/api/incidents/{tackle.incident_id}").json()["label"] == saved


def test_the_ball_can_stand_in_for_b(client: TestClient, paths: tuple[Path, Path]) -> None:
    tackle = _of(paths[1], Source.DFL_TACKLE)
    view = client.get(f"/api/incidents/{tackle.incident_id}").json()
    label = _duel_label(view, player_b=None, contact_type="handball")
    response = client.put(f"/api/incidents/{tackle.incident_id}/label", json=label)
    assert response.status_code == 200, response.text
    assert response.json()["player_b"] is None


def test_not_a_duel_needs_only_a_confidence(client: TestClient, paths: tuple[Path, Path]) -> None:
    near = _of(paths[1], Source.PROXIMITY)
    response = client.put(
        f"/api/incidents/{near.incident_id}/label",
        json={"is_duel": False, "confidence": 2, "seconds_spent": 4.0},
    )
    assert response.status_code == 200, response.text
    assert client.get("/api/progress").json()["not_duels"] == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"player_a": REFEREE}, "official", id="A is the referee"),
        pytest.param({"player_b": 999}, "999", id="B isn't tracked"),
        pytest.param({"t0_frame": 0}, "window", id="t0 outside the replay"),
        pytest.param({"outcome": None}, "outcome", id="no outcome"),
        pytest.param({"is_duel": False}, "not a duel", id="not a duel, with players"),
        pytest.param({"confidence": 5}, "confidence", id="confidence 5"),
        pytest.param({"seconds_spent": -1.0}, "seconds_spent", id="negative time"),
        pytest.param({"colour": "red"}, "colour", id="an unknown field"),
    ],
)
def test_rejects_an_impossible_label(
    client: TestClient, paths: tuple[Path, Path], changes: dict[str, Any], message: str
) -> None:
    tackle = _of(paths[1], Source.DFL_TACKLE)
    view = client.get(f"/api/incidents/{tackle.incident_id}").json()
    label = _duel_label(view, **changes)
    response = client.put(f"/api/incidents/{tackle.incident_id}/label", json=label)
    assert response.status_code == 422
    assert message in response.text
    assert client.get("/api/progress").json()["tagged"] == 0


def test_b_must_be_an_opponent(client: TestClient, paths: tuple[Path, Path]) -> None:
    tackle = _of(paths[1], Source.DFL_TACKLE)
    view = client.get(f"/api/incidents/{tackle.incident_id}").json()
    a = next(p for p in view["people"] if p["track_id"] == view["suggested"]["player_a"])
    mate = next(
        p["track_id"]
        for p in view["people"]
        if p["team"] == a["team"] and p["track_id"] != a["track_id"]
    )
    label = _duel_label(view, player_b=mate)
    response = client.put(f"/api/incidents/{tackle.incident_id}/label", json=label)
    assert response.status_code == 422
    assert "opponents" in response.text


def test_an_unknown_incident_is_not_found(client: TestClient) -> None:
    assert client.get("/api/incidents/9999").status_code == 404
    label = {"is_duel": False, "confidence": 1}
    assert client.put("/api/incidents/9999/label", json=label).status_code == 404


def test_serves_the_built_tagger(paths: tuple[Path, Path], tmp_path: Path) -> None:
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>tagger</title>", encoding="utf-8")
    client = TestClient(create_app(CFG, paths[0], paths[1], web_dir=web))
    assert "tagger" in client.get("/").text
    assert client.get("/api/progress").status_code == 200
