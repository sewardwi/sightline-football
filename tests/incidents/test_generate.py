"""`generate` end to end on the committed DFL clip: J03WN1, second half, frames 37,509-38,258.

The clip holds five TacklingGames, a Foul whose "fouled" twin is one of them, and the ball
going dead at frame 38,088 for that foul. A second, made-up match is the clip without its
officials: it can't be scored, so it gives no candidates.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sightline.config import config_hash, load_config
from sightline.data.tracks import HalfTrack, half_path
from sightline.incidents import dfl
from sightline.incidents.generate import (
    REPORT_NAME,
    CandidatesResult,
    NoOfficialsError,
    generate,
    read_ball,
)
from sightline.incidents.model import Source, SourceEvent
from sightline.incidents.store import read_candidates, read_info
from support.dfl_clip import FIXTURES, HALF, MATCH, NO_OFFICIALS, write_clip

CFG = load_config()
FOUL_ID, TWIN_ID = 18226900001010, 18226900001009
WHISTLE = 38_088


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> CandidatesResult:
    root = tmp_path_factory.mktemp("candidates")
    write_clip(root / "parquet")
    return generate(CFG, root / "parquet", root / "sightline.db", root / "reports")


def test_only_matches_that_track_officials_give_candidates(run: CandidatesResult) -> None:
    assert run.matches == (MATCH,)
    assert run.skipped == (NO_OFFICIALS,)
    assert {s.candidate.incident.match_id for s in run.stored} == {MATCH}


def test_every_event_is_accounted_for(run: CandidatesResult) -> None:
    (half,) = run.halves
    assert half.outcomes == {
        ("Foul", dfl.CANDIDATE): 1,
        ("TacklingGame", dfl.MERGED_INTO_FOUL): 1,
        ("TacklingGame", dfl.CANDIDATE): 4,
    }
    sources = [s.candidate.source for s in run.stored]
    assert sources.count(Source.DFL_FOUL) == 1
    assert sources.count(Source.DFL_TACKLE) == 4


def test_the_foul_is_found_before_its_whistle(run: CandidatesResult) -> None:
    (foul,) = [s.candidate for s in run.stored if s.candidate.source is Source.DFL_FOUL]
    assert foul.events == (SourceEvent(FOUL_ID, "Foul"), SourceEvent(TWIN_ID, "TacklingGame"))
    events = pl.read_parquet(FIXTURES / "clip_events.parquet")
    logged = events.filter(pl.col("event_id") == FOUL_ID).row(0, named=True)
    named = json.loads(logged["attributes"])["Foul"]
    assert (foul.person_a, foul.person_b) == (named["Fouler"], named["Fouled"])
    assert foul.logged_frame == logged["frame"]
    assert foul.whistle_frame == WHISTLE
    assert foul.search_last_frame == WHISTLE
    assert foul.search_first_frame == WHISTLE - CFG.frames(CFG.candidates.foul_search_before_s)

    # t0 is where fouler and fouled are closest in that window, worked out independently here.
    tracks = pl.read_parquet(FIXTURES / "clip_tracks.parquet").filter(
        pl.col("frame").is_between(foul.search_first_frame, foul.search_last_frame)
    )
    a = tracks.filter(pl.col("person_id") == foul.person_a).sort("frame")
    b = tracks.filter(pl.col("person_id") == foul.person_b).sort("frame")
    gap = a.select("x_m", "y_m").to_numpy() - b.select("x_m", "y_m").to_numpy()
    distance = np.hypot(gap[:, 0].astype(np.float64), gap[:, 1].astype(np.float64))
    assert foul.incident.t0_frame == a["frame"][int(np.argmin(distance))]
    assert foul.distance_m == pytest.approx(distance.min(), abs=1e-4)
    assert foul.incident.t0_frame < WHISTLE


def test_contact_after_the_whistle_counts(run: CandidatesResult) -> None:
    near = [s.candidate for s in run.stored if s.candidate.source is Source.PROXIMITY]
    t0s = sorted(c.incident.t0_frame for c in near)
    assert t0s == [37_628, 38_127, 38_173]  # the last two after the foul's whistle
    assert all(t0 > WHISTLE for t0 in t0s[1:])


def test_tackles_are_found_near_their_logged_frames(run: CandidatesResult) -> None:
    tackles = [s.candidate for s in run.stored if s.candidate.source is Source.DFL_TACKLE]
    before = CFG.frames(CFG.candidates.tackle_search_before_s)
    after = CFG.frames(CFG.candidates.tackle_search_after_s)
    for tackle in tackles:
        assert tackle.logged_frame is not None
        assert tackle.search_first_frame == max(tackle.logged_frame - before, 0)
        assert tackle.search_last_frame == tackle.logged_frame + after
        assert tackle.whistle_frame is None


def test_the_store_holds_the_candidates_in_queue_order(run: CandidatesResult) -> None:
    stored = read_candidates(run.db_path)
    assert sorted(stored, key=lambda s: s.incident_id) == list(run.stored)
    assert [s.rank_score for s in stored] == sorted((s.rank_score for s in stored), reverse=True)
    assert stored[0].rank_score == 1.0
    assert stored[0].candidate.source is Source.DFL_FOUL  # fouls lead the queue
    t0s = [s.candidate.incident.t0_frame for s in run.stored]
    assert t0s == sorted(t0s)  # ids follow time
    info = read_info(run.db_path)
    assert info["candidates_config_hash"] == config_hash(CFG)


def test_each_candidate_has_match_half_t0_a_and_b(run: CandidatesResult) -> None:
    track = HalfTrack.read(FIXTURES / "clip_tracks.parquet")
    for s in run.stored:
        incident = s.candidate.incident
        assert (incident.match_id, incident.half) == (MATCH, HALF)
        assert track.role(incident.player_a) in ("player", "goalkeeper")
        assert track.role(incident.player_b) in ("player", "goalkeeper")
        at_t0 = track.frames(incident.t0_frame, incident.t0_frame)
        assert {incident.player_a, incident.player_b} <= set(at_t0["track_id"].to_list())


def test_the_report_is_written(run: CandidatesResult) -> None:
    assert run.report_path.name == REPORT_NAME
    text = run.report_path.read_text(encoding="utf-8")
    assert f"**{len(run.stored)} candidates**" in text
    assert NO_OFFICIALS in text
    assert "| Foul | candidate | 1 |" in text
    assert "| TacklingGame | merged into its foul | 1 |" in text
    assert "licensed under CC BY 4.0" in text
    assert "DFL-OBJ-" not in text  # names no one


def test_generating_again_gives_the_same_candidates(run: CandidatesResult, tmp_path: Path) -> None:
    write_clip(tmp_path / "parquet")
    again = generate(CFG, tmp_path / "parquet", tmp_path / "sightline.db", tmp_path / "reports")
    assert again.stored == run.stored


def test_without_ingested_data_says_to_ingest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="sightline ingest dfl"):
        generate(CFG, tmp_path, tmp_path / "db", tmp_path / "reports")


def test_without_officials_there_is_nothing_to_score(tmp_path: Path) -> None:
    write_clip(tmp_path)
    half_path(tmp_path, MATCH, HALF).unlink()
    with pytest.raises(NoOfficialsError):
        generate(CFG, tmp_path, tmp_path / "db", tmp_path / "reports")


def test_read_ball_is_indexed_from_frame_0() -> None:
    track = HalfTrack.read(FIXTURES / "clip_tracks.parquet")
    ball = read_ball(FIXTURES / "clip_ball.parquet", track)
    assert len(ball.alive) == len(ball.xyz_m) == 38_259
    assert not ball.alive[:37_509].any()  # before the clip: no ball, so not in play
    assert np.isnan(ball.xyz_m[:37_509]).all()
    assert np.isfinite(ball.xyz_m[37_509:]).all()
    assert ball.alive[WHISTLE - 1]
    assert not ball.alive[WHISTLE]
