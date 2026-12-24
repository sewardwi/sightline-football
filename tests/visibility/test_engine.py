"""visibility_series: the window, missing and interpolated frames, jitter, and speed."""

import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from sightline.config import Config, UncertaintyConfig, load_config
from sightline.data.tracks import TRACK_SCHEMA, HalfTrack
from sightline.incidents.model import Incident
from sightline.visibility.engine import VisibilitySeries, visibility_series
from sightline.visibility.jitter import jitter_positions
from support.scenes import FIRST_OTHER, MATCH_ID, OFFICIAL, A, B, static_half, track_table

CFG = load_config()
SIDE_ON, A_XY, B_XY = (0.0, -15.0), (-0.4, 0.0), (0.4, 0.0)
WALL = [(x, -5.0) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)]
DFL_CLIP = Path(__file__).parents[1] / "fixtures" / "dfl" / "clip_tracks.parquet"


def _with(cfg: Config, **uncertainty: float) -> Config:
    return cfg.model_copy(update={"uncertainty": cfg.uncertainty.model_copy(update=uncertainty)})


def test_series_shape_and_identity() -> None:
    track, incident = static_half(SIDE_ON, A_XY, B_XY, n_frames=80)
    series = visibility_series(track, incident, OFFICIAL, CFG)
    n_frames, n_draws = CFG.window_frames, CFG.uncertainty.n_draws
    assert series.incident == incident
    assert (series.official_track_id, series.official_role) == (OFFICIAL, "referee")
    assert series.frames.tolist() == list(range(80 - n_frames, 80))
    assert series.v.shape == series.missing.shape == series.interpolated.shape == (n_frames,)
    assert series.visible.shape == (n_frames, CFG.contact.n_points)
    assert series.v_draws.shape == (n_draws, n_frames)
    assert series.v_mean_draws.shape == (n_draws,)
    with pytest.raises(ValueError, match="read-only"):
        series.v[0] = 0.5


def test_distance_is_from_the_official_to_the_contact_midpoint() -> None:
    track, incident = static_half((3.0, -4.0), A_XY, B_XY)
    series = visibility_series(track, incident, OFFICIAL, CFG)
    np.testing.assert_allclose(series.distance_m, 5.0, rtol=1e-6)


def test_assistants_are_officials_too() -> None:
    track, incident = static_half(SIDE_ON, A_XY, B_XY, official_role="assistant_referee")
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert series.official_role == "assistant_referee"
    assert series.v_mean == 1.0


def test_window_before_the_half_starts_is_missing() -> None:
    track, _ = static_half(SIDE_ON, A_XY, B_XY, n_frames=30)
    series = visibility_series(track, Incident(MATCH_ID, 1, 29, A, B), OFFICIAL, CFG)
    assert series.missing.sum() == CFG.window_frames - 30
    assert series.frames[0] == 29 - CFG.window_frames + 1
    assert (series.frames[series.missing] < 0).all()


def test_interpolated_frames_are_flagged_but_scored() -> None:
    others = [(20.0, 20.0)]  # track 4: its gap-filled frames don't count
    interpolated = {OFFICIAL: {10, 11}, B: {40}, 4: {20}}
    track, incident = static_half(SIDE_ON, A_XY, B_XY, others, interpolated=interpolated)
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert np.flatnonzero(series.interpolated).tolist() == [10, 11, 40]
    assert not series.missing.any()


def test_a_whole_window_missing_has_no_mean() -> None:
    track, incident = static_half(SIDE_ON, A_XY, B_XY, absent={A: set(range(50))})
    track = HalfTrack(track.table.vstack(_one_row(A, frame=60)))
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert series.missing.all()
    assert np.isnan(series.v_mean)
    assert np.isnan(series.v_mean_draws).all()


def _one_row(track_id: int, frame: int) -> pl.DataFrame:
    """A row for `track_id` outside the window, so the track still exists in the half."""
    row = {name: [None] for name in TRACK_SCHEMA}
    row |= {
        "match_id": [MATCH_ID],
        "half": [1],
        "frame": [frame],
        "track_id": [track_id],
        "person_id": [f"P{track_id}"],
        "role": ["player"],
        "team": ["left"],
        "x_m": [0.0],
        "y_m": [0.0],
        "interpolated": [False],
    }
    return pl.DataFrame(row, schema=TRACK_SCHEMA)


def test_coincident_players_are_not_scored() -> None:
    """With A and B on the same spot, the contact zone has no orientation."""
    a_xy = np.tile(A_XY, (50, 1))
    a_xy[20] = B_XY
    track, incident = static_half(SIDE_ON, a_xy, B_XY)
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert np.flatnonzero(series.missing).tolist() == [20]


def test_jitter_is_reproducible_and_seeded_from_the_config() -> None:
    track, incident = static_half(SIDE_ON, A_XY, B_XY, others_xy=[(0.5, -3.0)])
    first = visibility_series(track, incident, OFFICIAL, CFG)
    again = visibility_series(track, incident, OFFICIAL, CFG)
    np.testing.assert_array_equal(first.v_draws, again.v_draws)
    seeded = visibility_series(
        track, incident, OFFICIAL, CFG, rng=np.random.default_rng(CFG.uncertainty.seed)
    )
    np.testing.assert_array_equal(first.v_draws, seeded.v_draws)
    other = visibility_series(track, incident, OFFICIAL, _with(CFG, seed=CFG.uncertainty.seed + 1))
    assert not np.array_equal(first.v_draws, other.v_draws)
    np.testing.assert_array_equal(first.v, other.v)  # jitter never touches the base series


def test_jitter_spreads_v_around_a_marginal_blocker() -> None:
    # A blocker whose edge grazes the sight lines: 0.3 m jitter sometimes clears them.
    track, incident = static_half(SIDE_ON, A_XY, B_XY, others_xy=[(0.25, -5.0)])
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert series.v_mean == 0.0
    assert series.v_mean_draws.min() < series.v_mean_draws.max()
    assert ((series.v_draws >= 0) & (series.v_draws <= 1)).all()


def test_no_jitter_reproduces_the_base_series() -> None:
    track, incident = static_half(SIDE_ON, A_XY, B_XY, others_xy=WALL[:2])
    series = visibility_series(track, incident, OFFICIAL, _with(CFG, jitter_sigma_m=0.0))
    np.testing.assert_array_equal(series.v_draws, np.tile(series.v, (CFG.uncertainty.n_draws, 1)))


def test_jitter_leaves_missing_frames_missing() -> None:
    track, incident = static_half(SIDE_ON, A_XY, B_XY, absent={OFFICIAL: {5, 6}})
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert np.isnan(series.v_draws[:, [5, 6]]).all()
    assert not np.isnan(np.delete(series.v_draws, [5, 6], axis=1)).any()


def test_jitter_positions() -> None:
    cfg = UncertaintyConfig(
        jitter_sigma_m=0.3, n_draws=400, low_percentile=10, high_percentile=90, seed=1
    )
    xy = np.zeros((50, 20, 2))
    xy[3, 4] = np.nan
    draws = jitter_positions(xy, cfg, np.random.default_rng(cfg.seed))
    assert draws.shape == (400, 50, 20, 2)
    assert np.isnan(draws[:, 3, 4]).all()
    noise = np.delete(draws.reshape(400, -1, 2), 3 * 20 + 4, axis=1)
    assert abs(noise.mean()) < 0.005
    np.testing.assert_allclose(noise.std(axis=(0, 1)), 0.3, rtol=0.01)  # per axis


# The ball standing in for B (a handball) --------------------------------------------------

BALL_OFFSET = (0.8, 0.0)  # the ball 0.8 m on from A at t0: where B stands in the duel scenes


def _ball_half(
    official_xy: npt.ArrayLike,
    a_xy: npt.ArrayLike,
    others_xy: Sequence[npt.ArrayLike] = (),
    absent: Mapping[int, Iterable[int]] | None = None,
    interpolated: Mapping[int, Iterable[int]] | None = None,
    n_frames: int = 50,
) -> tuple[HalfTrack, Incident]:
    """The official, A and other bodies, with no B: A against the ball at the last frame."""
    positions = {OFFICIAL: official_xy, A: a_xy}
    positions |= {FIRST_OTHER + i: xy for i, xy in enumerate(others_xy)}
    table = track_table(positions, {OFFICIAL: "referee"}, range(n_frames), absent, interpolated)
    incident = Incident(MATCH_ID, 1, n_frames - 1, A, None, ball_offset_m=BALL_OFFSET)
    return HalfTrack(table), incident


def test_the_ball_stands_in_for_b_at_its_offset_from_a() -> None:
    """From A's side B's body hides nothing, so A against the ball scores as the duel does."""
    a_side = (-10.0, -10.0)  # A hides part of the zone from here; B, beyond the zone, none
    duel_track, duel = static_half(a_side, A_XY, B_XY)
    ball_track, ball = _ball_half(a_side, A_XY)
    with_b = visibility_series(duel_track, duel, OFFICIAL, CFG)
    with_ball = visibility_series(ball_track, ball, OFFICIAL, CFG)
    assert 0.0 < with_b.v_mean < 1.0
    np.testing.assert_array_equal(with_ball.visible, with_b.visible)
    np.testing.assert_allclose(with_ball.distance_m, with_b.distance_m, rtol=1e-6)
    assert not with_ball.missing.any()
    assert not np.isnan(with_ball.v_draws).any()


def test_the_ball_is_no_body() -> None:
    """Looking along A -> B from beyond B, B's body hides the zone; the ball never does."""
    beyond = (8.0, 0.0)
    duel_track, duel = static_half(beyond, A_XY, B_XY)
    ball_track, ball = _ball_half(beyond, A_XY)
    assert visibility_series(duel_track, duel, OFFICIAL, CFG).v_mean == 0.0
    assert visibility_series(ball_track, ball, OFFICIAL, CFG).v_mean == 1.0


def test_the_contact_zone_rides_with_a() -> None:
    """The ball's offset is taken at t0, and the zone keeps it from A all through the window."""
    t = np.linspace(0.0, 1.0, 50)
    a_xy = np.stack([-10.0 + 9.6 * t, np.zeros(50)], axis=1)  # A runs to (-0.4, 0) at t0
    blocker = (0.0, -5.0)  # between the referee and the zone at t0, and only then
    track, incident = _ball_half(SIDE_ON, a_xy, others_xy=[blocker])
    series = visibility_series(track, incident, OFFICIAL, CFG)
    midpoint_x = a_xy[:, 0] + BALL_OFFSET[0] / 2
    np.testing.assert_allclose(series.distance_m, np.hypot(midpoint_x, SIDE_ON[1]), rtol=1e-5)
    assert series.v[0] == 1.0
    assert series.v[-1] == 0.0


def test_a_ball_incident_needs_only_the_official_and_a() -> None:
    track, incident = _ball_half(SIDE_ON, A_XY, absent={A: {5, 6}}, interpolated={A: {10}})
    series = visibility_series(track, incident, OFFICIAL, CFG)
    assert np.flatnonzero(series.missing).tolist() == [5, 6]
    assert np.flatnonzero(series.interpolated).tolist() == [10]
    assert not np.isnan(np.delete(series.v_draws, [5, 6], axis=1)).any()


@pytest.mark.parametrize(
    ("incident", "official", "message"),
    [
        pytest.param(Incident("OTHER", 1, 49, A, B), OFFICIAL, "OTHER", id="other match"),
        pytest.param(Incident(MATCH_ID, 2, 49, A, B), OFFICIAL, "half 2", id="other half"),
        pytest.param(Incident(MATCH_ID, 1, 49, A, B), 99, "track 99", id="unknown official"),
        pytest.param(Incident(MATCH_ID, 1, 49, A, 98), OFFICIAL, "track 98", id="unknown B"),
        pytest.param(Incident(MATCH_ID, 1, 49, A, B), A, "not an official", id="player"),
        pytest.param(Incident(MATCH_ID, 1, 49, OFFICIAL, B), OFFICIAL, "official", id="A is"),
        pytest.param(
            Incident(MATCH_ID, 1, 49, 98, None, BALL_OFFSET), OFFICIAL, "track 98", id="ball, no A"
        ),
        pytest.param(
            Incident(MATCH_ID, 1, 49, OFFICIAL, None, BALL_OFFSET),
            OFFICIAL,
            "official",
            id="ball, A is",
        ),
    ],
)
def test_rejects_an_incident_the_half_cannot_score(
    incident: Incident, official: int, message: str
) -> None:
    track, _ = static_half(SIDE_ON, A_XY, B_XY)
    with pytest.raises(ValueError, match=message):
        visibility_series(track, incident, official, CFG)


def test_one_incident_with_64_draws_scores_in_under_half_a_second() -> None:
    """Roadmap M2: on the real DFL clip, 21 players and 3 officials, after JIT warm-up."""
    track = HalfTrack.read(DFL_CLIP)
    incident = Incident(track.match_id, track.half, t0_frame=38_102, player_a=11, player_b=24)
    assert CFG.uncertainty.n_draws == 64
    visibility_series(track, incident, 1, CFG)  # compile
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        series = visibility_series(track, incident, 1, CFG)
        timings.append(time.perf_counter() - start)
    assert isinstance(series, VisibilitySeries)
    assert not series.missing.any()
    assert min(timings) < 0.5, f"{min(timings):.3f} s"
