"""V(t): the share of the contact zone an official can see, frame by frame.

    V(t) = (1/N) * sum over contact points p_i(t) of [segment e(t) -> p_i(t) misses B(t)]

e(t) is the official's eye, `official.eye_height_m` above their tracked position; the
p_i(t) are the N contact-zone points between duel players A and B (`contact_points`);
B(t) is every tracked body at frame t except the official's own, A and B included, each
a vertical cylinder (`body.radius_m`, `body.height_m`) at its tracked position. A body
never blocks a contact point inside its own footprint (within its radius of its centre).

In a handball the ball stands in for B (`Incident.ball_offset_m`): the zone lies between A
and the point at the ball's offset from A at t0, which moves with A through the window.
The ball is no body, so it never blocks a sight line.

A body whose footprint holds the official's eye (tracking puts them within one radius of
each other) counts only as the half of it beyond the eye: it blocks the sight lines that
head towards its centre's side of the eye and none that head away. A body just outside
the eye blocks that same half-plane of directions, so V doesn't jump as a body crosses
the rim. A body centred exactly on the eye has no side, and blocks nothing.

`visibility_series` computes V over the window of `window.seconds` ending at the contact
frame t0, plus the same series for each jittered copy of the positions
(`uncertainty.*`). A frame is scored only when the official, A and B are all tracked in
it; otherwise it is reported missing and left out of every mean, never scored as 0.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sightline.config import Config
from sightline.data.tracks import OFFICIAL_ROLES, HalfTrack
from sightline.geometry.intersect import segments_blocked_batch
from sightline.incidents.model import Incident
from sightline.visibility.contact import contact_points
from sightline.visibility.jitter import jitter_positions

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class VisibilitySeries:
    """V(t) over one incident's window for one official, and under position jitter.

    Arrays are read-only. F is the window's length in frames, N the number of contact
    points, D the number of jitter draws.
    """

    incident: Incident
    official_track_id: int
    official_role: str  # "referee" or "assistant_referee"
    frames: IntArray  # (F,) the window's frame numbers, ending at t0
    v: FloatArray  # (F,) V(t); NaN where missing
    visible: BoolArray  # (F, N) sight line to each contact point clear; False where missing
    missing: BoolArray  # (F,) not scored: the official, A or B untracked (or A on B)
    interpolated: BoolArray  # (F,) the official, A or B at a gap-filled position
    distance_m: FloatArray  # (F,) official to the A-B midpoint; NaN if any is untracked
    v_draws: FloatArray  # (D, F) V(t) with every position jittered; NaN where not scored

    def __post_init__(self) -> None:
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    @property
    def v_mean(self) -> float:
        """V-bar: mean V over the scored frames; NaN if none was scored."""
        return float(_mean_scored(self.v))

    @property
    def v_mean_draws(self) -> FloatArray:
        """(D,) V-bar of each jitter draw, each over its own scored frames."""
        return _mean_scored(self.v_draws)


def visibility_series(
    track: HalfTrack,
    incident: Incident,
    official_track_id: int,
    cfg: Config,
    rng: np.random.Generator | None = None,
) -> VisibilitySeries:
    """V(t) for one official over the window ending at the incident's contact frame.

    `rng` drives the position jitter; by default it is seeded with `uncertainty.seed`, so
    the same data and config always give the same result. Raises ValueError if the
    incident isn't in this half, a track isn't in it, the official isn't a referee or
    assistant, or A or B is an official.
    """
    _check(track, incident, official_track_id)
    t0 = incident.t0_frame
    frames = np.arange(t0 - cfg.window_frames + 1, t0 + 1, dtype=np.int64)
    players = (
        (incident.player_a,)
        if incident.player_b is None
        else (incident.player_a, incident.player_b)
    )
    ids = (official_track_id, *players)
    track_ids, xy, present, interpolated = _window(track, frames, ids)
    k_official, *k_players = (int(np.searchsorted(track_ids, t)) for t in ids)
    k_a = k_players[0]
    k_b = k_players[1] if len(k_players) > 1 else None

    # Score the tracked positions and every jittered copy in one batch: (1 + D) x F frames.
    rng = rng if rng is not None else np.random.default_rng(cfg.uncertainty.seed)
    runs_xy = np.concatenate([xy[None], jitter_positions(xy, cfg.uncertainty, rng)])
    runs_present = np.broadcast_to(present, (len(runs_xy), *present.shape))
    n_runs, n_frames, n_tracks = runs_present.shape
    runs_xy = runs_xy.reshape(-1, n_tracks, 2)
    runs_present = runs_present.reshape(-1, n_tracks)
    b_xy, b_present = _partner(runs_xy, runs_present, k_a, k_b, incident.ball_offset_m)
    visible, scored = _score_frames(runs_xy, runs_present, k_official, k_a, b_xy, b_present, cfg)
    visible = visible.reshape(n_runs, n_frames, -1)
    scored = scored.reshape(n_runs, n_frames)
    v = np.where(scored, visible.mean(axis=-1), np.nan)

    midpoint = (xy[:, k_a] + b_xy[:n_frames]) / 2  # the first run is the tracked positions
    distance_m = np.hypot(*(xy[:, k_official] - midpoint).T)  # NaN where anyone is missing
    return VisibilitySeries(
        incident=incident,
        official_track_id=official_track_id,
        official_role=track.role(official_track_id),
        frames=frames,
        v=v[0],
        visible=visible[0],
        missing=~scored[0],
        interpolated=interpolated[:, [k_official, *k_players]].any(axis=1),
        distance_m=distance_m,
        v_draws=v[1:],
    )


def visible_points(
    eyes: npt.ArrayLike,
    points: npt.ArrayLike,
    centres: npt.ArrayLike,
    radii: npt.ArrayLike,
    heights: npt.ArrayLike,
    present: npt.ArrayLike | None = None,
) -> BoolArray:
    """Which contact points each eye can see past the bodies.

    eyes: (..., 3) eye points; points: (..., N, 3) contact points; centres: (..., K, 2)
    occluding bodies (never the official), with radii and heights broadcastable to
    (..., K). `present` (..., K), if given, marks bodies that are tracked; the others
    never block. A body never blocks a point inside its own footprint, and a body whose
    footprint holds the eye blocks only sight lines heading towards its centre's side.
    Returns (..., N) bool: True where the sight line is clear.
    """
    p = np.asarray(points, dtype=np.float64)
    c = np.asarray(centres, dtype=np.float64)
    if p.ndim < 2 or c.ndim != p.ndim or c.shape[-1] != 2 or c.shape[:-2] != p.shape[:-2]:
        raise ValueError(f"points {p.shape} and centres {c.shape} must share batch axes")
    batch, n_points, n_bodies = p.shape[:-2], p.shape[-2], c.shape[-2]
    e = np.asarray(eyes, dtype=np.float64)
    if e.shape != (*batch, 3):
        raise ValueError(f"eyes must have shape {(*batch, 3)}, not {e.shape}")
    # From here on, one flat batch axis: B scenes, each with N points and K bodies.
    n_batch = int(np.prod(batch, dtype=np.int64))
    flat = (n_batch, n_bodies)
    e = e.reshape(n_batch, 3)
    p = p.reshape(n_batch, n_points, 3)
    r = np.broadcast_to(np.asarray(radii, dtype=np.float64), (*batch, n_bodies)).reshape(flat)
    h = np.broadcast_to(np.asarray(heights, dtype=np.float64), (*batch, n_bodies)).reshape(flat)
    tracked = (
        np.ones(flat, dtype=bool)
        if present is None
        else np.broadcast_to(np.asarray(present, dtype=bool), (*batch, n_bodies)).reshape(flat)
    )
    # An untracked body is excluded below, so where it stands doesn't matter.
    c = np.where(tracked[..., None], c.reshape(n_batch, n_bodies, 2), 0.0)
    r2 = r * r

    dx = p[:, :, None, 0] - c[:, None, :, 0]
    dy = p[:, :, None, 1] - c[:, None, :, 1]
    exclude = (dx * dx + dy * dy <= r2[:, None, :]) | ~tracked[:, None, :]  # (B, N, K)

    # The half-plane rule, for the rare bodies whose footprint holds the eye. For a sight
    # line heading towards such a body's side, its half beyond the eye and the whole
    # cylinder block alike, so only sight lines heading away (or along the cut) need
    # excluding.
    to_x = c[:, :, 0] - e[:, None, 0]  # (B, K): eye -> body centre
    to_y = c[:, :, 1] - e[:, None, 1]
    b, k = np.nonzero((to_x * to_x + to_y * to_y <= r2) & tracked)
    if b.size:
        towards = (p[b, :, 0] - e[b, None, 0]) * to_x[b, k, None] + (
            p[b, :, 1] - e[b, None, 1]
        ) * to_y[b, k, None]  # (M, N)
        exclude[b, :, k] |= towards <= 0.0

    starts = np.broadcast_to(e[:, None, :], (n_batch, n_points, 3))
    blocked = segments_blocked_batch(starts, p, c, r, h, exclude)
    return ~blocked.reshape(*batch, n_points)


def _check(track: HalfTrack, incident: Incident, official_track_id: int) -> None:
    if (incident.match_id, incident.half) != (track.match_id, track.half):
        raise ValueError(
            f"the incident is in {incident.match_id} half {incident.half}, "
            f"but the tracking is {track.match_id} half {track.half}"
        )
    role = track.role(official_track_id)
    if role not in OFFICIAL_ROLES:
        raise ValueError(f"track {official_track_id} is a {role}, not an official")
    for name, track_id in (("A", incident.player_a), ("B", incident.player_b)):
        if track_id is not None and track.role(track_id) in OFFICIAL_ROLES:
            raise ValueError(f"player {name} (track {track_id}) is an official")


def _window(
    track: HalfTrack, frames: IntArray, needed: tuple[int, ...]
) -> tuple[IntArray, FloatArray, BoolArray, BoolArray]:
    """Dense arrays over the window: every track seen in it, plus the `needed` ones.

    Returns sorted track ids (K,), positions (F, K, 2) with NaN where untracked, and
    (F, K) masks of tracked and gap-filled positions.
    """
    rows = track.frames(int(frames[0]), int(frames[-1]))
    row_tracks = rows["track_id"].to_numpy()
    track_ids = np.union1d(row_tracks, np.asarray(needed)).astype(np.int64)
    f = rows["frame"].to_numpy() - frames[0]
    k = np.searchsorted(track_ids, row_tracks)
    shape = (len(frames), len(track_ids))
    xy = np.full((*shape, 2), np.nan)
    xy[f, k, 0] = rows["x_m"].to_numpy()
    xy[f, k, 1] = rows["y_m"].to_numpy()
    present = np.zeros(shape, dtype=bool)
    present[f, k] = True
    present &= np.isfinite(xy).all(axis=-1)
    interpolated = np.zeros(shape, dtype=bool)
    interpolated[f, k] = rows["interpolated"].to_numpy()
    return track_ids, xy, present, interpolated & present


def _partner(
    xy: FloatArray,
    present: BoolArray,
    k_a: int,
    k_b: int | None,
    ball_offset_m: tuple[float, float] | None,
) -> tuple[FloatArray, BoolArray]:
    """B's positions (B, 2) and where B is tracked (B,), over B frames of (B, K) tracks.

    B is player B's track (`k_b`), or, when the ball stands in for B, A's position plus the
    ball's offset from A at t0: tracked wherever A is.
    """
    if k_b is not None:
        return xy[:, k_b], present[:, k_b]
    assert ball_offset_m is not None
    return xy[:, k_a] + np.asarray(ball_offset_m, dtype=np.float64), present[:, k_a]


def _score_frames(
    xy: FloatArray,
    present: BoolArray,
    k_official: int,
    k_a: int,
    b_xy: FloatArray,
    b_present: BoolArray,
    cfg: Config,
) -> tuple[BoolArray, BoolArray]:
    """Visible contact points (B, N) and which of the B frames could be scored (B,).

    `xy` and `present` hold every track (B, K); B's positions come apart, as `b_xy` and
    `b_present`, since B may be the ball, which is no track. A frame is scored when the
    official, A and B are tracked and A and B are apart (on the same spot the contact zone
    has no orientation).
    """
    a_xy = xy[:, k_a]
    scored = present[:, k_official] & present[:, k_a] & b_present
    scored &= (a_xy != b_xy).any(axis=-1)
    visible = np.zeros((len(xy), cfg.contact.n_points), dtype=bool)
    rows = np.flatnonzero(scored)
    if rows.size == 0:
        return visible, scored
    bodies = np.delete(np.arange(xy.shape[1]), k_official)  # A and B occlude; the ball can't
    eye_height = np.full((rows.size, 1), cfg.official.eye_height_m)
    visible[rows] = visible_points(
        np.concatenate([xy[rows, k_official], eye_height], axis=1),
        contact_points(a_xy[rows], b_xy[rows], cfg.contact),
        xy[np.ix_(rows, bodies)],
        cfg.body.radius_m,
        cfg.body.height_m,
        present[np.ix_(rows, bodies)],
    )
    return visible, scored


def _mean_scored(v: FloatArray) -> FloatArray:
    """Mean over the last axis, skipping NaN (unscored) frames; NaN if all are."""
    scored = ~np.isnan(v)
    n_scored = scored.sum(axis=-1)
    total = np.where(scored, v, 0.0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean: FloatArray = np.where(n_scored > 0, total / n_scored, np.nan)
    return mean
