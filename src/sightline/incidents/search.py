"""Finding contact in the tracking: closest approach, the whistle, and proximity encounters.

Dataset events say who duelled but not exactly when (DFL logs an event after it happens),
so a candidate's contact frame t0 is found here, in the tracking:

- `closest_approach`: the frame in a window where two players are closest.
- `ball_approach`: the frame in a window where the ball, in play and off the ground, passes
  closest to a player: a handball's contact.
- `whistle_frame`: the frame the ball went dead for an event logged at a given frame, from
  a per-frame in-play mask (DFL's `BallStatus`).
- `proximity_encounters`: every time two opponents come within `radius_m` of each other
  while closing faster than `closing_speed_mps`, the roadmap's proximity rule.

Distances are in metres across the pitch, between tracked foot positions and the ball's
position below it, computed in float64.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from sightline.config import ProximityConfig
from sightline.data.tracks import OFFICIAL_ROLES, TEAMS, HalfTrack

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Approach:
    """Where two players are closest within the frames searched."""

    frame: int
    distance_m: float
    x_m: float  # their midpoint at that frame
    y_m: float
    first_frame: int  # the frames searched
    last_frame: int


@dataclass(frozen=True, eq=False)
class Ball:
    """One half's ball, frame by frame from frame 0.

    `xyz_m` (F, 3) holds x_m, y_m and z_m, NaN where the ball is untracked; `alive` (F,)
    whether it is in play (DFL's `BallStatus`), False where untracked.
    """

    xyz_m: FloatArray
    alive: BoolArray

    def __post_init__(self) -> None:
        if self.xyz_m.ndim != 2 or self.xyz_m.shape[1] != 3:
            raise ValueError(f"xyz_m must be (frames, 3): x_m, y_m, z_m; not {self.xyz_m.shape}")
        if self.alive.shape != (len(self.xyz_m),):
            raise ValueError(
                f"{len(self.xyz_m)} frames of position but {self.alive.shape} of status"
            )


@dataclass(frozen=True)
class BallApproach:
    """Where the ball passes closest to a player within the frames searched.

    `approach.distance_m` is the ball's distance from the player across the pitch, and
    (`approach.x_m`, `approach.y_m`) their midpoint.
    """

    approach: Approach
    offset_m: tuple[float, float]  # the ball's position minus the player's there
    z_m: float  # the ball's height there


@dataclass(frozen=True)
class Encounter:
    """Two opponents within the proximity radius over a run of frames, closing fast in it.

    `approach` is their closest approach within the run, whose frames are
    `approach.first_frame` to `approach.last_frame`. Player A is the one closing faster on
    the other at the moment they close fastest.
    """

    track_a: int
    track_b: int
    approach: Approach
    closing_speed_mps: float  # the fastest the gap between them shrinks, in qualifying frames

    @property
    def pair(self) -> frozenset[int]:
        return frozenset((self.track_a, self.track_b))


def closest_approach(track: HalfTrack, a: int, b: int, first: int, last: int) -> Approach | None:
    """The frame from `first` to `last` (inclusive) where tracks `a` and `b` are closest.

    Frames where either is untracked are skipped; ties go to the earliest frame. A window
    starting before frame 0 starts at 0. None if the two are never tracked together in it.
    """
    first = max(first, 0)
    rows = track.frames(first, last)
    position = [pl.col("x_m").cast(pl.Float64), pl.col("y_m").cast(pl.Float64)]
    pa = rows.filter(pl.col("track_id") == a).select("frame", *position)
    pb = rows.filter(pl.col("track_id") == b).select(
        "frame", position[0].alias("x_b"), position[1].alias("y_b")
    )
    both = pa.join(pb, on="frame", how="inner").sort("frame")
    if both.is_empty():
        return None
    xa, ya = both["x_m"].to_numpy(), both["y_m"].to_numpy()
    xb, yb = both["x_b"].to_numpy(), both["y_b"].to_numpy()
    distance = np.hypot(xb - xa, yb - ya)
    i = int(np.argmin(distance))
    return Approach(
        frame=int(both["frame"][i]),
        distance_m=float(distance[i]),
        x_m=float((xa[i] + xb[i]) / 2),
        y_m=float((ya[i] + yb[i]) / 2),
        first_frame=first,
        last_frame=last,
    )


def ball_approach(
    track: HalfTrack, ball: Ball, a: int, first: int, last: int, min_height_m: float
) -> BallApproach | None:
    """The frame from `first` to `last` (inclusive) where the ball passes closest to track `a`.

    Only frames where `a` and the ball are tracked, the ball is in play, and it is at least
    `min_height_m` up count; ties go to the earliest frame. A window starting before frame
    0 starts at 0. None if no frame counts.
    """
    first = max(first, 0)
    rows = (
        track.frames(first, last)
        .filter((pl.col("track_id") == a) & (pl.col("frame") < len(ball.alive)))
        .select("frame", pl.col("x_m").cast(pl.Float64), pl.col("y_m").cast(pl.Float64))
        .sort("frame")
    )
    frames = rows["frame"].to_numpy()
    ball_xyz = ball.xyz_m[frames]
    counts = ball.alive[frames] & np.isfinite(ball_xyz).all(axis=1)
    counts &= ball_xyz[:, 2] >= min_height_m
    if not counts.any():
        return None
    dx = ball_xyz[:, 0] - rows["x_m"].to_numpy()
    dy = ball_xyz[:, 1] - rows["y_m"].to_numpy()
    distance = np.where(counts, np.hypot(dx, dy), np.inf)
    i = int(np.argmin(distance))
    return BallApproach(
        approach=Approach(
            frame=int(frames[i]),
            distance_m=float(distance[i]),
            x_m=float(rows["x_m"][i] + dx[i] / 2),
            y_m=float(rows["y_m"][i] + dy[i] / 2),
            first_frame=first,
            last_frame=last,
        ),
        offset_m=(float(dx[i]), float(dy[i])),
        z_m=float(ball_xyz[i, 2]),
    )


def dead_ball_starts(alive: npt.ArrayLike) -> IntArray:
    """Frames where the ball goes dead: dead there, in play the frame before.

    `alive` is the per-frame in-play mask of one half, indexed by frame from 0.
    """
    status = np.asarray(alive, dtype=bool)
    starts: IntArray = (np.flatnonzero(status[:-1] & ~status[1:]) + 1).astype(np.int64)
    return starts


def dead_spell_start(alive: npt.ArrayLike, frame: int) -> int | None:
    """The frame the ball went dead, if it is dead at `frame`.

    None if the ball is in play at `frame`, if `frame` is outside the half, or if the ball
    has been dead since the half's first frame (no whistle stopped play).
    """
    status = np.asarray(alive, dtype=bool)
    if not 0 <= frame < len(status) or status[frame]:
        return None
    starts = dead_ball_starts(status)
    before = starts[starts <= frame]
    return int(before[-1]) if before.size else None


def whistle_frame(
    alive: npt.ArrayLike, frame: int, max_before_frames: int, max_after_frames: int
) -> int | None:
    """The frame the ball went dead for an event logged at `frame`.

    If the ball is dead at `frame`, the frame that dead spell began, as long as it was at
    most `max_before_frames` earlier. If the ball is in play, the next frame it goes dead,
    as long as that is at most `max_after_frames` later. Otherwise None: play went on (the
    referee played advantage, or the tracking missed a quick restart).
    """
    status = np.asarray(alive, dtype=bool)
    if not 0 <= frame < len(status):
        return None
    if not status[frame]:
        start = dead_spell_start(status, frame)
        return start if start is not None and frame - start <= max_before_frames else None
    starts = dead_ball_starts(status)
    after = starts[starts > frame]
    return int(after[0]) if after.size and after[0] - frame <= max_after_frames else None


def proximity_encounters(
    track: HalfTrack, cfg: ProximityConfig, alive: npt.ArrayLike | None
) -> list[Encounter]:
    """Every encounter between opponents in a half, in frame order.

    An encounter is a run of consecutive frames in which two players of opposite teams
    (goalkeepers included, officials never) are within `cfg.radius_m` of each other, with
    at least one frame in it where the gap between them shrinks faster than
    `cfg.closing_speed_mps` (from the tracking table's velocities) and, if
    `cfg.ball_in_play_only`, the ball is in play by `alive`. Without an `alive` mask every
    frame counts as in play.
    """
    people = track.table.filter(
        pl.col("team").is_not_null() & ~pl.col("role").is_in(OFFICIAL_ROLES)
    ).select("frame", "track_id", "team", "x_m", "y_m", "vx_mps", "vy_mps")
    if people.is_empty():
        return []
    roster = people.select("track_id", "team").unique().sort("track_id")
    if roster["track_id"].n_unique() != roster.height:
        raise ValueError(f"{track.match_id} half {track.half}: a track changes team mid-half")
    track_ids = roster["track_id"].to_numpy()
    n_frames = int(people["frame"].max()) + 1  # type: ignore[arg-type]
    f = people["frame"].to_numpy()
    k = np.searchsorted(track_ids, people["track_id"].to_numpy())
    xy = np.full((n_frames, len(track_ids), 2), np.nan)
    velocity = np.full_like(xy, np.nan)
    xy[f, k] = people.select("x_m", "y_m").to_numpy().astype(np.float64)
    velocity[f, k] = people.select("vx_mps", "vy_mps").to_numpy().astype(np.float64)

    in_play = np.ones(n_frames, dtype=bool)
    if alive is not None and cfg.ball_in_play_only:
        status = np.asarray(alive, dtype=bool)[:n_frames]
        in_play[:] = False
        in_play[: len(status)] = status

    left_team, right_team = TEAMS
    teams = roster["team"].cast(pl.String).to_numpy()
    encounters = []
    for i in np.flatnonzero(teams == left_team).tolist():
        for j in np.flatnonzero(teams == right_team).tolist():
            encounters += _pair_encounters(xy, velocity, in_play, i, j, track_ids, cfg)
    return sorted(encounters, key=lambda e: (e.approach.frame, e.track_a, e.track_b))


def _pair_encounters(
    xy: FloatArray,
    velocity: FloatArray,
    in_play: BoolArray,
    i: int,
    j: int,
    track_ids: IntArray,
    cfg: ProximityConfig,
) -> list[Encounter]:
    gap = xy[:, j] - xy[:, i]  # (F, 2) from i to j; NaN where either is untracked
    distance = np.hypot(gap[:, 0], gap[:, 1])
    near = distance <= cfg.radius_m  # NaN compares False
    if not near.any():
        return []
    with np.errstate(invalid="ignore", divide="ignore"):
        # How fast the gap shrinks: minus its rate of change, d|gap|/dt = gap . dv / |gap|.
        closing = -np.einsum("fc,fc->f", gap, velocity[:, j] - velocity[:, i]) / distance
    qualifies = near & (closing > cfg.closing_speed_mps) & in_play
    if not qualifies.any():
        return []

    encounters = []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], near.astype(np.int8), [0]])))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if not qualifies[start:stop].any():
            continue
        t0 = start + int(np.argmin(distance[start:stop]))
        fastest = start + int(
            np.argmax(np.where(qualifies[start:stop], closing[start:stop], -np.inf))
        )
        towards_j = gap[fastest] / distance[fastest]
        i_closes = float(velocity[fastest, i] @ towards_j)  # i's speed towards j
        j_closes = float(velocity[fastest, j] @ -towards_j)
        a, b = (i, j) if i_closes >= j_closes else (j, i)
        midpoint = (xy[t0, i] + xy[t0, j]) / 2
        encounters.append(
            Encounter(
                track_a=int(track_ids[a]),
                track_b=int(track_ids[b]),
                approach=Approach(
                    frame=int(t0),
                    distance_m=float(distance[t0]),
                    x_m=float(midpoint[0]),
                    y_m=float(midpoint[1]),
                    first_frame=int(start),
                    last_frame=int(stop - 1),
                ),
                closing_speed_mps=float(closing[fastest]),
            )
        )
    return encounters
