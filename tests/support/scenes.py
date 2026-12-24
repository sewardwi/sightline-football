"""Synthetic scenes for the geometry and visibility tests, and a brute-force V to check them.

A scene is the official, duel players A and B, and any other bodies, in centre-origin
metres. `track_table` and `static_half` turn one into a tracking table so the whole engine
can run on it; `brute_force_visible` answers the same question by sampling every sight
line densely instead of solving for the intersection.
"""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import polars as pl

from sightline.data.tracks import TRACK_SCHEMA, HalfTrack
from sightline.incidents.model import Incident

MATCH_ID = "SYNTHETIC"
OFFICIAL, A, B = 1, 2, 3  # track ids; other bodies are numbered from 4
FIRST_OTHER = 4

FloatArray = npt.NDArray[np.float64]


def track_table(
    positions: Mapping[int, npt.ArrayLike],
    roles: Mapping[int, str],
    frames: Sequence[int] | npt.NDArray[np.int_],
    absent: Mapping[int, Iterable[int]] | None = None,
    interpolated: Mapping[int, Iterable[int]] | None = None,
    half: int = 1,
    teams: Mapping[int, str] | None = None,
) -> pl.DataFrame:
    """A cleaned tracking table: each track at a fixed (2,) or per-frame (F, 2) position.

    `absent` drops a track's rows at the given frames; `interpolated` marks them gap-filled.
    Officials have no team; A's team is `left`, B's `right`, and the rest alternate, unless
    `teams` gives a track's team.
    """
    frames = np.asarray(frames)
    absent = absent or {}
    interpolated = interpolated or {}
    teams = teams or {}
    columns: dict[str, list[object]] = {name: [] for name in TRACK_SCHEMA}
    for track_id, xy in positions.items():
        xy = np.broadcast_to(np.asarray(xy, dtype=np.float64), (len(frames), 2))
        role = roles.get(track_id, "player")
        official = role in ("referee", "assistant_referee")
        team = None if official else teams.get(track_id, _team(track_id))
        gone = set(absent.get(track_id, ()))
        filled = set(interpolated.get(track_id, ()))
        for frame, (x_m, y_m) in zip(frames.tolist(), xy.tolist(), strict=True):
            if frame in gone:
                continue
            row = {
                "match_id": MATCH_ID,
                "half": half,
                "frame": frame,
                "track_id": track_id,
                "person_id": f"P{track_id}",
                "role": role,
                "jersey": None,
                "team": team,
                "x_m": x_m,
                "y_m": y_m,
                "interpolated": frame in filled,
                "vx_mps": None,
                "vy_mps": None,
            }
            for name, value in row.items():
                columns[name].append(value)
    return pl.DataFrame(columns, schema=TRACK_SCHEMA)


def _team(track_id: int) -> str:
    if track_id == A:
        return "left"
    if track_id == B:
        return "right"
    return "left" if track_id % 2 == 0 else "right"


def static_half(
    official_xy: npt.ArrayLike,
    a_xy: npt.ArrayLike,
    b_xy: npt.ArrayLike,
    others_xy: Sequence[npt.ArrayLike] = (),
    n_frames: int = 50,
    official_role: str = "referee",
    absent: Mapping[int, Iterable[int]] | None = None,
    interpolated: Mapping[int, Iterable[int]] | None = None,
) -> tuple[HalfTrack, Incident]:
    """A half where nobody moves for `n_frames` frames, and the duel at its last frame."""
    positions = {OFFICIAL: official_xy, A: a_xy, B: b_xy}
    positions |= {FIRST_OTHER + i: xy for i, xy in enumerate(others_xy)}
    table = track_table(positions, {OFFICIAL: official_role}, range(n_frames), absent, interpolated)
    incident = Incident(MATCH_ID, 1, n_frames - 1, player_a=A, player_b=B)
    return HalfTrack(table), incident


def as_float32(xy: npt.ArrayLike) -> FloatArray:
    """Positions rounded as the tracking table stores them (float32), back in float64."""
    return np.asarray(xy, dtype=np.float32).astype(np.float64)


def brute_force_visible(
    eye: npt.ArrayLike,
    points: npt.ArrayLike,
    centres: npt.ArrayLike,
    radii: npt.ArrayLike,
    heights: npt.ArrayLike,
    step_m: float = 0.01,
) -> npt.NDArray[np.bool_]:
    """Which contact points the eye can see, by sampling each sight line every `step_m`.

    A sight line is blocked if any sample lies inside a body (within its radius, between
    the ground and its height), unless the contact point is inside that body's footprint.
    A body whose footprint holds the eye is only the half of it beyond the eye: the part
    on the far side of the vertical plane through the eye, square to the line from the
    eye to the body's centre.
    """
    eye = np.asarray(eye, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    radii = np.asarray(radii, dtype=np.float64)
    heights = np.asarray(heights, dtype=np.float64)
    visible = np.ones(len(points), dtype=bool)
    for i, point in enumerate(points):
        n = int(np.ceil(np.linalg.norm(point - eye) / step_m)) + 1
        samples = eye + np.linspace(0.0, 1.0, n)[:, None] * (point - eye)
        for centre, radius, height in zip(centres, radii, heights, strict=True):
            if np.hypot(*(point[:2] - centre)) <= radius:
                continue  # a body never blocks a point inside its own footprint
            inside = (np.hypot(*(samples[:, :2] - centre).T) <= radius) & (
                (samples[:, 2] >= 0) & (samples[:, 2] <= height)
            )
            to_centre = centre - eye[:2]
            if np.hypot(*to_centre) <= radius:  # the eye is inside: keep the half beyond it
                inside &= (samples[:, :2] - eye[:2]) @ to_centre > 0
            if inside.any():
                visible[i] = False
                break
    return visible
