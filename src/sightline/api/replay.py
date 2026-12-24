"""The tagger's replay of one candidate, and checking a label against the tracking.

The replay runs from `tagger.before_s` before the candidate's t0 to `tagger.after_s` after,
clipped to the half, and holds every tracked person (officials included) and the ball,
frame by frame. Positions are rounded to the centimetre, the DFL tracking's resolution.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from sightline.api.models import BallPath, EventRef, Person, Suggested
from sightline.config import Config
from sightline.data.datasets import Dataset, dataset_dir
from sightline.data.dfl.ingest import ball_path
from sightline.data.tracks import OFFICIAL_ROLES, half_path, read_frames
from sightline.incidents.labels import ContactType, Outcome
from sightline.incidents.model import Source
from sightline.incidents.store import StoredCandidate

FOUL_EVENT = "Foul"  # a DFL foul the referee gave


@dataclass(frozen=True)
class Replay:
    first_frame: int
    last_frame: int
    people: list[Person]
    ball: BallPath


def replay(cfg: Config, parquet_root: Path, stored: StoredCandidate) -> Replay:
    """Every tracked person and the ball over the candidate's replay window."""
    incident = stored.candidate.incident
    t0 = incident.t0_frame
    first = max(t0 - cfg.frames(cfg.tagger.before_s), 0)
    last = t0 + cfg.frames(cfg.tagger.after_s)
    track_path, ball_file = _paths(parquet_root, stored)
    rows = read_frames(track_path, first, last)
    if rows.height:
        last = min(last, int(rows["frame"].max()))  # type: ignore[arg-type]
    n_frames = last - first + 1
    people = [_person(group, first, n_frames) for group in _by_track(rows)]
    return Replay(first, last, people, _ball(ball_file, incident.half, first, n_frames))


def suggestion(stored: StoredCandidate) -> Suggested:
    """The candidate's t0, A and B, with the referee's decision taken from DFL's events."""
    c = stored.candidate
    fouled = any(e.label == FOUL_EVENT for e in c.events)
    return Suggested(
        t0_frame=c.incident.t0_frame,
        player_a=c.incident.player_a,
        player_b=c.incident.player_b,
        outcome=Outcome.FOUL_GIVEN if fouled else Outcome.PLAY_ON,
        contact_type=ContactType.HANDBALL if c.source is Source.DFL_HANDBALL else None,
    )


def events(stored: StoredCandidate) -> list[EventRef]:
    return [EventRef(event_id=e.event_id, label=e.label) for e in stored.candidate.events]


def label_players(
    parquet_root: Path,
    stored: StoredCandidate,
    window: tuple[int, int],
    is_duel: bool,
    t0_frame: int | None,
    player_a: int | None,
    player_b: int | None,
) -> tuple[str | None, str | None]:
    """The person ids of a duel's A and B, checked against the tracking at its t0.

    Raises ValueError unless t0 lies in the replay `window` and A and B are opposing
    players tracked at t0 (B may be None: the ball). Not a duel: (None, None), unchecked.
    """
    if not is_duel:
        return None, None
    if t0_frame is None:
        raise ValueError("a duel needs a t0 frame")
    if player_a is None:
        raise ValueError("a duel needs player A")
    first, last = window
    if not first <= t0_frame <= last:
        raise ValueError(f"t0 {t0_frame} is outside the replay window ({first} to {last})")
    track_path, _ = _paths(parquet_root, stored)
    at_t0 = read_frames(track_path, t0_frame, t0_frame).select(
        "track_id", "person_id", pl.col("role").cast(pl.String), pl.col("team").cast(pl.String)
    )
    tracked = {track_id: (person, role, team) for track_id, person, role, team in at_t0.rows()}

    def player(name: str, track_id: int) -> tuple[str, str | None]:
        if track_id not in tracked:
            raise ValueError(f"player {name} (track {track_id}) isn't tracked at frame {t0_frame}")
        person, role, team = tracked[track_id]
        if role in OFFICIAL_ROLES:
            raise ValueError(f"player {name} (track {track_id}) is an official")
        return person, team

    person_a, team_a = player("A", player_a)
    if player_b is None:
        return person_a, None
    person_b, team_b = player("B", player_b)
    if player_b != player_a and team_a == team_b:  # the same player twice: Label says so
        raise ValueError(f"players A and B (tracks {player_a}, {player_b}) must be opponents")
    return person_a, person_b


def _paths(parquet_root: Path, stored: StoredCandidate) -> tuple[Path, Path]:
    folder = dataset_dir(parquet_root, Dataset(stored.dataset))
    i = stored.candidate.incident
    return half_path(folder, i.match_id, i.half), ball_path(folder, i.match_id, i.half)


def _by_track(rows: pl.DataFrame) -> list[pl.DataFrame]:
    return rows.sort("track_id", "frame").partition_by("track_id", maintain_order=True)


def _person(rows: pl.DataFrame, first: int, n_frames: int) -> Person:
    index = rows["frame"].to_numpy() - first
    jerseys = rows["jersey"].drop_nulls()
    return Person(
        track_id=int(rows["track_id"][0]),
        role=str(rows["role"].cast(pl.String)[0]),
        team=rows["team"].cast(pl.String)[0],
        jersey=int(jerseys[0]) if len(jerseys) else None,
        x_m=_series(rows["x_m"].to_numpy(), index, n_frames),
        y_m=_series(rows["y_m"].to_numpy(), index, n_frames),
    )


def _ball(path: Path, half: int, first: int, n_frames: int) -> BallPath:
    if not path.exists():
        missing: list[float | None] = [None] * n_frames
        return BallPath(x_m=missing, y_m=missing, z_m=missing, alive=[False] * n_frames)
    rows = (
        pl.scan_parquet(path)
        .filter((pl.col("half") == half) & pl.col("frame").is_between(first, first + n_frames - 1))
        .select("frame", "x_m", "y_m", "z_m", "alive")
        .collect()
    )
    index = rows["frame"].to_numpy() - first
    alive = np.zeros(n_frames, dtype=bool)
    alive[index] = rows["alive"].to_numpy()
    return BallPath(
        x_m=_series(rows["x_m"].to_numpy(), index, n_frames),
        y_m=_series(rows["y_m"].to_numpy(), index, n_frames),
        z_m=_series(rows["z_m"].to_numpy(), index, n_frames),
        alive=alive.tolist(),
    )


def _series(values: npt.ArrayLike, index: npt.ArrayLike, n_frames: int) -> list[float | None]:
    """Values placed at `index` in a list of `n_frames`, rounded to 1 cm; None elsewhere."""
    out = np.full(n_frames, np.nan)
    out[np.asarray(index)] = np.asarray(values, dtype=np.float64)
    return [None if math.isnan(v) else round(v, 2) for v in out.tolist()]
