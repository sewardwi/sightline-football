"""Track cleaning, shared by every dataset: sort, de-duplicate, fill short gaps, velocity."""

import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sightline.config import TrackingConfig
from sightline.data.tracks import (
    TRACK_SCHEMA,
    HalfTrack,
    clean_tracks,
    read_frames,
    read_half,
    write_half,
)

CFG = TrackingConfig(fps=25, max_interp_gap_frames=5, velocity_window_frames=5)


def _raw(frames: list[int], xs: list[float], track_id: int = 1, ys: list[float] | None = None):
    n = len(frames)
    return pl.DataFrame(
        {
            "match_id": ["m"] * n,
            "half": [1] * n,
            "frame": frames,
            "track_id": [track_id] * n,
            "person_id": [str(1000 + track_id)] * n,
            "role": ["player"] * n,
            "jersey": [7] * n,
            "team": ["left"] * n,
            "x_m": xs,
            "y_m": ys if ys is not None else [0.0] * n,
        }
    )


def test_sorts_and_keeps_first_duplicate() -> None:
    raw = _raw([2, 0, 1, 1], [2.0, 0.0, 1.0, 9.0])
    df, stats = clean_tracks(raw, CFG)
    assert df["frame"].to_list() == [0, 1, 2]
    assert df["x_m"].to_list() == [0.0, 1.0, 2.0]
    assert stats.duplicates_dropped == 1


def test_fills_short_gap_linearly() -> None:
    df, stats = clean_tracks(_raw([0, 4], [0.0, 4.0], ys=[0.0, -2.0]), CFG)
    assert df["frame"].to_list() == [0, 1, 2, 3, 4]
    assert df["x_m"].to_list() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
    assert df["y_m"].to_list() == pytest.approx([0.0, -0.5, -1.0, -1.5, -2.0])
    assert df["interpolated"].to_list() == [False, True, True, True, False]
    assert (stats.gaps_filled, stats.rows_interpolated, stats.long_gaps) == (1, 3, ())


def test_gap_at_the_limit_is_filled_and_a_longer_one_reported() -> None:
    # 5 missing frames (0 -> 6) is filled; 6 missing frames (6 -> 13) is not.
    df, stats = clean_tracks(_raw([0, 6, 13], [0.0, 6.0, 13.0]), CFG)
    assert df["frame"].to_list() == [0, 1, 2, 3, 4, 5, 6, 13]
    assert stats.long_gaps == (6,)


def test_no_filling_when_disabled() -> None:
    cfg = TrackingConfig(fps=25, max_interp_gap_frames=0, velocity_window_frames=5)
    df, stats = clean_tracks(_raw([0, 2], [0.0, 2.0]), cfg)
    assert df.height == 2
    assert stats.long_gaps == (1,)


def test_filled_rows_copy_identity_from_the_row_before() -> None:
    df, _ = clean_tracks(_raw([10, 12], [0.0, 1.0], track_id=4), CFG)
    filled = df.filter(pl.col("interpolated"))
    assert filled.select(
        "match_id", "half", "track_id", "person_id", "role", "jersey", "team"
    ).rows() == [("m", 1, 4, "1004", "player", 7, "left")]


def test_velocity_is_exact_for_constant_speed() -> None:
    frames = list(range(10))
    df, _ = clean_tracks(
        _raw(frames, [0.12 * f for f in frames], ys=[-0.04 * f for f in frames]), CFG
    )
    vx = df["vx_mps"].to_list()
    assert vx[:2] == [None, None]
    assert vx[-2:] == [None, None]
    assert vx[2:-2] == pytest.approx([3.0] * 6, rel=1e-5)  # 0.12 m/frame at 25 fps
    assert df["vy_mps"].to_list()[2:-2] == pytest.approx([-1.0] * 6, rel=1e-5)


def test_velocity_is_null_across_an_unfilled_gap() -> None:
    frames = [0, 1, 2, 3, 4, 20, 21, 22, 23, 24]
    df, _ = clean_tracks(_raw(frames, [float(f) for f in frames]), CFG)
    assert df["vx_mps"].null_count() == 8  # only frames 2 and 22 have t-2..t+2 contiguous


def test_tracks_do_not_mix() -> None:
    raw = pl.concat([_raw([0, 2], [0.0, 2.0], track_id=1), _raw([1, 3], [5.0, 7.0], track_id=2)])
    df, stats = clean_tracks(raw, CFG)
    assert df.filter(pl.col("track_id") == 2)["x_m"].to_list() == [5.0, 6.0, 7.0]
    assert stats.gaps_filled == 2


def test_output_schema_and_parquet_round_trip(tmp_path: Path) -> None:
    df, _ = clean_tracks(_raw([0, 3], [0.0, 3.0]), CFG)
    assert dict(df.schema) == TRACK_SCHEMA
    path = tmp_path / "m_1.parquet"
    write_half(df, path)
    assert read_half(path).equals(df)


def test_read_frames_returns_only_the_window(tmp_path: Path) -> None:
    raw = pl.concat([_raw(list(range(10)), [0.0] * 10, track_id=t) for t in (2, 1)])
    df, _ = clean_tracks(raw, CFG)
    path = tmp_path / "m_1.parquet"
    write_half(df, path)
    window = read_frames(path, 3, 5)
    assert window.select("frame", "track_id").rows() == [(f, t) for f in (3, 4, 5) for t in (1, 2)]


@settings(max_examples=60, deadline=None)
@given(
    frames=st.lists(st.integers(0, 200), min_size=1, max_size=60, unique=True),
    seed=st.integers(0, 2**32 - 1),
)
def test_original_rows_survive_and_fills_stay_inside_short_gaps(
    frames: list[int], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-60, 60, len(frames)).astype(np.float32).tolist()
    df, stats = clean_tracks(_raw(frames, xs), CFG)

    out_frames = df["frame"].to_list()
    assert out_frames == sorted(set(out_frames))
    original = df.filter(~pl.col("interpolated"))
    assert dict(zip(original["frame"], original["x_m"], strict=True)) == dict(
        zip(frames, xs, strict=True)
    )
    known = sorted(frames)
    gaps = [b - a - 1 for a, b in itertools.pairwise(known)]
    assert stats.rows_interpolated == sum(g for g in gaps if 0 < g <= CFG.max_interp_gap_frames)
    assert sorted(stats.long_gaps) == sorted(g for g in gaps if g > CFG.max_interp_gap_frames)


def _half(*tracks: pl.DataFrame) -> pl.DataFrame:
    df, _ = clean_tracks(pl.concat(tracks), CFG)
    return df


def test_half_track_indexes_one_half_by_frame(tmp_path: Path) -> None:
    df = _half(_raw([5, 6, 7, 8], [0.0] * 4, track_id=2), _raw([6, 7, 9], [1.0] * 3, track_id=1))
    track = HalfTrack(df)
    assert (track.match_id, track.half) == ("m", 1)
    assert track.track_ids == (1, 2)
    assert track.role(2) == "player"
    window = track.frames(6, 7)
    assert window.select("frame", "track_id").rows() == [(6, 1), (6, 2), (7, 1), (7, 2)]
    assert dict(window.schema) == TRACK_SCHEMA
    assert track.frames(20, 30).height == 0
    assert track.frames(-10, 5).height == 1

    path = tmp_path / "m_1.parquet"
    write_half(df, path)
    assert HalfTrack.read(path).frames(0, 100).equals(track.frames(0, 100))


def test_half_track_rejects_an_unknown_track() -> None:
    track = HalfTrack(_half(_raw([0, 1], [0.0, 0.0])))
    with pytest.raises(ValueError, match="track 9"):
        track.role(9)


@pytest.mark.parametrize(
    "tables",
    [
        pytest.param(lambda: [_raw([0], [0.0]).clear()], id="empty"),
        pytest.param(
            lambda: [_raw([0], [0.0]), _raw([0], [0.0], track_id=2).with_columns(half=2)],
            id="two halves",
        ),
        pytest.param(
            lambda: [_raw([0], [0.0]), _raw([1], [0.0]).with_columns(role=pl.lit("referee"))],
            id="a track with two roles",
        ),
    ],
)
def test_half_track_rejects_a_table_that_is_not_one_clean_half(
    tables: Callable[[], list[pl.DataFrame]],
) -> None:
    raw = pl.concat(tables(), how="vertical_relaxed")
    with pytest.raises(ValueError, match=r"\w"):
        HalfTrack(_half(raw))
