"""SoccerTrack v2 GSR reader: object records become 0-based-frame rows of the raw tracking table."""

from collections.abc import Callable
from pathlib import Path

import pytest

from sightline.data.soccertrack.gsr import read_gsr, read_gsr_info
from sightline.data.tracks import RAW_SCHEMA


def test_reads_objects_with_zero_based_frames(
    tmp_path: Path, gsr_writer: Callable[..., Path]
) -> None:
    path = gsr_writer(
        tmp_path / "900001_1st.json",
        [
            (0, 1, "player", "12", "left", 170959, -23.1, -21.76),
            (1, 1, "player", "12", "left", 170959, -22.05, -21.76),
            (1, 3, "goalkeeper", "51", "right", 170961, 47.25, -1.36),
        ],
        sequence_id="903",
        seq_length=5,
    )
    result = read_gsr(path, "900001", 1)
    assert result.info.sequence_id == "903"
    assert result.info.seq_length == 5
    assert dict(result.table.schema) == RAW_SCHEMA
    assert result.table.select(
        "frame", "track_id", "role", "jersey", "team", "person_id"
    ).rows() == [
        (0, 1, "player", 12, "left", "170959"),
        (1, 1, "player", 12, "left", "170959"),
        (1, 3, "goalkeeper", 51, "right", "170961"),
    ]
    assert result.table["x_m"].to_list() == pytest.approx([-23.1, -22.05, 47.25])


def test_missing_identity_fields_become_null(
    tmp_path: Path, gsr_writer: Callable[..., Path]
) -> None:
    path = gsr_writer(tmp_path / "h.json", [(0, 9, "referee", "", None, None, 0.0, 0.0)])
    row = read_gsr(path, "m", 1).table.row(0, named=True)
    assert (row["role"], row["jersey"], row["team"], row["person_id"]) == (
        "referee",
        None,
        None,
        None,
    )


def test_skips_and_counts_null_positions(tmp_path: Path, gsr_writer: Callable[..., Path]) -> None:
    path = gsr_writer(
        tmp_path / "h.json",
        [(0, 1, "player", "5", "left", 1, None, None), (0, 2, "player", "6", "left", 2, 1.0, 1.0)],
    )
    result = read_gsr(path, "m", 1)
    assert result.table.height == 1
    assert result.null_positions_skipped == 1


def test_rejects_unknown_role(tmp_path: Path, gsr_writer: Callable[..., Path]) -> None:
    path = gsr_writer(tmp_path / "h.json", [(0, 1, "coach", "1", "left", 1, 0.0, 0.0)])
    with pytest.raises(ValueError, match="unknown role"):
        read_gsr(path, "m", 1)


def test_rejects_image_id_from_another_half(
    tmp_path: Path, gsr_writer: Callable[..., Path]
) -> None:
    path = gsr_writer(tmp_path / "h.json", [(0, 1, "player", "1", "left", 1, 0.0, 0.0)])
    path.write_text(path.read_text().replace('"id": "901"', '"id": "902"', 1))
    with pytest.raises(ValueError, match="prefix"):
        read_gsr(path, "m", 1)


def test_info_is_read_without_the_rest(tmp_path: Path, gsr_writer: Callable[..., Path]) -> None:
    path = gsr_writer(tmp_path / "h.json", [], sequence_id="917", seq_length=3)
    assert read_gsr_info(path).seq_length == 3
