"""SoccerTrack v2: small files with the exact shape of the real ones (see docs/DATA_NOTES.md)."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

# (frame, track_id, role, jersey, team, player_id, x_m, y_m); frame is 0-based.
GsrObject = tuple[int, int, str, str | None, str | None, int | None, float | None, float | None]


def _pitch_box(x: float | None, y: float | None) -> dict[str, float | None]:
    return {
        f"{axis}_bottom_{side}": (x if axis == "x" else y)
        for side in ("left", "middle", "right")
        for axis in ("x", "y")
    }


def write_gsr(
    path: Path, objects: Sequence[GsrObject], sequence_id: str = "901", seq_length: int = 10
) -> Path:
    def image_id(frame: int) -> str:
        return f"3{sequence_id}{frame + 1:06d}"

    annotations: list[dict[str, Any]] = []
    for frame in range(seq_length):
        annotations.append(
            {
                "id": image_id(frame) + "P",
                "image_id": image_id(frame),
                "video_id": sequence_id,
                "supercategory": "pitch",
                "category_id": 5,
                "lines": {},
            }
        )
    for rank, (frame, track, role, jersey, team, player_id, x, y) in enumerate(objects):
        annotations.append(
            {
                "id": f"{image_id(frame)}{rank % 100:02d}",
                "image_id": image_id(frame),
                "track_id": track,
                "supercategory": "object",
                "category_id": 1,
                "attributes": {
                    "role": role,
                    "jersey": jersey,
                    "team": team,
                    "player_id": player_id,
                },
                "bbox_image": {"x": 1, "y": 2, "x_center": 3.0, "y_center": 4.0, "w": 5, "h": 6},
                "bbox_pitch": _pitch_box(x, y),
                "bbox_pitch_raw": _pitch_box(x, y),
            }
        )
    document = {
        "info": {
            "version": "1.3",
            "id": sequence_id,
            "name": "CLPD-test",
            "frame_rate": 25,
            "seq_length": seq_length,
        },
        "images": [
            {"is_labeled": True, "image_id": image_id(f), "file_name": f"{f + 1:06d}.jpg"}
            for f in range(seq_length)
        ],
        "annotations": annotations,
        "categories": [{"supercategory": "object", "id": 1, "name": "player"}],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def write_bas(
    path: Path, match_id: str, actions: Sequence[dict[str, Any]], clock: str | None = None
) -> Path:
    document = {
        "match_id": match_id,
        "fps": 25.0,
        "clock": clock or "ms from the first frame of the half's released video",
        "actions": list(actions),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def bas_action(
    half: int, frame0: int, label: str = "PASS", team: str = "left", player_id: str | None = "7"
) -> dict[str, Any]:
    position = frame0 * 40
    return {
        "gameTime": f"{half} - 0:{frame0 // 25:02d}",
        "label": label,
        "position": str(position),
        "frame": frame0 + 1,
        "team": team,
        "player_id": player_id,
    }


@pytest.fixture
def gsr_writer() -> Callable[..., Path]:
    return write_gsr


@pytest.fixture
def bas_writer() -> Callable[..., Path]:
    return write_bas


@pytest.fixture
def action() -> Callable[..., dict[str, Any]]:
    return bas_action
