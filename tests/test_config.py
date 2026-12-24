"""config/default.yaml validates, and the config model rejects values the engine can't use."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from sightline.config import DEFAULT_CONFIG_PATH, Config, config_hash, load_config


@pytest.fixture
def raw() -> dict[str, Any]:
    """The default config as a plain dict, for tests to change one value at a time."""
    loaded = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _apply(raw: dict[str, Any], changes: list[tuple[str, Any]]) -> dict[str, Any]:
    """Set dotted paths such as "scoring.bands.-1.upper_m"; integer parts index lists."""
    for dotted, value in changes:
        *parents, leaf = dotted.split(".")
        node: Any = raw
        for key in parents:
            node = node[int(key)] if isinstance(node, list) else node[key]
        if isinstance(node, list):
            node[int(leaf)] = value
        else:
            node[leaf] = value
    return raw


def test_default_config_is_valid() -> None:
    assert isinstance(load_config(), Config)


def test_load_config_reads_a_given_path(tmp_path: Path, raw: dict[str, Any]) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(_apply(raw, [("body.radius_m", 0.25)])), encoding="utf-8")
    assert load_config(path).body.radius_m == 0.25


def test_derived_counts(raw: dict[str, Any]) -> None:
    cfg = Config.model_validate(
        _apply(
            raw,
            [
                ("tracking.fps", 30),
                ("window.seconds", 1.5),
                ("contact.n_offsets", 3),
                ("contact.n_heights", 4),
            ],
        )
    )
    assert cfg.window_frames == 45
    assert cfg.contact.n_points == 12


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param([("body.radius_m", 0.0)], id="zero body radius"),
        pytest.param([("body.height_m", -1.8)], id="negative body height"),
        pytest.param([("body.radius_m", float("nan"))], id="nan"),
        pytest.param([("official.eye_height_m", float("inf"))], id="infinite eye height"),
        pytest.param([("tracking.fps", 0)], id="zero fps"),
        pytest.param([("tracking.fps", 25.5)], id="fractional fps"),
        pytest.param(
            [("tracking.fps", 25), ("window.seconds", 2.01)], id="window not whole frames"
        ),
        pytest.param([("contact.n_offsets", 0)], id="no contact offsets"),
        pytest.param(
            [("contact.min_height_m", 1.0), ("contact.max_height_m", 0.5)],
            id="contact heights reversed",
        ),
        pytest.param(
            [("contact.n_offsets", 5), ("contact.half_width_m", 0.0)],
            id="coincident contact offsets",
        ),
        pytest.param(
            [
                ("contact.n_heights", 5),
                ("contact.min_height_m", 1.0),
                ("contact.max_height_m", 1.0),
            ],
            id="coincident contact heights",
        ),
        pytest.param([("scoring.sighted_threshold", 1.5)], id="sighted threshold above 1"),
        pytest.param(
            [("scoring.bands.0.upper_m", 15.0), ("scoring.bands.1.upper_m", 11.0)],
            id="band edges not increasing",
        ),
        pytest.param([("scoring.bands.0.upper_m", None)], id="open band before the last"),
        pytest.param([("scoring.bands.-1.upper_m", 30.0)], id="last band closed"),
        pytest.param([("scoring.bands.0.weight", 0.0)], id="zero band weight"),
        pytest.param([("scoring.bands.0.weight", 1.2)], id="band weight above 1"),
        pytest.param(
            [("scoring.bands.0.label", "near"), ("scoring.bands.1.label", "near")],
            id="duplicate band labels",
        ),
        pytest.param([("scoring.bands", [])], id="no bands"),
        pytest.param([("uncertainty.n_draws", 0)], id="no jitter draws"),
        pytest.param([("uncertainty.seed", -1)], id="negative seed"),
        pytest.param(
            [("uncertainty.low_percentile", 90), ("uncertainty.high_percentile", 10)],
            id="percentiles reversed",
        ),
        pytest.param([("low_confidence.max_jitter_range", 1.5)], id="share above 1"),
        pytest.param([("candidates.tackle_search_before_s", -1.0)], id="negative search window"),
        pytest.param([("candidates.dedup_s", float("nan"))], id="nan dedup window"),
        pytest.param([("candidates.proximity.radius_m", 0.0)], id="zero proximity radius"),
        pytest.param(
            [("candidates.proximity.closing_speed_mps", -2.0)], id="negative closing speed"
        ),
        pytest.param([("candidates.handball.search_after_s", -1.0)], id="negative handball window"),
        pytest.param([("candidates.handball.min_ball_height_m", -0.1)], id="ball below the ground"),
        pytest.param([("candidates.ranking.zones_along_length", 0)], id="no pitch zones"),
        pytest.param([("candidates.ranking.seed", -1)], id="negative ranking seed"),
        pytest.param([("candidates.matches", ["DFL-MAT-J03WMX"])], id="unknown candidates key"),
        pytest.param([("tagger.before_s", -1.0)], id="negative replay window"),
        pytest.param([("body.radius_cm", 30)], id="unknown key"),
        pytest.param([("ghost", {})], id="unknown section"),
    ],
)
def test_rejects_invalid_config(raw: dict[str, Any], changes: list[tuple[str, Any]]) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(_apply(raw, changes))


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            [("scoring.bands", [{"label": "any", "upper_m": None, "weight": 1.0}])],
            id="one open band",
        ),
        pytest.param(
            [("contact.n_offsets", 1), ("contact.half_width_m", 0.0)],
            id="single centred offset",
        ),
        pytest.param(
            [
                ("contact.n_heights", 1),
                ("contact.min_height_m", 1.0),
                ("contact.max_height_m", 1.0),
            ],
            id="single height",
        ),
        pytest.param(
            [("tracking.fps", 25), ("window.seconds", 1.2)],
            id="float window that is whole frames",
        ),
    ],
)
def test_accepts_edge_cases(raw: dict[str, Any], changes: list[tuple[str, Any]]) -> None:
    Config.model_validate(_apply(raw, changes))


def test_spans_become_whole_frames(raw: dict[str, Any]) -> None:
    cfg = Config.model_validate(raw)
    assert cfg.frames(cfg.candidates.tackle_search_before_s) == 150
    assert cfg.frames(0.0) == 0
    assert cfg.frames(0.05) == 1  # to the nearest frame at 25 fps


def test_config_hash_tracks_every_value(raw: dict[str, Any]) -> None:
    base = config_hash(Config.model_validate(raw))
    assert base == config_hash(load_config())
    assert len(base) == 64
    changed = Config.model_validate(_apply(raw, [("candidates.dedup_s", 2.0)]))
    assert config_hash(changed) != base


def test_rejects_missing_section(raw: dict[str, Any]) -> None:
    del raw["body"]
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_config_is_read_only() -> None:
    cfg = load_config()
    with pytest.raises(ValidationError):
        cfg.body.radius_m = 1.0


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize("text", ["", "- 1\n- 2\n"], ids=["empty", "list"])
def test_non_mapping_yaml_raises(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(path)
