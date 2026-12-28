"""`sightline --help` lists every command, and each stub fails loudly until its milestone."""

import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from typer.core import TyperGroup
from typer.main import get_command
from typer.testing import CliRunner

from sightline import __version__, paths
from sightline.cli import app
from sightline.data.dfl import download as dfl_download
from sightline.data.soccertrack import download as soccertrack_download
from sightline.incidents.labels import Label, save_label
from sightline.incidents.store import read_candidates
from support.dfl_clip import write_clip

runner = CliRunner()

COMMANDS = {"download", "ingest", "candidates", "labels", "serve", "score", "figures", "demo"}

# Typer forces coloured output when GITHUB_ACTIONS is set, so CI help text has ANSI codes.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _listed(help_text: str, name: str) -> bool:
    """True if `name` starts a row of a --help command listing."""
    plain = ANSI_ESCAPE.sub("", help_text)
    return re.search(rf"^\W*{re.escape(name)}\s", plain, flags=re.MULTILINE) is not None


def test_help_lists_every_subcommand() -> None:
    group = get_command(app)
    assert isinstance(group, TyperGroup)
    assert set(group.commands) == COMMANDS

    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert [name for name in sorted(COMMANDS) if not _listed(result.output, name)] == []


def test_labels_help_lists_export() -> None:
    result = runner.invoke(app, ["labels", "--help"])
    assert result.exit_code == 0
    assert _listed(result.output, "export")


@pytest.mark.parametrize(
    ("args", "milestone"),
    [
        (["score"], "M5"),
        (["figures"], "M5"),
        (["demo"], "M6"),
    ],
)
def test_stub_names_its_milestone_and_fails(args: list[str], milestone: str) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert f"milestone {milestone}" in result.output


def test_download_soccertrack_passes_matches_and_videos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []
    monkeypatch.setattr(paths, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        soccertrack_download,
        "download",
        lambda cfg, dest, matches, videos: calls.append((dest, matches, videos)),
    )
    args = ["download", "soccertrack", "--match", "117093", "--video", "117093"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert calls == [(tmp_path / "soccertrack", ["117093"], ["117093"])]


def test_download_dfl_goes_to_its_own_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []
    monkeypatch.setattr(paths, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        dfl_download,
        "download",
        lambda cfg, dest, matches, on_file: calls.append((cfg.figshare_version, dest, matches)),
    )
    result = runner.invoke(app, ["download", "dfl", "--match", "J03WMX"])
    assert result.exit_code == 0, result.output
    assert calls == [(1, tmp_path / "dfl", ["J03WMX"])]


def test_download_dfl_has_no_video(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(paths, "RAW_DIR", tmp_path)
    result = runner.invoke(app, ["download", "dfl", "--video", "J03WMX"])
    assert result.exit_code == 2
    assert "SoccerTrack v2 only" in result.output


def test_download_needs_a_known_dataset() -> None:
    assert runner.invoke(app, ["download"]).exit_code == 2
    assert runner.invoke(app, ["download", "statsbomb"]).exit_code == 2


@pytest.mark.parametrize("dataset", ["soccertrack", "dfl"])
def test_ingest_without_data_says_to_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dataset: str
) -> None:
    for name in ("RAW_DIR", "PARQUET_DIR", "REPORTS_DIR"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower())
    result = runner.invoke(app, ["ingest", dataset])
    assert result.exit_code == 1
    assert f"sightline download {dataset}" in result.output


def test_config_option_rejects_a_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["--config", str(tmp_path / "nope.yaml"), "ingest", "dfl"])
    assert result.exit_code == 2


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_installed_script_lists_every_subcommand() -> None:
    script = shutil.which("sightline", path=str(Path(sys.executable).parent))
    assert script is not None, "the sightline script is missing: run `make setup`"
    result = subprocess.run([script, "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert [name for name in sorted(COMMANDS) if not _listed(result.stdout, name)] == []


def _candidate_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the CLI's data, store and reports at tmp_path; returns the DFL Parquet folder."""
    monkeypatch.setattr(paths, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(paths, "DB_PATH", tmp_path / "sightline.db")
    monkeypatch.setattr(paths, "REPORTS_DIR", tmp_path / "reports")
    return tmp_path / "parquet" / "dfl"


def test_candidates_without_data_says_to_ingest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _candidate_paths(monkeypatch, tmp_path)
    result = runner.invoke(app, ["candidates"])
    assert result.exit_code == 1
    assert "sightline ingest dfl" in result.output


def test_candidates_stores_the_clips_candidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_clip(_candidate_paths(monkeypatch, tmp_path))
    result = runner.invoke(app, ["candidates"])
    assert result.exit_code == 0, result.output
    assert "Stored 8 candidates (1 dfl_foul, 4 dfl_tackle, 3 proximity)" in result.output
    assert len(read_candidates(tmp_path / "sightline.db")) == 8
    assert (tmp_path / "reports" / "candidates_report.md").exists()


def test_serve_runs_the_tagger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    write_clip(_candidate_paths(monkeypatch, tmp_path))
    assert runner.invoke(app, ["candidates"]).exit_code == 0
    monkeypatch.setattr(paths, "WEB_DIST", tmp_path / "no-web")
    served: dict[str, object] = {}

    def run(api: FastAPI, host: str, port: int, log_level: str) -> None:
        served.update(api=api, host=host, port=port)

    monkeypatch.setattr(uvicorn, "run", run)
    result = runner.invoke(app, ["serve", "--port", "8765"])
    assert result.exit_code == 0, result.output
    assert isinstance(served["api"], FastAPI)
    assert (served["host"], served["port"]) == ("127.0.0.1", 8765)
    assert "make web" in result.output  # nothing built: the API only
    assert "http://127.0.0.1:8765/" in result.output


def test_serve_without_a_store_says_how_to_make_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _candidate_paths(monkeypatch, tmp_path)
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 1
    assert "sightline candidates" in result.output


def test_labels_export_writes_a_csv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    write_clip(_candidate_paths(monkeypatch, tmp_path))
    assert runner.invoke(app, ["candidates"]).exit_code == 0
    save_label(tmp_path / "sightline.db", Label(1, is_duel=False, confidence=2, tagged_at="t"))
    out = tmp_path / "out" / "labels.csv"
    result = runner.invoke(app, ["labels", "export", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "Exported 1 labels" in result.output
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_labels_export_defaults_to_the_data_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_clip(_candidate_paths(monkeypatch, tmp_path))
    assert runner.invoke(app, ["candidates"]).exit_code == 0
    monkeypatch.setattr(paths, "LABELS_CSV", tmp_path / "labels.csv")
    result = runner.invoke(app, ["labels", "export"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "labels.csv").exists()


def test_candidates_wont_replace_tagged_candidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_clip(_candidate_paths(monkeypatch, tmp_path))
    assert runner.invoke(app, ["candidates"]).exit_code == 0
    with sqlite3.connect(tmp_path / "sightline.db") as db:
        db.execute("CREATE TABLE labels (incident_id INTEGER)")
        db.execute("INSERT INTO labels VALUES (1)")
    result = runner.invoke(app, ["candidates"])
    assert result.exit_code == 1
    assert "labels" in result.output
