"""`sightline --help` lists every command, and each stub fails loudly until its milestone."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.core import TyperGroup
from typer.main import get_command
from typer.testing import CliRunner

from sightline import __version__
from sightline.cli import app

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
        (["download"], "M1"),
        (["ingest"], "M1"),
        (["candidates"], "M3"),
        (["labels", "export"], "M4"),
        (["serve"], "M4"),
        (["score"], "M5"),
        (["figures"], "M5"),
        (["demo"], "M6"),
    ],
)
def test_stub_names_its_milestone_and_fails(args: list[str], milestone: str) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert f"milestone {milestone}" in result.output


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
