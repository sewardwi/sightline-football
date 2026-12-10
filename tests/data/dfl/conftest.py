"""Fixtures for the DFL tests; the file writers are in tests/support/dfl_files.py."""

from pathlib import Path

import pytest

from support.dfl_files import write_match


@pytest.fixture
def match_dir(tmp_path: Path) -> Path:
    """A whole tiny DFL match, named like the figshare files, in data/raw/dfl/."""
    return write_match(tmp_path / "raw" / "dfl")
