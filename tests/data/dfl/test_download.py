"""DFL download from figshare: the pinned version, MD5 checks, and no repeat downloads."""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from sightline.config import DflConfig
from sightline.data.dfl import download as dfl_download
from support.dfl_files import file_name

CFG = DflConfig(figshare_article_id=123, figshare_version=4)
CONTENT = {
    file_name(kind, match): f"<{kind} {match}/>".encode()
    for kind in ("matchinformation", "events_raw", "positions_raw_observed")
    for match in ("DFL-MAT-AAA111", "DFL-MAT-BBB222")
}


class FakeFigshare:
    """Answers the article request and file downloads; records every URL asked for."""

    def __init__(self, content: dict[str, bytes], corrupt: str | None = None) -> None:
        self.content = content
        self.corrupt = corrupt
        self.urls: list[str] = []

    def __call__(self, request: Any, timeout: float) -> io.BytesIO:
        url = request.full_url
        self.urls.append(url)
        assert request.get_header("User-agent") == "sightline"
        if "/articles/" in url:
            files = [
                {
                    "name": name,
                    "size": len(data),
                    "computed_md5": hashlib.md5(data).hexdigest(),
                    "download_url": f"https://files.example/{name}",
                }
                for name, data in self.content.items()
            ]
            return io.BytesIO(json.dumps({"files": files}).encode())
        name = url.rsplit("/", 1)[1]
        data = self.content[name]
        return io.BytesIO(b"tampered" + data if name == self.corrupt else data)


@pytest.fixture
def figshare(monkeypatch: pytest.MonkeyPatch) -> FakeFigshare:
    fake = FakeFigshare(CONTENT)
    monkeypatch.setattr(dfl_download, "_urlopen", fake)
    return fake


def test_lists_the_pinned_version(figshare: FakeFigshare) -> None:
    files = dfl_download.list_files(CFG)
    assert figshare.urls == ["https://api.figshare.com/v2/articles/123/versions/4"]
    assert {f.match_id for f in files} == {"DFL-MAT-AAA111", "DFL-MAT-BBB222"}


def test_downloads_only_the_chosen_match(figshare: FakeFigshare, tmp_path: Path) -> None:
    paths = dfl_download.download(CFG, tmp_path, ["AAA111"])
    assert sorted(p.name for p in paths) == sorted(n for n in CONTENT if "AAA111" in n)
    assert all(p.read_bytes() == CONTENT[p.name] for p in paths)


def test_skips_files_already_there_and_refetches_damaged_ones(
    figshare: FakeFigshare, tmp_path: Path
) -> None:
    dfl_download.download(CFG, tmp_path, ["DFL-MAT-AAA111"])
    damaged = tmp_path / file_name("events_raw", "DFL-MAT-AAA111")
    damaged.write_bytes(b"x" * len(CONTENT[damaged.name]))
    figshare.urls.clear()
    fetched = []
    dfl_download.download(CFG, tmp_path, ["DFL-MAT-AAA111"], lambda f, got: fetched.append(got))
    assert sorted(fetched) == [False, False, True]
    assert figshare.urls[1:] == [f"https://files.example/{damaged.name}"]
    assert damaged.read_bytes() == CONTENT[damaged.name]


def test_a_bad_download_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bad = file_name("positions_raw_observed", "DFL-MAT-AAA111")
    monkeypatch.setattr(dfl_download, "_urlopen", FakeFigshare(CONTENT, corrupt=bad))
    with pytest.raises(ValueError, match="MD5"):
        dfl_download.download(CFG, tmp_path, ["DFL-MAT-AAA111"])
    assert not (tmp_path / bad).exists()
    assert not list(tmp_path.glob("*.part"))


def test_rejects_unknown_matches_and_files(
    figshare: FakeFigshare, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="no such DFL matches"):
        dfl_download.download(CFG, tmp_path, ["ZZZ999"])
    monkeypatch.setattr(dfl_download, "_urlopen", FakeFigshare({"../../evil.xml": b"x"}))
    with pytest.raises(ValueError, match="unexpected file"):
        dfl_download.list_files(CFG)


def test_match_ids_accept_the_short_form() -> None:
    assert dfl_download.match_id("J03WMX") == "DFL-MAT-J03WMX"
    assert dfl_download.match_id("DFL-MAT-J03WMX") == "DFL-MAT-J03WMX"
