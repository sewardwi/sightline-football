"""Download the DFL open data (Bassek et al. 2025) from figshare.

The article version is pinned in the config, and figshare never changes a published
version. Each file is checked against figshare's MD5 before it is kept, and a file
already on disk with the right MD5 is not fetched again. Nothing needs a login.
"""

import hashlib
import json
import re
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sightline.config import DflConfig

FIGSHARE_API = "https://api.figshare.com/v2"
MATCH_PREFIX = "DFL-MAT-"
_USER_AGENT = "sightline"  # generic: identifies the tool, not the person running it
_CHUNK_BYTES = 1 << 20
_TIMEOUT_S = 60

# Match information, raw events and raw observed positions, one of each per match.
FILE_NAME = re.compile(
    r"^DFL_0[234]_0[123]_(matchinformation|events_raw|positions_raw_observed)"
    r"_DFL-COM-\d{6}_(?P<match_id>DFL-MAT-[A-Z0-9]+)\.xml$"
)

_urlopen: Callable[..., Any] = urllib.request.urlopen  # replaced in tests


@dataclass(frozen=True)
class RemoteFile:
    name: str
    match_id: str
    size: int
    md5: str
    url: str


def match_id(name: str) -> str:
    """A full DFL match id: "J03WMX" and "DFL-MAT-J03WMX" both give "DFL-MAT-J03WMX"."""
    return name if name.startswith(MATCH_PREFIX) else MATCH_PREFIX + name


def list_files(cfg: DflConfig) -> list[RemoteFile]:
    """The files in the pinned figshare article version."""
    url = f"{FIGSHARE_API}/articles/{cfg.figshare_article_id}/versions/{cfg.figshare_version}"
    with _urlopen(_request(url), timeout=_TIMEOUT_S) as response:
        article = json.load(response)
    files = []
    for f in article["files"]:
        found = FILE_NAME.match(f["name"])
        if found is None:
            raise ValueError(f"unexpected file in figshare article: {f['name']!r}")
        if not f["download_url"].startswith("https://"):
            raise ValueError(f"{f['name']}: not an https download URL: {f['download_url']!r}")
        files.append(
            RemoteFile(
                name=f["name"],
                match_id=found["match_id"],
                size=int(f["size"]),
                md5=f["computed_md5"],
                url=f["download_url"],
            )
        )
    return files


def download(
    cfg: DflConfig,
    dest: Path,
    matches: Sequence[str] = (),
    on_file: Callable[[RemoteFile, bool], None] | None = None,
) -> list[Path]:
    """Fetch every match (or only `matches`) into `dest` (data/raw/dfl/).

    `on_file(file, fetched)` is called after each file, with `fetched` False if the file
    was already there.
    """
    wanted = {match_id(m) for m in matches}
    files = [f for f in list_files(cfg) if not wanted or f.match_id in wanted]
    missing = wanted - {f.match_id for f in files}
    if missing:
        raise ValueError(f"no such DFL matches in the figshare article: {sorted(missing)}")

    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files:
        path = dest / f.name
        fetched = not (path.exists() and path.stat().st_size == f.size and md5_of(path) == f.md5)
        if fetched:
            _fetch(f, path)
        paths.append(path)
        if on_file is not None:
            on_file(f, fetched)
    return paths


def md5_of(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(f: RemoteFile, path: Path) -> None:
    """Download to a .part file, check size and MD5, then move it into place."""
    part = path.with_name(path.name + ".part")
    digest = hashlib.md5(usedforsecurity=False)
    size = 0
    try:
        with _urlopen(_request(f.url), timeout=_TIMEOUT_S) as response, part.open("wb") as out:
            while chunk := response.read(_CHUNK_BYTES):
                digest.update(chunk)
                size += len(chunk)
                out.write(chunk)
        if size != f.size or digest.hexdigest() != f.md5:
            raise ValueError(
                f"{f.name}: got {size} bytes with MD5 {digest.hexdigest()}, "
                f"figshare says {f.size} bytes with MD5 {f.md5}"
            )
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
