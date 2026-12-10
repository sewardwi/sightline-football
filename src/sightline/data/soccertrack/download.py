"""Download SoccerTrack v2 from Hugging Face.

This fetches the same folders as upstream's `scripts/download.sh` (which wraps
`hf download`), through the same Hugging Face API, pinned to the config's revision.
The dataset is gated: run `uv run hf auth login` once with an account that has accepted
its terms at https://huggingface.co/datasets/atomscott/soccertrack-v2.
"""

from collections.abc import Sequence
from pathlib import Path

from sightline.config import SoccerTrackConfig

# Per match: game state, events, ball track, and the provider's period metadata.
_MATCH_PATTERNS = (
    "gsr/{m}/*",
    "bas/{m}/*",
    "ball/{m}_*",
    "raw/{m}/*_tracker_box_metadata.xml",
)
_DOC_PATTERNS = ("README.md", "CHANGES_*.md")


def allow_patterns(matches: Sequence[str], videos: Sequence[str]) -> list[str]:
    """Hugging Face include patterns: every match unless `matches` names some."""
    patterns = list(_DOC_PATTERNS)
    for match in matches or ["*"]:
        patterns += [p.format(m=match) for p in _MATCH_PATTERNS]
    patterns += [f"videos/{match}/*" for match in videos]
    return patterns


def download(
    cfg: SoccerTrackConfig, dest: Path, matches: Sequence[str] = (), videos: Sequence[str] = ()
) -> Path:
    """Fetch the dataset into `dest` (data/raw/soccertrack/), skipping files already there."""
    from huggingface_hub import snapshot_download  # imported here: slow, and only needed here

    dest.mkdir(parents=True, exist_ok=True)
    return Path(
        snapshot_download(
            repo_id=cfg.repo_id,
            repo_type="dataset",
            revision=cfg.revision,
            local_dir=dest,
            allow_patterns=allow_patterns(matches, videos),
        )
    )
