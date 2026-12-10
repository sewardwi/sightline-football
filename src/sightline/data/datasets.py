"""The source datasets, and where each one's files live.

Every dataset keeps its own folders, named by its `Dataset` value: raw files under
`data/raw/<dataset>/`, Parquet under `data/parquet/<dataset>/`, and its ingest report at
`reports/ingest_report_<dataset>.md`. Code for one dataset lives in the subpackage of
`sightline.data` with the same name.
"""

from enum import StrEnum
from pathlib import Path


class Dataset(StrEnum):
    SOCCERTRACK = "soccertrack"
    DFL = "dfl"

    @property
    def display_name(self) -> str:
        """How docs and reports name the dataset."""
        return _DISPLAY_NAMES[self]


_DISPLAY_NAMES = {
    Dataset.SOCCERTRACK: "SoccerTrack v2",
    Dataset.DFL: "DFL open data (Bassek et al. 2025)",
}


def report_name(dataset: Dataset) -> str:
    """File name of a dataset's ingest report."""
    return f"ingest_report_{dataset}.md"


def dataset_dir(root: Path, dataset: Dataset) -> Path:
    """A dataset's folder under `root` (data/raw/ or data/parquet/)."""
    return root / dataset.value
