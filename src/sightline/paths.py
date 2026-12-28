"""Default locations, relative to the repository root (an editable install)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARQUET_DIR = DATA_DIR / "parquet"
DB_PATH = DATA_DIR / "sightline.db"  # SQLite: candidate incidents (M3), labels (M4), results (M5)
LABELS_CSV = DATA_DIR / "labels.csv"  # `sightline labels export`
REPORTS_DIR = REPO_ROOT / "reports"
WEB_DIST = REPO_ROOT / "web" / "dist"  # the built tagger, served by `sightline serve`
