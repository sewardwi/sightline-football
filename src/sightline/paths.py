"""Default locations, relative to the repository root (an editable install)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARQUET_DIR = DATA_DIR / "parquet"
DB_PATH = DATA_DIR / "sightline.db"  # SQLite: candidate incidents (M3), labels (M4), results (M5)
REPORTS_DIR = REPO_ROOT / "reports"
