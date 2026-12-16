from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "work"  # gitignored: imported Bibles and downloads (data/ holds the published dataset)
TRANSLATIONS_DIR = DATA_DIR / "translations"  # normalized local Bibles
RAW_DIR = DATA_DIR / "raw"  # downloaded source files
CACHE_DIR = DATA_DIR / "cache"  # chapters fetched from Bible APIs
RESULTS_DIR = ROOT / "runs"  # gitignored: your own run outputs
