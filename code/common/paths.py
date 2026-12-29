"""Repository-relative path definitions for the standalone reproducibility package.

Every script imports paths exclusively from this module; zero absolute paths are used.
"""
from __future__ import annotations

from pathlib import Path

CODE_DIR: Path = Path(__file__).resolve().parents[1]
REPRO_ROOT: Path = CODE_DIR.parent
DATA_DIR: Path = REPRO_ROOT / "data"
RESULTS_DIR: Path = REPRO_ROOT / "results"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"


def ensure_dirs() -> None:
    """Create output directories (`data/`, `results/tables/`, `results/figures/`) if absent."""
    for directory in (DATA_DIR, TABLES_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
