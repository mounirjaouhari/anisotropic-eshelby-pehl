"""Shared repository-relative filesystem paths and publication Matplotlib styling (`pubstyle`)."""
from __future__ import annotations

from .paths import CODE_DIR, DATA_DIR, FIGURES_DIR, REPRO_ROOT, RESULTS_DIR, TABLES_DIR, ensure_dirs
from . import pubstyle

__all__ = [
    "CODE_DIR",
    "DATA_DIR",
    "FIGURES_DIR",
    "REPRO_ROOT",
    "RESULTS_DIR",
    "TABLES_DIR",
    "ensure_dirs",
    "pubstyle",
]
