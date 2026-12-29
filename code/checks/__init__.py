"""Automated verification and figure/table generation suites for claims `CB-01` through `CB-08`.

Each module `check_cb0X_*.py` exposes a deterministic `run_check() -> dict` entry point that asserts
analytical/numerical tolerances, writes JSON metrics to `data/`, and renders tables/figures to `results/`.
"""
from __future__ import annotations
