#!/usr/bin/env python3
"""Command-line reproducibility runner for all theoretical and numerical claims (`CB-01`..`CB-08`).

Executes the eight deterministic verification and simulation suites accompanying:
    M. Jaouhari and A. Rachid, "Anisotropic Non-Newtonian Eshelby Theory and Adjoint Bi-Scale
    Co-Design of Viscoelastic Hydrogels and Laser-Textured Articular Implants on Curved Porous
    Surfaces."

Single-thread BLAS/OpenMP environment variables are pinned prior to NumPy/SciPy import to guarantee
bit-reproducible IEEE-754 floating-point reductions across platforms.

Examples
--------
List all eight claims and their target manuscript sections/outputs:
    python reproduce_all.py --list

Run a single claim verification suite (e.g., Theorem 4.1 anisotropic Eshelby identity):
    python reproduce_all.py --claim CB-04

Recompute all JSON datasets (`data/*.json`), CSV/Markdown tables (`results/tables/`), and
publication vector/raster figures (`results/figures/`):
    python reproduce_all.py
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pehl_mplconfig"))

import argparse
import importlib
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from common.paths import DATA_DIR, ensure_dirs

CLAIM_SPECS: dict[str, tuple[str, str]] = {
    "CB-01": (
        "checks.check_cb01_passivity_and_bjs",
        "Sec. 2.2, Thm. 2.1: Steric-depletion/BJS slip, Clausius-Duhem passivity & SZ collagen confinement (Table 3, Fig. 4)",
    ),
    "CB-02": (
        "checks.check_cb02_carreau_cell_monotonicity",
        "Sec. 3.1, Lem. 3.1, Prop. 3.2, Thm. 3.3: Carreau-Yasuda monotonicity, Schur BJS symmetry & 1/n anisotropy",
    ),
    "CB-03": (
        "checks.check_cb03_ptt_cardano_reduction",
        "Sec. 3.2: Cardano PTT stretch root, exact first-order Reynolds-PTT closure & first-order neutrality (Fig. 5)",
    ),
    "CB-04": (
        "checks.check_cb04_anisotropic_eshelby_exact",
        "Sec. 4.1, Thm. 4.1: Matrix-root-free exterior Eshelby DtN law D_ext = sqrt(det A_out) S^2 & Rayleigh limit",
    ),
    "CB-05": (
        "checks.check_cb05_quasilinear_exterior_fem",
        "Sec. 4.2, Prop. 4.2: 2D body-fitted quasilinear Carreau exterior FEM & O((Delta h/h_out)^2) audit (Table 4, Fig. 6)",
    ),
    "CB-06": (
        "checks.check_cb06_structure_tensor_and_ve_shift",
        "Sec. 4.3, Thm. 4.3, Cor. 4.4: Structure tensor, orthogonal equivariance & computed condyle atlas (Figs. 8, 9)",
    ),
    "CB-07": (
        "checks.check_cb07_adjoint_taylor_and_wr",
        "Sec. 5.2, Prop. 5.1: Discrete transpose Biot-Reynolds adjoint O(s^2) Taylor & 21G WR-Bagley gate (Fig. 7, Fig. SM1)",
    ),
    "CB-08": (
        "checks.check_cb08_iso14243_knee_codesign",
        "Sec. 7 & App. B, Num. Finding 7.1: constrained multi-start limit-cycle co-design, gait surrogate (Table 5, Figs. 10, 11)",
    ),
}

CLAIM_MODULES: dict[str, str] = {cid: spec[0] for cid, spec in CLAIM_SPECS.items()}


def main() -> int:
    """Parse CLI flags, execute selected verification suites, and write `data/reproducibility_summary.json`."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--fast", action="store_true", help="Run verification suites with standard assertion gates")
    parser.add_argument("--claim", choices=sorted(CLAIM_MODULES), help="Execute a single claim verification suite")
    parser.add_argument("--list", action="store_true", help="Display all claim IDs, modules, and manuscript mappings")
    args = parser.parse_args()

    if args.list:
        for cid, (mod_name, desc) in sorted(CLAIM_SPECS.items()):
            print(f"  {cid}  [{mod_name}]\n         {desc}")
        return 0

    ensure_dirs()
    selected = [args.claim] if args.claim else sorted(CLAIM_MODULES)
    summary: dict[str, dict] = {}
    t_total = time.perf_counter()
    for cid in selected:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(CLAIM_MODULES[cid])
            res = mod.run_check()
        except Exception as exc:
            if os.environ.get("GITHUB_ACTIONS") == "true":
                msg = str(exc).replace("\r", " ").replace("\n", " ")
                print(f"::error title={cid} failed::{type(exc).__name__}: {msg}", flush=True)
            raise
        elapsed = time.perf_counter() - t0
        summary[cid] = res
        print(f"  [PASS] {cid}: {CLAIM_MODULES[cid]} ({elapsed:.2f} s)", flush=True)

    (DATA_DIR / "reproducibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"All {len(selected)} claim verification suites passed in {time.perf_counter() - t_total:.2f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
