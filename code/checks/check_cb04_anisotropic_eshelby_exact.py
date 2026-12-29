"""Verification check `CB-04` (Section 4.1, Theorem 4.1):
  1. Exact matrix-square-root-free exterior Eshelby DtN identity `D_ext(A_out, r, phi) = sqrt(det A_out) S^2`
     verified directly against 2D body-fitted P1 FEM on `R^2` (`quasilinear_exterior=False`) for misaligned
     anisotropic ellipses (`phi` not aligned with eigenvectors of `A_out`, extending Sokolowski & Zochowski 1999).
  2. Gauge invariance `E(r, phi) == E(1/r, phi + pi/2)` and continuous limit `r -> infinity` to exact 1D
     rank-1 Rayleigh-step lamination.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA_DIR, ensure_dirs
from eshelby.anisotropic_eshelby import (
    exterior_reaction_tensor_Dext,
    solve_eshelby_interior_gradient,
    solve_exterior_transmission_fem_2d,
)
from rheology.carreau_yasuda import CarreauYasudaParams


def run_check() -> dict:
    ensure_dirs()
    p = CarreauYasudaParams(eta0=15.0, eta_inf=1.0e-3, lambda_c=0.08, n=0.35)
    h_out, h_in = 1.2e-6, 2.5e-6
    G_out = np.array([1.8e7, -0.9e7])
    Vs = np.array([0.08, 0.02])
    phi = 0.68  # Misaligned relative to both V_s and G_out
    r = 3.4

    # 1. Gauge invariance D_ext(A_out, r, phi) == D_ext(A_out, 1/r, phi + pi/2)
    A_test = np.array([[4.2, -1.1], [-1.1, 1.5]])
    D1 = exterior_reaction_tensor_Dext(A_test, r, phi)
    D2 = exterior_reaction_tensor_Dext(A_test, 1.0 / r, phi + 0.5 * np.pi)
    gauge_err = float(np.linalg.norm(D1 - D2) / np.linalg.norm(D1))

    # 2. Direct verification of Theorem 4.1 against 2D body-fitted P1 FEM with tangent exterior A_out
    esh = solve_eshelby_interior_gradient(h_out, h_in, G_out, Vs, r, phi, p)
    fem_tan = solve_exterior_transmission_fem_2d(
        h_out, h_in, G_out, Vs, r, phi, p, quasilinear_exterior=False, n_theta=80
    )
    g_esh = esh["g_in"]
    g_fem = np.asarray(fem_tan["g_in_mean"])
    rel_err_fem_vs_thm41 = float(np.linalg.norm(g_fem - g_esh) / np.linalg.norm(g_esh))
    rel_std_interior = float(fem_tan["g_in_std"]) / float(np.linalg.norm(g_esh))

    # 3. Rank-1 Rayleigh-step lamination limit r -> infinity
    r_large = 1.0e8
    sol_inf = solve_eshelby_interior_gradient(h_out, h_in, G_out, Vs, r_large, phi, p)
    e_par = np.array([np.cos(phi), np.sin(phi)])
    e_perp = np.array([-np.sin(phi), np.cos(phi)])
    tangential_jump = float(abs(np.dot(sol_inf["g_in"], e_par)) / np.linalg.norm(sol_inf["g_in"]))
    flux_in_n = float(np.dot(sol_inf["in_state"]["Q_tilde"] - 0.5 * h_in * Vs, e_perp))
    flux_out_n = float(np.dot(sol_inf["out_state"]["Q_tilde"] - 0.5 * h_out * Vs, e_perp))
    normal_flux_err = abs(flux_in_n - flux_out_n) / max(abs(flux_out_n), 1e-30)

    assert gauge_err < 1e-14 and rel_err_fem_vs_thm41 < 1.5e-2 and rel_std_interior < 1.5e-2
    assert tangential_jump < 1e-7 and normal_flux_err < 1e-7

    payload = {
        "claim": "CB-04",
        "ellipse_gauge_symmetry_error": gauge_err,
        "fem_2d_vs_theorem41_rel_error": rel_err_fem_vs_thm41,
        "fem_2d_interior_uniformity_rel_std": rel_std_interior,
        "rank1_tangential_gradient_jump": tangential_jump,
        "rank1_rayleigh_normal_flux_rel_error": normal_flux_err,
        "status": "PASSED",
    }
    (DATA_DIR / "cb04_anisotropic_eshelby_exact.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(f"[CB-04] checks passed | 2D FEM vs Thm 4.1 err={res['fem_2d_vs_theorem41_rel_error']:.3e} | uniformity std={res['fem_2d_interior_uniformity_rel_std']:.3e}")
