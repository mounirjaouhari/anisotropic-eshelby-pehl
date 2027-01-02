"""Verification check `CB-03` (Section 3.2, Formal Results 3.4--3.5 & Supplement Sections SM1, SM3; Figure 5):
  1. Closed-form Cardano stretch root `f_0^3 - f_0^2 = 2 * kappa_ptt * Wi^2` for affine upper-convected
     Phan-Thien-Tanner viscoelasticity (`xi = 0`), non-affine strand-slip ratio `N_2 / N_1 = -xi / 2`
     (Phan-Thien & Tanner 1977, Eq. 22), and sub-quadratic normal-stress scaling `N_1 ~ gdot^(2/3)`.
  2. Exact first-order memory stress `a^(1,mem)`: second-order convergence against the full three-dimensional
     PTT equations in homogeneous flows (strong shear plus weak in-plane velocity gradients).
  3. Exact first-order film flux: ratio 1 against the closed-form pressure-gradient shift of a slowly varying
     channel (pressure-driven limit of Boyko & Stone 2022, Eq. 3.15, and sliding-driven flows), and error of
     the depth-averaged normal-stress-divergence closure used previously.
  4. First-order viscoelastic neutrality: the homogenized first-order flux vanishes for centrally symmetric
     cells and for unidirectional grooves of arbitrary profile, and not for a cell without central symmetry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import pubstyle as ps
from common.paths import DATA_DIR, FIGURES_DIR, ensure_dirs
from cell.first_order_viscoelastic_cell import (
    channel_first_order_pressure_gradient,
    homogenized_first_order_flux,
    periodic_elliptical_gap,
)
from rheology.ptt_viscoelastic import (
    PTTParams,
    cardano_stretch_factor,
    ptt_first_order_memory_stress,
    ptt_shear_and_normal_stress,
)


def _full_ptt_residual(tvec: np.ndarray, L_full: np.ndarray, eta_p: float, lam: float, kap: float) -> np.ndarray:
    """Steady homogeneous affine PTT equations `f tau - lam (L tau + tau L^T) = 2 eta_p D` (six components)."""
    tau = np.array([[tvec[0], tvec[1], tvec[2]], [tvec[1], tvec[3], tvec[4]], [tvec[2], tvec[4], tvec[5]]])
    f = 1.0 + (kap * lam / eta_p) * np.trace(tau)
    R = f * tau - lam * (L_full @ tau + tau @ L_full.T) - eta_p * (L_full + L_full.T)
    return np.array([R[0, 0], R[0, 1], R[0, 2], R[1, 1], R[1, 2], R[2, 2]])


def _memory_stress_convergence(eta_p: float, lam: float, kap: float) -> tuple[float, float]:
    """Return `(min, max)` over Wi of the observed convergence order of `|a - a0 - a1| / |a0|` as the in-plane
    velocity gradient `eps / lam` tends to zero (expected order: 2)."""
    rng = np.random.default_rng(20261230)
    orders = []
    for wi in (0.3, 3.0, 30.0, 300.0):
        gamma = (wi / lam) * np.array([np.cos(0.7), np.sin(0.7)])
        L_dir = rng.normal(size=(2, 2))
        f0 = float(cardano_stretch_factor(np.linalg.norm(gamma), PTTParams(eta0=eta_p, eta_inf=0.0, lambda_ve=lam, kappa_ptt=kap)))
        a0 = (eta_p / f0) * gamma
        T0 = (2.0 * lam * eta_p / f0 ** 2) * np.outer(gamma, gamma)
        errs, eps_list = [], (4.0e-2, 2.0e-2, 1.0e-2, 5.0e-3)
        for eps in eps_list:
            L_tau = (eps / lam) * L_dir
            L_full = np.zeros((3, 3))
            L_full[:2, :2] = L_tau
            L_full[:2, 2] = gamma
            L_full[2, 2] = -np.trace(L_tau)
            x0 = np.array([T0[0, 0], T0[0, 1], a0[0], T0[1, 1], a0[1], 0.0])
            sol = fsolve(_full_ptt_residual, x0, args=(L_full, eta_p, lam, kap), xtol=1.0e-13)
            assert np.linalg.norm(_full_ptt_residual(sol, L_full, eta_p, lam, kap)) < 1.0e-9 * np.linalg.norm(x0)
            a1 = ptt_first_order_memory_stress(gamma, np.zeros(2), L_tau, eta_p, lam, kap)
            errs.append(np.linalg.norm(np.array([sol[2], sol[4]]) - a0 - a1) / np.linalg.norm(a0))
        orders.append(float(np.polyfit(np.log(eps_list), np.log(errs), 1)[0]))
    return min(orders), max(orders)


def run_check() -> dict:
    ensure_dirs()
    p_uc = PTTParams(eta0=18.0, eta_inf=1.0e-3, lambda_ve=0.02, kappa_ptt=0.05, xi_slip=0.0)
    p_gs = PTTParams(eta0=18.0, eta_inf=1.0e-3, lambda_ve=0.02, kappa_ptt=0.05, xi_slip=0.2)
    gdots = np.logspace(-1, 5, 160)
    f0 = cardano_stretch_factor(gdots, p_uc)
    c = 2.0 * p_uc.kappa_ptt * ((p_uc.lambda_ve * gdots) ** 2)
    max_cubic_res = float(np.max(np.abs((f0 ** 3 - f0 ** 2 - c) / (1.0 + c))))

    gv = np.stack([gdots, np.zeros_like(gdots)], axis=1)
    tau_tot, n1_mat, _, lam_eff = ptt_shear_and_normal_stress(gv, p_uc)
    _, n1_gs, n2_gs, _ = ptt_shear_and_normal_stress(gv, p_gs)
    n1_vals = n1_mat[:, 0, 0]
    n2_ratio_err = float(np.max(np.abs(n2_gs / n1_gs[:, 0, 0] + 0.5 * p_gs.xi_slip)))

    # High-Wi asymptotic exponent of N1(gdot) ~ gdot^(2/3) vs Oldroyd-B 2 * eta_p * lambda_ve * gdot^2
    slope_hi = float(np.log(n1_vals[-1] / n1_vals[-15]) / np.log(gdots[-1] / gdots[-15]))
    assert max_cubic_res < 1e-14 and n2_ratio_err < 1e-14 and abs(slope_hi - (2.0 / 3.0)) < 0.02

    # 2. Exact first-order memory stress against the full 3-D PTT equations (homogeneous flows)
    order_min, order_max = _memory_stress_convergence(eta_p=2.0, lam=0.02, kap=0.05)
    assert abs(order_min - 2.0) < 0.05 and abs(order_max - 2.0) < 0.05, (order_min, order_max)

    # 3. Exact first-order film flux against closed forms on a slowly varying channel (Oldroyd-B limit)
    ratio_exact, ratio_legacy = [], []
    for U_w, q_w, h_w, dh_w in [(0.0, 1.0, 1.0, -0.3), (0.0, 0.7, 1.7, 0.2), (1.0, 0.35, 1.0, 0.25),
                                (1.0, 0.2, 0.8, -0.4), (-2.0, 0.3, 1.3, 0.15), (1.0, 0.5, 2.0, 0.3)]:
        ch = channel_first_order_pressure_gradient(h_w, dh_w, U_w, q_w, eta0=1.0, eta_p=0.4, lambda_ve=0.01)
        ratio_exact.append(ch["formula"] / ch["closed_form"])
        ratio_legacy.append(ch["depth_averaged_divergence"] / ch["closed_form"])
    boyko_stone_ratio = float(ratio_exact[0])
    max_ratio_err = float(np.max(np.abs(np.asarray(ratio_exact) - 1.0)))
    legacy_pressure_driven_ratio = float(ratio_legacy[0])
    legacy_sliding_ratio_min = float(np.min(ratio_legacy[2:]))
    legacy_sliding_ratio_max = float(np.max(ratio_legacy[2:]))
    assert max_ratio_err < 1.0e-8, f"First-order flux projection failed: {ratio_exact}"

    # 4. First-order viscoelastic neutrality of centrally symmetric cells and of unidirectional grooves
    n_cell = 48
    sym_vals, asym_vals = [], []
    for phi_deg, U_c, G_c, kap_c, lam_c in [(0.0, (1.0, 0.0), (0.0, 0.0), 0.0, 0.01),
                                            (35.0, (1.0, 0.4), (-3.0, 2.0), 0.0, 0.01),
                                            (70.0, (1.0, 0.4), (-3.0, 2.0), 0.05, 3.0)]:
        h_c = periodic_elliptical_gap(n_cell, 0.30, 0.12, np.deg2rad(phi_deg), 1.35)
        out = homogenized_first_order_flux(h_c, U_c, G_c, lambda_ve=lam_c, kappa_ptt=kap_c)
        sym_vals.append(float(np.linalg.norm(out["mean_flux"]) / out["scale"]))
    y_c = np.arange(n_cell) / n_cell
    y1_c = np.meshgrid(y_c, y_c, indexing="ij")[0]
    h_groove = 1.0 + 0.5 * np.sin(2.0 * np.pi * y1_c) + 0.25 * np.sin(4.0 * np.pi * y1_c + 1.0)
    out_g = homogenized_first_order_flux(h_groove, (np.cos(0.44), np.sin(0.44)), (-1.2, 1.1))
    groove_val = float(np.linalg.norm(out_g["mean_flux"]) / out_g["scale"])
    for U_c, G_c in [((1.0, 0.0), (0.0, 0.0)), ((1.0, 0.4), (-3.0, 2.0))]:
        h_a = periodic_elliptical_gap(n_cell, 0.30, 0.12, np.deg2rad(35.0), 1.35, asymmetry=0.6)
        out = homogenized_first_order_flux(h_a, U_c, G_c)
        asym_vals.append(float(np.linalg.norm(out["mean_flux"]) / out["scale"]))
    neutrality_sym = float(np.max(sym_vals))
    assert neutrality_sym < 1.0e-12 and groove_val < 1.0e-6 and min(asym_vals) > 1.0e-4, (sym_vals, groove_val, asym_vals)

    # Render Figure 5 combining CB-02 anisotropy curves (if available) and CB-03 PTT normal-stress saturation
    cb02_path = DATA_DIR / "cb02_carreau_cell_monotonicity.json"
    if not cb02_path.exists():
        import checks.check_cb02_carreau_cell_monotonicity as m02
        m02.run_check()
    cb02 = json.loads(cb02_path.read_text(encoding="utf-8"))

    ps.apply("elsarticle")
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize(1.0, 0.37))

    wi_v = np.asarray(cb02["wi_vals"])
    for label, curve in cb02["wi_anisotropy_curves"].items():
        axes[0].semilogx(wi_v, curve, label=label)
    for asymp in (4.0, 1.0 / 0.35, 2.0):
        axes[0].axhline(asymp, color="#888888", linestyle=":", linewidth=1.0, alpha=0.55, zorder=1)
    axes[0].set_ylim(0.85, 4.35)
    axes[0].set_xlabel(r"Carreau Weissenberg number $\lambda_c \dot{\gamma}$")
    axes[0].set_ylabel(r"Mobility anisotropy $A_\parallel / A_\perp$")
    axes[0].set_title(r"(a) Shear-thinning anisotropy $\to 1/n$")
    axes[0].grid(True)
    axes[0].legend(loc="upper left", fontsize=7.0)

    wi_ptt = p_uc.lambda_ve * gdots
    n1_oldroyd = 2.0 * p_uc.eta_p * p_uc.lambda_ve * (gdots ** 2)
    eta_app = tau_tot[:, 0] / gdots
    axes[1].loglog(wi_ptt, n1_vals, label=r"PTT $N_1(\dot{\gamma})$ ($\propto \dot{\gamma}^{2/3}$)")
    axes[1].loglog(wi_ptt, n1_oldroyd, label=r"Oldroyd-B $N_1$ ($\propto \dot{\gamma}^2$)")
    axes[1].loglog(wi_ptt, eta_app * 1.0e2, label=r"$10^2 \times \eta_{\mathrm{PTT}}(\dot{\gamma})$ [Pa$\cdot$s]")
    axes[1].text(70.0, 5.2e5, r"slope $2/3$", fontsize=6.8, color="#000000", rotation=17)
    axes[1].text(14.0, 4.2e6, r"slope $2$", fontsize=6.8, color="#000000", rotation=44)
    axes[1].set_xlabel(r"Gap Weissenberg number $\mathrm{Wi} = \lambda_{\mathrm{ve}} \dot{\gamma}$")
    axes[1].set_ylabel(r"Normal stress $N_1$ [Pa]")
    axes[1].set_title("(b) PTT normal-stress saturation")
    axes[1].set_ylim(1.0e-1, 3.5e8)
    axes[1].grid(True)
    axes[1].legend(loc="upper left", fontsize=6.8)

    ps.save(fig, FIGURES_DIR / "fig05_carreau_ptt_anisotropy")

    payload = {
        "claim": "CB-03",
        "max_cardano_cubic_rel_residual": max_cubic_res,
        "n2_over_n1_gordon_schowalter_error": n2_ratio_err,
        "high_wi_N1_power_exponent": slope_hi,
        "f0_at_gdot_1e5": float(cardano_stretch_factor(1.0e5, p_uc)),
        "de_cell_effective_at_gdot_5e4": float((p_uc.lambda_ve / cardano_stretch_factor(5.0e4, p_uc)) * 0.06 / 80.0e-6),
        "memory_stress_convergence_order_min": order_min,
        "memory_stress_convergence_order_max": order_max,
        "first_order_flux_boyko_stone_ratio": boyko_stone_ratio,
        "first_order_flux_max_ratio_error": max_ratio_err,
        "legacy_closure_pressure_driven_ratio": legacy_pressure_driven_ratio,
        "legacy_closure_sliding_ratio_min": legacy_sliding_ratio_min,
        "legacy_closure_sliding_ratio_max": legacy_sliding_ratio_max,
        "neutrality_symmetric_cell_rel_flux": neutrality_sym,
        "neutrality_groove_rel_flux": groove_val,
        "asymmetric_cell_rel_flux": float(max(asym_vals)),
        "status": "PASSED",
    }
    (DATA_DIR / "cb03_ptt_cardano_reduction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(
        f"[CB-03] checks passed | Cardano res={res['max_cardano_cubic_rel_residual']:.2e} | N1 slope={res['high_wi_N1_power_exponent']:.3f} | "
        f"Boyko-Stone ratio={res['first_order_flux_boyko_stone_ratio']:.8f} | legacy={res['legacy_closure_pressure_driven_ratio']:.3f} | "
        f"neutrality sym={res['neutrality_symmetric_cell_rel_flux']:.1e} asym={res['asymmetric_cell_rel_flux']:.1e}"
    )
