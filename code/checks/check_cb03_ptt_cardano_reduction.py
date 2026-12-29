"""Verification check `CB-03` (Section 3.2, Proposition 3.4 & Supplement Section SM3; Figure 5):
Closed-form Cardano stretch root `f_0^3 - f_0^2 = 2 * kappa_ptt * Wi^2` for affine upper-convected
Phan-Thien-Tanner viscoelasticity (`xi = 0`, Phan-Thien & Tanner 1977 Eq. 26), non-affine strand-slip
ratio `N_2 / N_1 = -xi / 2` (Eq. 22), and sub-quadratic normal-stress scaling `N_1 ~ gdot^(2/3)`
versus quadratic Oldroyd-B divergence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import pubstyle as ps
from common.paths import DATA_DIR, FIGURES_DIR, ensure_dirs
from rheology.ptt_viscoelastic import PTTParams, cardano_stretch_factor, ptt_shear_and_normal_stress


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
        "status": "PASSED",
    }
    (DATA_DIR / "cb03_ptt_cardano_reduction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(f"[CB-03] checks passed | Cardano res={res['max_cardano_cubic_rel_residual']:.2e} | N1 slope={res['high_wi_N1_power_exponent']:.3f}")
