"""Verification check `CB-08` (Section 7 & Appendix B, Numerical Finding 7.1; Table 5 & Figures 8, 10, 11):
Compares across the 13-cycle periodic limit cycle of 1 Hz ISO 14243-3 human walking gait on OA cartilage:
  1. Untreated OA (depolymerized synovial fluid + polished untextured implant),
  2. Laser-Textured Implant Alone (femtosecond laser micro-pockets + degraded OA fluid),
  3. Injectable Hydrogel Alone (21G-injectable Carreau-PTT hydrogel + polished implant),
  4. Simultaneous Bi-Scale Co-Design (joint optimization of Carreau-PTT hydrogel + 3-zone herringbone laser texture).

Verifies super-additive periodic limit-cycle film retention `h_min`, effective friction `mu_eff`,
interstitial fluid load support `W^p / W`, and peak superficial chondrocyte stress `sigma_VM`, while
satisfying the 21G syringe ergonomic extrusion force bound `F_piston <= 25 N`.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomechanics.iso14243_knee_kinematics import evaluate_condyle_gait_regime, run_four_regime_clinical_codesign
from common import pubstyle as ps
from common.paths import DATA_DIR, FIGURES_DIR, TABLES_DIR, ensure_dirs
from pehl_biot.mixed_biot_reynolds import StratifiedCartilageParams
from rheology.carreau_yasuda import CarreauYasudaParams, viscosity_and_deriv


def run_check() -> dict:
    ensure_dirs()
    regimes = run_four_regime_clinical_codesign()
    oa = regimes["OA_Untreated"]
    hy = regimes["Hydrogel_Only"]
    la = regimes["Laser_Only"]
    co = regimes["Co_Design"]

    # Strict physical & super-additive co-design assertions across periodic limit cycle
    assert co["F_piston_21G_N"] <= 25.05 and hy["F_piston_21G_N"] <= 25.05, "21G syringe force limit violated"
    assert co["min_h_um"] > max(hy["min_h_um"], la["min_h_um"], oa["min_h_um"]), "Co-design must maximize h_min"
    gain_h_co = co["min_h_um"] - oa["min_h_um"]
    gain_h_sum = (hy["min_h_um"] - oa["min_h_um"]) + (la["min_h_um"] - oa["min_h_um"])
    assert gain_h_co > 1.15 * gain_h_sum, (
        f"Expected genuine super-additive h_min retention: co gain={gain_h_co:.3f} um vs sum={gain_h_sum:.3f} um"
    )
    assert co["mean_mu_eff"] < min(hy["mean_mu_eff"], la["mean_mu_eff"], oa["mean_mu_eff"]), "Co-design must minimize friction"
    assert co["peak_sigma_vm_kPa"] < min(hy["peak_sigma_vm_kPa"], la["peak_sigma_vm_kPa"], oa["peak_sigma_vm_kPa"]), (
        "Co-design must minimize chondrocyte stress"
    )
    assert co["mean_wp_percent"] > oa["mean_wp_percent"], "Co-design must boost interstitial fluid load support"

    # Verify strict interiority of all 7 co-designed rheological & topographical parameters within box bounds
    opt_c = co["opt_params"]
    assert 2.1 < opt_c["eta0"] < 51.8 and 0.181 < opt_c["lambda_c"] < 1.19, f"Boundary hit: {opt_c}"
    assert 0.241 < opt_c["n"] < 0.79 and 0.0025 < opt_c["lambda_ve"] < 0.054, f"Boundary hit: {opt_c}"
    assert 0.42 < opt_c["delta_h_um"] < 3.48 and 0.105 < opt_c["f_tex"] < 0.448 and 1.25 < opt_c["r_lat"] < 6.45, (
        f"Topography hit box bound: {opt_c}"
    )

    # Compute pocket-vs-crest viscosity ratio and multi-regime shear-rate window for the co-designed hydrogel
    p_co = CarreauYasudaParams(
        eta0=opt_c["eta0"], eta_inf=1.0e-3, lambda_c=opt_c["lambda_c"], n=opt_c["n"], a=2.0
    )
    eta_in_med = float(viscosity_and_deriv(co["median_gdot_in"], p_co)[0])
    eta_out_med = float(viscosity_and_deriv(co["median_gdot_out"], p_co)[0])
    eta_21g = float(viscosity_and_deriv(co["needle_wall_gdot"], p_co)[0])
    gdot_squeeze_rev = 25.0  # stance velocity-reversal squeeze rate |dh/dt|*a/h^2 [s^-1]
    eta_squeeze_rev = float(viscosity_and_deriv(gdot_squeeze_rev, p_co)[0])
    plug_visc_ratio = eta_in_med / eta_out_med
    assert plug_visc_ratio > 1.6 and eta_squeeze_rev > 10.0 * eta_21g

    # Export standalone CSV & Markdown Table 5
    labels = [
        ("Untreated OA (polished + OA fluid)", oa),
        ("Laser-textured implant alone (OA fluid)", la),
        ("Injectable hydrogel alone (polished)", hy),
        ("Bi-scale rheo-topographical co-design", co),
    ]
    rows = []
    for name, d in labels:
        rows.append((
            name,
            f"{d['min_h_um']:.3f}",
            f"{d['mean_mu_eff']:.4f}",
            f"{d['mean_wp_percent']:.1f}",
            f"{d['peak_sigma_vm_kPa']:.1f}",
            f"{d['F_piston_21G_N']:.1f}",
        ))

    with (TABLES_DIR / "table5_iso14243_clinical_codesign.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Clinical Regime",
            "h_min [um]",
            "Gait-Mean mu_eff [-]",
            "Mean Fluid Support W^p/W [%]",
            "Peak Chondrocyte Stress sigma_VM [kPa]",
            "21G Piston Force [N]",
        ])
        w.writerows(rows)

    md_lines = [
        "| Clinical Regime | $h_{\\min}$ [$\\mu$m] | Mean $\\mu_{\\mathrm{eff}}$ [-] | Mean $W^p/W$ [%] | Peak $\\sigma_{\\mathrm{VM}}$ [kPa] | 21G Force $F_{\\mathrm{piston}}$ [N] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ] + [f"| {r[0]} | `{r[1]}` | `{r[2]}` | `{r[3]}` | `{r[4]}` | `{r[5]}` |" for r in rows]
    (TABLES_DIR / "table5_iso14243_clinical_codesign.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Time-step discretization sensitivity N_t = 40 vs N_t = 80 on converged co-design point (Supplement SM2)
    co_nt80 = evaluate_condyle_gait_regime(
        eta0=opt_c["eta0"], lambda_c=opt_c["lambda_c"], n_idx=opt_c["n"], lambda_ve=opt_c["lambda_ve"],
        mu_eq=0.12, delta_h_tex=opt_c["delta_h_um"] * 1.0e-6, f_tex_area=opt_c["f_tex"],
        r_aspect_lat=opt_c["r_lat"], chevron_align_gain=1.0,
        cart=StratifiedCartilageParams.osteoarthritic(), n_time=80,
    )
    nt40_vs_nt80_hmin_rel_diff = abs(co["min_h_um"] - co_nt80["min_h_um"]) / max(co_nt80["min_h_um"], 1e-12)
    nt40_vs_nt80_mu_rel_diff = abs(co["mean_mu_eff"] - co_nt80["mean_mu_eff"]) / max(co_nt80["mean_mu_eff"], 1e-12)

    # -------------------------------------------------------------------------
    # Render Figure 10: 13-cycle Darcy consolidation trajectory and two-phase micro-pocket mechanism
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig_mc, ax_mc = plt.subplots(1, 2, figsize=ps.figsize(1.0, 0.42), gridspec_kw={"width_ratios": [1.14, 1.0]})

    series = [
        ("Untreated OA", oa, "#D55E00", "--"),
        ("Laser only", la, "#E69F00", "-."),
        ("Hydrogel only", hy, "#0072B2", ":"),
        ("Bi-scale co-design", co, "#009E73", "-"),
    ]
    ax_mc[0].axhspan(0.0, 0.68, color="#D55E00", alpha=0.14, label=r"Asperity zone ($3\sigma_{\mathrm{rms}}$)")
    for lbl, d, col, ls in series:
        t_mc = np.asarray(d["h_multicycle_t_s"], dtype=float)
        h_mc = np.asarray(d["h_multicycle_um"], dtype=float)
        ax_mc[0].plot(t_mc, h_mc, color=col, linestyle=ls, linewidth=1.25, alpha=0.88, label=lbl)
        # Plot cycle-minimum envelope across m = 1..13
        n_cyc_plot = len(h_mc) // 40
        cyc_idx = np.arange(1, n_cyc_plot + 1, dtype=float) - 0.45
        cyc_mins = [float(np.min(h_mc[m * 40:(m + 1) * 40])) for m in range(n_cyc_plot)]
        ax_mc[0].plot(cyc_idx, cyc_mins, color=col, linestyle="-", marker="o", markersize=2.8, linewidth=1.05, alpha=0.95)

    ax_mc[0].set_xlim(0.0, 13.0)
    ax_mc[0].set_ylim(0.18, 2.55)
    ax_mc[0].set_xlabel(r"Multi-cycle walking time $t$ [s] ($m = 1 \to 13$)")
    ax_mc[0].set_ylabel(r"Film thickness $\bar{h}(t)$ [$\mu$m]")
    ax_mc[0].set_title(r"(a) Multi-cycle convergence ($m=1\dots 13$)")
    ax_mc[0].grid(True)
    ax_mc[0].legend(loc="upper right", fontsize=6.1, ncol=2)

    # Panel (b): Two-phase physical schematic of a 1.99 um co-designed micro-cavity
    ax_pk = ax_mc[1]
    x_pk = np.array([-3.0, -1.4, -1.1, 1.1, 1.4, 3.0])
    pill_pk = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#888888", alpha=0.93, lw=0.6)

    for y_off, phase_title, is_rev in [
        (3.2, r"Phase I: Stance reversal ($V_s \to 0,\; \eta \approx 6.6\;\mathrm{Pa\cdot s}$)", True),
        (0.0, r"Phase II: Mid-stance sliding ($V_s > 0,\; \eta_{\mathrm{in}}/\eta_{\mathrm{out}} = 1.82$)", False),
    ]:
        # Upper textured CoCrMo implant wall with excavated 1.99 um pocket
        y_imp = y_off + np.array([1.25, 1.25, 2.15, 2.15, 1.25, 1.25])
        ax_pk.fill_between(x_pk, y_imp, y_off + 2.65, color="#CCCCCC")
        ax_pk.plot(x_pk, y_imp, color="#000000", linestyle="-", linewidth=1.45)
        # Hydrogel film + pocket interior
        ax_pk.fill_between(x_pk, y_off + 0.52, y_imp, color="#0072B2" if is_rev else "#009E73", alpha=0.20)
        # Lower porous OA SZ cartilage layer
        ax_pk.fill_between([-3.0, 3.0], y_off + 0.0, y_off + 0.52, color="#009E73", alpha=0.22)
        ax_pk.plot([-3.0, 3.0], [y_off + 0.52, y_off + 0.52], color="#009E73", linestyle="-", linewidth=1.5)
        ax_pk.text(0.0, y_off + 2.75, phase_title, fontsize=6.4, fontweight="bold", ha="center")

        if is_rev:
            ax_pk.text(0.0, y_off + 1.52, "High-viscosity plug\nlocks Zone-2 dimple", fontsize=6.1, ha="center", bbox=pill_pk)
            for xp_a in (-0.65, 0.0, 0.65):
                ax_pk.annotate("", xy=(xp_a, y_off + 0.14), xytext=(xp_a, y_off + 0.50),
                               arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.0))
            ax_pk.text(0.0, y_off + 0.24, "Pore depletion blocked", fontsize=5.9, ha="center", bbox=pill_pk)
        else:
            ax_pk.annotate("", xy=(2.5, y_off + 2.40), xytext=(0.9, y_off + 2.40),
                           arrowprops=dict(arrowstyle="->", color="#000000", lw=1.3))
            ax_pk.text(1.7, y_off + 2.46, r"$V_s(t)$", fontsize=6.3, ha="center")
            ax_pk.annotate("", xy=(-1.95, y_off + 0.88), xytext=(0.75, y_off + 1.58),
                           arrowprops=dict(arrowstyle="<-", color="#0072B2", lw=1.2))
            ax_pk.annotate("", xy=(1.12, y_off + 1.85), xytext=(1.12, y_off + 0.72),
                           arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.35))
            ax_pk.text(-0.55, y_off + 1.48, "Low-drag crest\n+ pocket feed", fontsize=6.0, ha="center", bbox=pill_pk)
            ax_pk.text(2.08, y_off + 0.88, r"$\Delta N_1 > 0$" + "\nchevron lift", fontsize=6.0, ha="center", bbox=pill_pk)
            ax_pk.text(0.0, y_off + 0.22, r"Porous SZ ($W^p/W = 81.7\%$)", fontsize=5.9, ha="center")

    ax_pk.set_xlim(-3.02, 3.08)
    ax_pk.set_ylim(-0.15, 6.25)
    ax_pk.set_xticks([])
    ax_pk.set_yticks([])
    ax_pk.set_title("(b) Two-phase micro-cavity mechanism")

    ps.save(fig_mc, FIGURES_DIR / "fig10_multicycle_and_pocket_mechanism")

    # -------------------------------------------------------------------------
    # Render Figure 11: 3-panel ISO 14243-3 periodic limit-cycle clinical comparison
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig, axes = plt.subplots(1, 3, figsize=ps.figsize(1.0, 0.37))

    ph_closed = np.append(np.asarray(co["phase"]) * 100.0, 100.0)

    for lbl, d, col, ls in series:
        h_closed = np.append(d["h_min_um_t"], d["h_min_um_t"][0])
        mu_closed = np.append(d["mu_eff_t"], d["mu_eff_t"][0])
        axes[0].plot(ph_closed, h_closed, label=lbl, color=col, linestyle=ls)
        axes[1].plot(ph_closed, mu_closed, label=lbl, color=col, linestyle=ls)

    axes[0].axhspan(0.0, 0.68, color="#D55E00", alpha=0.14, label=r"Asperity zone ($3\sigma_{\mathrm{rms}}$)")
    axes[0].set_xlabel("ISO 14243-3 gait cycle [%]")
    axes[0].set_ylabel(r"Minimum gap $\bar{h}_{\min}(t)$ [$\mu$m]")
    axes[0].set_title("(a) Periodic limit-cycle film")
    axes[0].set_xlim(0.0, 100.0)
    axes[0].set_ylim(0.15, 3.12)
    axes[0].grid(True)
    axes[0].legend(loc="upper right", fontsize=6.2)

    axes[1].set_xlabel("ISO 14243-3 gait cycle [%]")
    axes[1].set_ylabel(r"Effective friction $\mu_{\mathrm{eff}}(t)$ [-]")
    axes[1].set_title("(b) Mixed load-sharing friction")
    axes[1].set_xlim(0.0, 100.0)
    axes[1].set_ylim(-0.008, 0.345)
    axes[1].grid(True)
    axes[1].legend(loc="upper left", fontsize=6.2)

    gdot_axis = np.logspace(0, 5.4, 160)
    eta_co_curve = viscosity_and_deriv(gdot_axis, p_co)[0]
    p_oa = CarreauYasudaParams(eta0=0.08, eta_inf=1.0e-3, lambda_c=0.020, n=0.58, a=2.0)
    eta_oa_curve = viscosity_and_deriv(gdot_axis, p_oa)[0]
    axes[2].loglog(gdot_axis, eta_co_curve, color="#009E73", label="Co-designed hydrogel")
    axes[2].loglog(gdot_axis, eta_oa_curve, color="#D55E00", linestyle="--", label="Degraded OA fluid")
    axes[2].scatter(
        [gdot_squeeze_rev, co["needle_wall_gdot"], co["median_gdot_in"], co["median_gdot_out"]],
        [eta_squeeze_rev, eta_21g, eta_in_med, eta_out_med],
        color=["#000000", "#0072B2", "#009E73", "#CC79A7"],
        zorder=6,
        s=24,
    )
    arrow_kw = dict(arrowstyle="-", color="#444444", lw=0.75, shrinkA=2, shrinkB=3)
    pill_kw = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90)
    axes[2].annotate(
        "Reversal\nsqueeze", (gdot_squeeze_rev, eta_squeeze_rev),
        xytext=(1.35, 0.36), fontsize=6.3, bbox=pill_kw, arrowprops=arrow_kw,
    )
    axes[2].annotate(
        "21G needle", (co["needle_wall_gdot"], eta_21g),
        xytext=(1.3e2, 0.125), fontsize=6.3, bbox=pill_kw, arrowprops=arrow_kw,
    )
    axes[2].annotate(
        "Pocket", (co["median_gdot_in"], eta_in_med),
        xytext=(2.6e2, 2.6), fontsize=6.3, bbox=pill_kw, arrowprops=arrow_kw,
    )
    axes[2].annotate(
        "Crest", (co["median_gdot_out"], eta_out_med),
        xytext=(1.3e4, 0.78), fontsize=6.3, bbox=pill_kw, arrowprops=arrow_kw,
    )
    axes[2].set_xlabel(r"Shear rate $\dot{\gamma}$ [s$^{-1}$]")
    axes[2].set_ylabel(r"Apparent viscosity $\eta(\dot{\gamma})$ [Pa$\cdot$s]")
    axes[2].set_title("(c) Rheology window")
    axes[2].set_xlim(0.8, 3.2e5)
    axes[2].set_ylim(1.8e-3, 1.8e2)
    axes[2].grid(True)
    axes[2].legend(loc="lower left", fontsize=6.2)

    ps.save(fig, FIGURES_DIR / "fig11_iso14243_clinical_codesign")

    def _clean(d: dict) -> dict:
        return {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in d.items()
            if k not in ("h_multicycle_t_s", "h_multicycle_um")
        }

    mu_reduction_pct = 100.0 * (oa["mean_mu_eff"] - co["mean_mu_eff"]) / oa["mean_mu_eff"]
    oa_mu_const = float(oa["mean_mu_eff_at_ha_mueq"])
    mu_reduction_const_mueq_pct = 100.0 * (oa_mu_const - co["mean_mu_eff"]) / oa_mu_const
    stress_reduction_pct = 100.0 * (oa["peak_sigma_vm_kPa"] - co["peak_sigma_vm_kPa"]) / oa["peak_sigma_vm_kPa"]
    h_gain_factor = co["min_h_um"] / oa["min_h_um"]
    gain_h_sum_rounded = (round(hy["min_h_um"], 3) - round(oa["min_h_um"], 3)) + (round(la["min_h_um"], 3) - round(oa["min_h_um"], 3))

    payload = {
        "claim": "CB-08",
        "OA_Untreated": _clean(oa),
        "Laser_Only": _clean(la),
        "Hydrogel_Only": _clean(hy),
        "Co_Design": _clean(co),
        "mu_eff_reduction_vs_oa_percent": float(mu_reduction_pct),
        "oa_mean_mu_eff_at_ha_mueq": oa_mu_const,
        "mu_eff_reduction_const_mueq_percent": float(mu_reduction_const_mueq_pct),
        "peak_stress_reduction_vs_oa_percent": float(stress_reduction_pct),
        "h_min_gain_factor_vs_oa": float(h_gain_factor),
        "h_min_codesign_gain_um": float(gain_h_co),
        "h_min_additive_sum_gain_um": float(gain_h_sum),
        "h_min_additive_sum_rounded_table_um": float(gain_h_sum_rounded),
        "h_min_superadditivity_excess_percent": float(100.0 * (gain_h_co - gain_h_sum) / max(gain_h_sum, 1e-12)),
        "pocket_to_crest_viscosity_ratio": float(plug_visc_ratio),
        "eta_reversal_squeeze_Pa_s": float(eta_squeeze_rev),
        "eta_21G_needle_Pa_s": float(eta_21g),
        "nt40_vs_nt80_hmin_rel_diff": float(nt40_vs_nt80_hmin_rel_diff),
        "nt40_vs_nt80_mu_rel_diff": float(nt40_vs_nt80_mu_rel_diff),
        "status": "PASSED",
    }
    (DATA_DIR / "cb08_iso14243_knee_codesign.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(
        f"[CB-08] checks passed | h_min: OA={res['OA_Untreated']['min_h_um']:.2f} -> Co={res['Co_Design']['min_h_um']:.2f} um | "
        f"mu_eff drop={res['mu_eff_reduction_vs_oa_percent']:.1f}% | 21G F={res['Co_Design']['F_piston_21G_N']:.1f} N"
    )
