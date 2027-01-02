"""Verification check `CB-06` (Section 4.3, Theorem 4.3 & Corollary 4.4; Figures 8 and 9):
  1. Unidirectional flow (`G_0 || V_s || grad lambda_0`): the structure tensor `M_cost^(0)` is diagonal in the
     flow frame, so the optimal groove is aligned with or perpendicular to the flow.
  2. Orthogonal equivariance `M[RG, RV, R grad lambda] = R M R^T` for rotations and reflections, hence
     mirror-image transverse pressure gradients `+/- G_ML` give mirror-image groove angles for the inelastic
     Carreau fluid (the first-order viscoelastic correction vanishes for centrally symmetric cavities, CB-03).
  3. Shear-thinning aspect-ratio amplification `r*(n)` as `n` decreases from `1.0` to `0.28`.
  4. Stage-I J-curve condylar atlas `(phi*, r*)` assembled directly from the converged 3D coupled
     Biot-Donnan-Reynolds PDE forward fields `(h_bar, grad p_0)` and exact backward-Euler discrete transpose
     adjoint field `grad lambda_0` for a 21G-feasible reference HA gel (`F_piston <= 20 N`, `R_split <= 1`)
     and for OA synovial fluid, with diagnostic comparison against the prescribed-dome ansatz, grid
     refinement (`9x11` vs `13x15`), and non-overlapping `S_{r*,phi*}`-scaled 3D relief rendering.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from matplotlib.colors import LightSource
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomechanics.condyle_jcurve_geometry import ISO14243_TABLE1_KNOTS, condyle_jcurve_radius
from biomechanics.iso14243_knee_kinematics import (
    ISO14243KneeCycle,
    atlas_zone_statistics,
    compute_condyle_3zone_laser_atlas,
    evaluate_gait_waveforms,
    gait_waveform_summary,
    local_sliding_and_entrainment,
)
from common import pubstyle as ps
from common.paths import DATA_DIR, FIGURES_DIR, ensure_dirs
from eshelby.anisotropic_eshelby import assemble_structure_tensor, optimal_groove_from_structure_tensor
from rheology.carreau_yasuda import CarreauYasudaParams
from rheology.injectability_wr import SyringeSpec, compute_piston_force_at_target_flow
from rheology.ptt_viscoelastic import multimode_split_ratio


def _wrapped_angle_diff_deg(phi1_rad, phi0_rad):
    diff = (np.asarray(phi1_rad) - np.asarray(phi0_rad) + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    return np.degrees(diff)


def _groove(t: dict, r_max: float = 6.5) -> dict:
    return optimal_groove_from_structure_tensor(
        t["M0"], r_max=r_max, a_in_mean=float(t["a_in_mean"]), kappa_out_mean=float(t["kappa_out_mean"])
    )


def run_check() -> dict:
    ensure_dirs()
    spec = SyringeSpec()
    # 21G-feasible & split-admissible reference HA hydrogel (`F_piston < 20 N`, `R_split < 1`)
    cy = CarreauYasudaParams(eta0=11.0, eta_inf=1.0e-3, lambda_c=0.20, n=0.36, a=2.0, eta_int=1.0e-3)
    ref_lam_ve = 0.026
    ref_inj = compute_piston_force_at_target_flow(cy, lambda_ve=ref_lam_ve, spec=spec)
    ref_split, _ = multimode_split_ratio(cy, ref_lam_ve, spec.kappa_ptt, spec.beta_ve)
    assert float(ref_inj["F_piston_21G_N"]) <= spec.F_max and float(ref_split) <= 1.0, (
        f"Reference HA gel must satisfy 21G & split gates: F={ref_inj['F_piston_21G_N']}, split={ref_split}"
    )

    cy_oa = CarreauYasudaParams(eta0=0.08, eta_inf=1.0e-3, lambda_c=0.020, n=0.58, a=2.0, eta_int=1.0e-3)

    # 1. Unidirectional flow: M0 is diagonal in the flow frame
    h_1 = np.array([1.15e-6])
    dt_1 = np.array([1.0])
    Vs_1 = np.array([[0.085, 0.0]])
    G_unidir = np.array([[-1.4e7, 0.0]])
    t_uni = assemble_structure_tensor(h_1, 1.35e-6, G_unidir, Vs_1, +2.2e-7 * G_unidir, dt_1, cy)
    M_uni = np.asarray(t_uni["M0"])
    unidir_offdiag_rel = float(abs(M_uni[0, 1]) / max(np.max(np.abs(np.diag(M_uni))), 1e-300))
    phi_uni_deg = float(np.degrees(_groove(t_uni)["phi_star_rad"]))
    unidir_axis_dev_deg = float(min(abs(_wrapped_angle_diff_deg(np.radians(phi_uni_deg), 0.0)),
                                    abs(_wrapped_angle_diff_deg(np.radians(phi_uni_deg), 0.5 * np.pi))))
    assert unidir_offdiag_rel < 1e-12 and unidir_axis_dev_deg < 1e-9, (unidir_offdiag_rel, unidir_axis_dev_deg)

    # 2. Orthogonal equivariance and mirror-image groove angles (inelastic fluid)
    rng = np.random.default_rng(20261230)
    G_gen = np.array([[-1.1e7, +1.5e7], [0.6e7, 0.4e7], [-0.3e7, -0.9e7]])
    V_gen = np.array([[0.085, 0.0], [0.03, -0.05], [-0.06, 0.02]])
    L_gen = 2.2e-7 * np.array([[-0.9e7, 1.2e7], [0.5e7, 0.6e7], [-0.1e7, -1.0e7]])
    h_3 = np.array([1.15e-6, 0.9e-6, 1.4e-6])
    dt_3 = np.array([0.3, 0.3, 0.4])
    M_ref = np.asarray(assemble_structure_tensor(h_3, 1.35e-6, G_gen, V_gen, L_gen, dt_3, cy)["M0"])
    equiv_err = 0.0
    for k in range(6):
        th = float(rng.uniform(0.0, 2.0 * np.pi))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        if k % 2 == 1:
            R = R @ np.diag([1.0, -1.0])
        M_R = np.asarray(assemble_structure_tensor(h_3, 1.35e-6, G_gen @ R.T, V_gen @ R.T, L_gen @ R.T, dt_3, cy)["M0"])
        equiv_err = max(equiv_err, float(np.linalg.norm(M_R - R @ M_ref @ R.T) / np.linalg.norm(M_ref)))
    assert equiv_err < 1e-10, f"Equivariance of M0 failed: {equiv_err}"

    G_pos = np.array([[-1.1e7, +1.5e7]])
    G_neg = np.array([[-1.1e7, -1.5e7]])
    phi_pos = float(_wrapped_angle_diff_deg(_groove(assemble_structure_tensor(h_1, 1.35e-6, G_pos, Vs_1, +2.2e-7 * G_pos, dt_1, cy))["phi_star_rad"], 0.0))
    phi_neg = float(_wrapped_angle_diff_deg(_groove(assemble_structure_tensor(h_1, 1.35e-6, G_neg, Vs_1, +2.2e-7 * G_neg, dt_1, cy))["phi_star_rad"], 0.0))
    mirror_err = abs(phi_pos + phi_neg)
    assert mirror_err < 1e-9 and abs(phi_pos) > 1.0, f"Mirror-image groove angles failed: {phi_pos}, {phi_neg}"

    # 3. Shear-thinning aspect-ratio scaling r*(n) under reciprocating sagittal sliding + rotary pressure ring
    n_list = [1.00, 0.60, 0.40, 0.28]
    r_by_n: dict[str, float] = {}
    angles_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    G_ring = np.vstack([1.2e6 * np.stack([np.cos(angles_8), np.sin(angles_8)], axis=1)] * 2)
    Vs_ring = np.vstack([np.tile(np.array([+0.12, 0.0]), (8, 1)), np.tile(np.array([-0.12, 0.0]), (8, 1))])
    h_ring = np.full(16, 1.1e-6)
    dt_ring = np.full(16, 1.0 / 16.0)
    for nv in n_list:
        pn = (
            CarreauYasudaParams(eta0=11.0, eta_inf=10.999999, lambda_c=0.20, n=1.0)
            if nv == 1.00
            else CarreauYasudaParams(eta0=11.0, eta_inf=1.0e-3, lambda_c=0.20, n=nv)
        )
        tr_n = assemble_structure_tensor(h_ring, 1.3e-6, G_ring, Vs_ring, +2.2e-7 * G_ring, dt_ring, pn)
        r_by_n[f"{nv:.2f}"] = float(_groove(tr_n, r_max=12.0)["r_star"])
    assert r_by_n["0.28"] > r_by_n["1.00"], f"Expected shear-thinning elongation, got {r_by_n}"

    # 4. Stage-I 3D PDE-Adjoint condylar atlas for the 21G-feasible reference HA gel and for OA synovial fluid
    cfg = ISO14243KneeCycle()
    atlas = compute_condyle_3zone_laser_atlas(cy_params=cy, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg, use_3d_pde_fields=True)
    atlas_oa = compute_condyle_3zone_laser_atlas(cy_params=cy_oa, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg, use_3d_pde_fields=True)
    atlas_ansatz = compute_condyle_3zone_laser_atlas(cy_params=cy, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg, use_3d_pde_fields=False)

    x_mm = atlas["x_AP_mm"]
    y_mm = atlas["y_ML_mm"]
    stats = atlas_zone_statistics(atlas, cfg)
    stats_oa = atlas_zone_statistics(atlas_oa, cfg)
    stats_ansatz = atlas_zone_statistics(atlas_ansatz, cfg)

    def _ellip_weighted_dev(a1: dict, a0: dict) -> np.ndarray:
        r_min_pair = np.minimum(a1["r_star"], a0["r_star"])
        wt = np.clip(1.0 - 1.0 / np.maximum(r_min_pair, 1.0), 0.0, 1.0) ** 2
        return wt * np.abs(_wrapped_angle_diff_deg(a1["phi_star_rad"], a0["phi_star_rad"]))

    fluid_dev = _ellip_weighted_dev(atlas, atlas_oa)
    pde_vs_ansatz_dev = _ellip_weighted_dev(atlas, atlas_ansatz)

    # Grid & PDE resolution sensitivity: 9x11 (on 7x9x3 PDE) vs 13x15 (on 9x11x3 PDE)
    atlas_13 = compute_condyle_3zone_laser_atlas(
        cy_params=cy, nx_grid=13, ny_grid=15, n_time=16, cfg=cfg, use_3d_pde_fields=True, nx_pde=9, ny_pde=11
    )
    stats_13 = atlas_zone_statistics(atlas_13, cfg)
    grid_z2_r_diff = abs(stats_13["zone2_mean_r"] - stats["zone2_mean_r"])

    # Invariance under positive rescaling of the 3D PDE adjoint multiplier & sensitivity to rotation
    atlas_scale = compute_condyle_3zone_laser_atlas(
        cy_params=cy, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg, adjoint_scale=10.0, use_3d_pde_fields=True
    )
    scale_dev = float(np.max(_ellip_weighted_dev(atlas_scale, atlas)))
    scale_r_dev = float(np.max(np.abs(atlas_scale["r_star"] - atlas["r_star"])))
    adjoint_rot: dict[str, float] = {}
    for deg in (30.0, 90.0, 180.0):
        a_rot = compute_condyle_3zone_laser_atlas(
            cy_params=cy, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg,
            adjoint_rotation_rad=float(np.radians(deg)), use_3d_pde_fields=True,
        )
        adjoint_rot[f"{deg:.0f}"] = float(np.median(_ellip_weighted_dev(a_rot, atlas)))

    atlas_r12 = compute_condyle_3zone_laser_atlas(
        cy_params=cy, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg, r_max=12.0, use_3d_pde_fields=True
    )
    stats_r12 = atlas_zone_statistics(atlas_r12, cfg)
    gait = gait_waveform_summary(cfg)

    # -------------------------------------------------------------------------
    # Render Figure 8: 3D J-curve condyle, 21G 16.7:1 contraction, and ISO 14243-3 periodic gait waveforms
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig_in = plt.figure(figsize=ps.figsize(1.0, 0.39))
    gs_in = GridSpec(1, 3, figure=fig_in, width_ratios=[1.15, 0.88, 1.08])

    ax3d_a = fig_in.add_subplot(gs_in[0, 0], projection="3d")
    u_ml = np.linspace(-15.5, 15.5, 56)
    v_ap = np.linspace(-12.5, 12.5, 48)
    U_ml, V_ap = np.meshgrid(u_ml, v_ap, indexing="xy")
    # Multi-radius sagittal J-curve (R_d = 32 mm anteriorly -> R_p = 18 mm posteriorly) + coronal crown R_ML = 20 mm
    th_sag_a = np.clip(-V_ap / 22.0, -0.4, 1.2)
    R_sag_mm = 1.0e3 * condyle_jcurve_radius(th_sag_a)
    Z_dome = 1.15 + (V_ap ** 2) / (2.0 * R_sag_mm) + (U_ml ** 2) / (2.0 * 20.0)
    ls_a = LightSource(azdeg=315, altdeg=45)
    rgb_dome = ls_a.shade(Z_dome, cmap=plt.cm.Blues, vert_exag=0.35, blend_mode="soft")
    ax3d_a.plot_surface(U_ml, V_ap, Z_dome, facecolors=rgb_dome, rstride=2, cstride=2, linewidth=0, antialiased=True, alpha=0.92)

    U_b, V_b = np.meshgrid(np.linspace(-15.5, 15.5, 18), np.linspace(-12.5, 12.5, 16), indexing="xy")
    ax3d_a.plot_surface(U_b, V_b, np.zeros_like(U_b), color="#009E73", alpha=0.45, linewidth=0)
    ax3d_a.plot_surface(U_b, V_b, np.full_like(U_b, -1.8), color="#E69F00", alpha=0.30, linewidth=0)
    for z_lvl, col_l in [(0.0, "#009E73"), (-0.30, "#0072B2"), (-1.35, "#D55E00"), (-1.80, "#444444")]:
        ax3d_a.plot([-15.5, 15.5], [-12.5, -12.5], [z_lvl, z_lvl], color=col_l, linestyle="-", linewidth=1.15)
        ax3d_a.plot([15.5, 15.5], [-12.5, 12.5], [z_lvl, z_lvl], color=col_l, linestyle="-", linewidth=1.15)

    th_c = np.linspace(0.0, 2.0 * np.pi, 140)
    ax3d_a.plot(14.5 * np.cos(th_c), 11.5 * np.sin(th_c), np.full_like(th_c, 0.04), color="#000000", linestyle="--", linewidth=1.1)
    piv_ml = cfg.y_pivot_ML * 1.0e3
    ax3d_a.scatter([piv_ml], [0.0], [0.08], color="#D55E00", s=26, marker="o", zorder=10)
    for y_q in (-2.5, 4.0, 10.5):
        for x_q in (-6.5, 0.0, 6.5):
            vsx, vsy, _, _ = local_sliding_and_entrainment(x_q * 1e-3, y_q * 1e-3, 0.032, 0.045, 2.2, cfg)
            ax3d_a.quiver(y_q, x_q, 0.08, float(vsy) * 115.0, float(vsx) * 115.0, 0.0, color="#D55E00", linewidth=1.0, arrow_length_ratio=0.35)
    ax3d_a.quiver(4.0, -4.0, 0.10, 0.0, 6.2, 0.0, color="#000000", linewidth=1.25, arrow_length_ratio=0.28)
    ax3d_a.quiver(4.0, -4.0, 0.10, 6.2, 0.0, 0.0, color="#000000", linewidth=1.25, arrow_length_ratio=0.28)
    ax3d_a.quiver(4.0, -4.0, 0.10, 0.0, 0.0, 2.6, color="#0072B2", linewidth=1.35, arrow_length_ratio=0.28)
    pill_s = dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#999999", alpha=0.92, lw=0.6)
    ax3d_a.text2D(0.01, 0.44, r"Pivot $\boldsymbol{\xi}_{\mathrm{piv}}$", transform=ax3d_a.transAxes, fontsize=6.1, bbox=pill_s)
    ax3d_a.text2D(0.62, 0.39, r"$(\boldsymbol{\tau}_1,\boldsymbol{\tau}_2,\mathbf{n})$", transform=ax3d_a.transAxes, fontsize=6.1, bbox=pill_s)
    ax3d_a.view_init(elev=25, azim=-58)
    ax3d_a.set_xlim(-16.0, 16.0)
    ax3d_a.set_ylim(-13.5, 13.5)
    ax3d_a.set_zlim(-2.0, 6.8)
    ax3d_a.set_box_aspect((1.16, 0.98, 0.64))
    ax3d_a.xaxis.pane.fill = False
    ax3d_a.yaxis.pane.fill = False
    ax3d_a.zaxis.pane.fill = False
    ax3d_a.tick_params(pad=0, labelsize=6.5)
    ax3d_a.set_xlabel(r"$y_{\mathrm{ML}}$ [mm]", labelpad=-4, fontsize=7.2)
    ax3d_a.set_ylabel(r"$x_{\mathrm{AP}}$ [mm]", labelpad=-4, fontsize=7.2)
    ax3d_a.set_zticks([-2, 0, 3, 6])
    ax3d_a.set_title(r"(a) J-curve condyle & SZ/MZ/DZ", fontsize=8.0, pad=2)

    # Panel (b): 21G syringe 16.7:1 barrel-to-needle contraction & Cardano-Bagley entrance zone
    ax_syr = fig_in.add_subplot(gs_in[0, 1])
    z_syr = np.linspace(-4.0, 7.5, 220)
    r_wall = 0.42 + (3.65 - 0.42) * 0.5 * (1.0 - np.tanh((z_syr - 0.0) / 0.58))
    ax_syr.fill_between(z_syr, -r_wall, r_wall, color="#0072B2", alpha=0.14)
    ax_syr.axvspan(-0.95, 0.95, color="#CC79A7", alpha=0.18)
    ax_syr.plot(z_syr, r_wall, color="#000000", linestyle="-", linewidth=1.6)
    ax_syr.plot(z_syr, -r_wall, color="#000000", linestyle="-", linewidth=1.6)
    for frac in (-0.72, -0.36, 0.0, 0.36, 0.72):
        ax_syr.plot(z_syr, frac * r_wall, color="#0072B2", linestyle="-", linewidth=1.0, alpha=0.62)
    ax_syr.annotate("", xy=(0.8, 0.0), xytext=(-3.2, 0.0), arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.4))
    ax_syr.text(-2.25, 2.55, "3 mL barrel\n" + r"$R_b=4.30$ mm", fontsize=6.2, ha="center", bbox=pill_s)
    ax_syr.text(0.0, -3.25, r"Bagley $16.7{:}1$" + "\n" + r"$C_{\mathrm{Bag}}N_1(\tau_w)$", fontsize=6.1, ha="center", bbox=pill_s)
    ax_syr.text(4.35, 1.85, "21G needle\n" + r"$R_n=0.257$ mm" + "\n" + r"$\frac{2L}{R}\tau_w$", fontsize=6.1, ha="center", bbox=pill_s)
    ax_syr.set_xlim(-4.0, 7.5)
    ax_syr.set_ylim(-4.25, 4.25)
    ax_syr.set_xlabel("Axial syringe axis [arb.]", fontsize=7.6)
    ax_syr.set_yticks([])
    ax_syr.set_title(r"(b) 21G contraction ($F_p \leq %.0f$ N)" % spec.F_max, fontsize=8.0)

    # Panel (c): C^infty-periodic J-curve gait waveforms + ISO 14243-3 Table 1 knots
    ax_wf = fig_in.add_subplot(gs_in[0, 2])
    s_wf = np.linspace(0.0, 1.0, 481)
    wf_in = evaluate_gait_waveforms(s_wf * cfg.T_cycle, cfg)
    ph_pct = s_wf * 100.0
    v_slide_wf = np.hypot(wf_in["V_AP"] - wf_in["omega_IE"] * 0.015, wf_in["omega_IE"] * 0.006)
    low_speed = v_slide_wf < 0.20 * float(np.max(v_slide_wf))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], low_speed.astype(int), [0]])))
    reversal_windows = [(float(ph_pct[a]), float(ph_pct[min(b, len(ph_pct)) - 1])) for a, b in zip(edges[0::2], edges[1::2])]
    for rev_lo, rev_hi in reversal_windows:
        ax_wf.axvspan(rev_lo, rev_hi, color="#E69F00", alpha=0.20)
    ax_wf.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0, alpha=0.6)
    ax_wf.plot(ph_pct, wf_in["F_N"] * 1.0e-3, color="#000000", linestyle="-", label=r"$F_N(t)$ [kN]")
    iso_s = np.array([pt[0] * 100.0 for pt in ISO14243_TABLE1_KNOTS])
    iso_f = np.array([pt[1] * 1.0e-3 for pt in ISO14243_TABLE1_KNOTS])
    ax_wf.scatter(iso_s, iso_f, color="#D55E00", marker="o", s=13, zorder=5, label="ISO 14243-3 Tab. 1")
    ax_wf.plot(ph_pct, wf_in["V_AP"] * 50.0, color="#0072B2", linestyle="--", label=r"$0.5\,V_{\mathrm{AP}}$ [cm/s]")
    ax_wf.plot(ph_pct, wf_in["omega_IE"], color="#009E73", linestyle="-.", label=r"$\omega_{\mathrm{IE}}(t)$ [rad/s]")
    ax_wf.set_xlim(0.0, 100.0)
    ax_wf.set_ylim(-2.75, 4.15)
    ax_wf.set_xlabel("Gait cycle [%]", fontsize=7.6)
    ax_wf.set_ylabel("Scaled gait inputs", fontsize=7.6)
    ax_wf.set_title("(c) Periodic ISO 14243-3-type gait", fontsize=8.0)
    ax_wf.grid(True)
    ax_wf.legend(loc="upper right", fontsize=5.6)

    ps.save(fig_in, FIGURES_DIR / "fig08_condyle_3d_and_iso14243_inputs")

    # -------------------------------------------------------------------------
    # Render Figure 9: 3D PDE-Adjoint orientation / aspect-ratio atlases & non-overlapping sculpted J-curve relief
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig = plt.figure(figsize=ps.figsize(1.0, 0.84))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.12])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax3d_d = fig.add_subplot(gs[1, :], projection="3d")

    x_lim_mm, y_lim_mm = 14.8, 17.8
    bg_kw = dict(
        nx_grid=17, ny_grid=21, n_time=16, cfg=cfg,
        x_max_m=x_lim_mm * 1.0e-3, y_max_m=y_lim_mm * 1.0e-3, use_3d_pde_fields=True,
    )
    atlas_bg = compute_condyle_3zone_laser_atlas(cy_params=cy, **bg_kw)
    atlas_bg_oa = compute_condyle_3zone_laser_atlas(cy_params=cy_oa, **bg_kw)
    Y_bg, X_bg = np.meshgrid(atlas_bg["y_ML_mm"], atlas_bg["x_AP_mm"], indexing="xy")

    th_b = np.linspace(0.0, 2.0 * np.pi, 240)
    a_AP_mm, a_ML_mm = 11.5, 14.5
    r_levels = np.linspace(1.0, float(atlas["r_max"]), 12)

    for ax_idx, (ax, at, bg_field, title_str) in enumerate([
        (axes[0], atlas, atlas_bg["r_star"], r"(a) 21G reference HA gel ($n = 0.36$)"),
        (axes[1], atlas_oa, atlas_bg_oa["r_star"], r"(b) OA synovial fluid ($n = 0.58$)"),
    ]):
        phi_map, r_map = at["phi_star_rad"], at["r_star"]
        cf = ax.contourf(Y_bg, X_bg, bg_field, levels=r_levels, cmap="YlGnBu", alpha=0.60)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, ticks=[1, 2, 3, 4, 5, 6])
        cb.set_label(r"Optimal aspect ratio $r^*$")

        ax.plot(a_ML_mm * np.sqrt(0.78) * np.cos(th_b), a_AP_mm * np.sqrt(0.78) * np.sin(th_b),
                color="#000000", linestyle="--", linewidth=1.1, label="Zone 3 ring")
        piv_y = cfg.y_pivot_ML * 1.0e3
        ax.plot(piv_y + 5.0 * np.cos(th_b), 5.0 * np.sin(th_b),
                color="#0072B2", linestyle=":", linewidth=1.35, label="Zone 2 pivot")
        ax.scatter([piv_y], [0.0], color="#000000", marker="x", s=32, linewidths=1.3, zorder=6)

        glyph_scale = 1.24
        for i in range(len(x_mm)):
            for j in range(len(y_mm)):
                rv = float(r_map[i, j])
                ph = float(phi_map[i, j])
                ang_plot = 90.0 - float(np.degrees(ph))
                major = glyph_scale * np.sqrt(min(rv, 5.2))
                minor = glyph_scale / np.sqrt(min(rv, 5.2))
                ax.add_patch(Ellipse(
                    xy=(float(y_mm[j]), float(x_mm[i])), width=major, height=minor, angle=ang_plot,
                    edgecolor="#111111", facecolor="none", linewidth=1.0,
                ))

        zone_box = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#999999", alpha=0.90, lw=0.6)
        ax.text(piv_y, -3.5, "Zone 2", fontsize=6.3, ha="center", va="center", bbox=zone_box, zorder=7)
        ax.text(3.6, 0.0, "Zone 1", fontsize=6.3, ha="center", va="center", bbox=zone_box, zorder=7)
        ax.text(8.8, 11.4, "Zone 3", fontsize=6.3, ha="center", va="center", bbox=zone_box, zorder=7)

        ax.set_xlabel(r"Medio-lateral $y_{\mathrm{ML}}$ [mm]")
        if ax_idx == 0:
            ax.set_ylabel(r"Antero-posterior $x_{\mathrm{AP}}$ [mm]")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(title_str)
        ax.set_aspect("equal")
        ax.set_xlim(-y_lim_mm, y_lim_mm)
        ax.set_ylim(-x_lim_mm, x_lim_mm)

    # Panel (c): 3D J-curve prosthetic condyle sculpted with constant-area (det S = 1) non-overlapping cavities
    y3 = np.linspace(-15.5, 15.5, 240)
    x3 = np.linspace(-12.5, 12.5, 200)
    Y3, X3 = np.meshgrid(y3, x3, indexing="xy")
    R_sag_3d = 1.0e3 * condyle_jcurve_radius(np.clip(-X3 / 22.0, -0.4, 1.2))
    Z3_base = 4.4 - (X3 ** 2) / (2.0 * R_sag_3d) - (Y3 ** 2) / (2.0 * 20.0)

    r_ell2_3d = (X3 / a_AP_mm) ** 2 + (Y3 / a_ML_mm) ** 2
    d_piv_3d = np.hypot(X3, Y3 - cfg.y_pivot_ML * 1.0e3)
    w_z2 = (d_piv_3d <= 5.0).astype(float)
    w_z3 = (r_ell2_3d >= 0.78).astype(float)
    w_z1 = np.clip(1.0 - w_z2 - w_z3, 0.0, 1.0)

    grid_pts = (atlas_bg["x_AP_mm"], atlas_bg["y_ML_mm"])
    itp_c2 = RegularGridInterpolator(grid_pts, np.cos(2.0 * atlas_bg["phi_star_rad"]), bounds_error=False, fill_value=None)
    itp_s2 = RegularGridInterpolator(grid_pts, np.sin(2.0 * atlas_bg["phi_star_rad"]), bounds_error=False, fill_value=None)
    itp_r = RegularGridInterpolator(grid_pts, atlas_bg["r_star"], bounds_error=False, fill_value=None)

    # Deterministic staggered candidate centers culled by mutual elliptical exclusion (zero overlap, zero moire)
    cand_pts: list[tuple[float, float]] = []
    dx_cand, dy_cand = 0.52, 0.52
    rows_x = np.arange(-11.2, 11.21, dx_cand)
    for ir_x, xv in enumerate(rows_x):
        y_off_row = 0.5 * dy_cand if (ir_x % 2 == 1) else 0.0
        for yv in np.arange(-14.1 + y_off_row, 14.11, dy_cand):
            if (xv / a_AP_mm) ** 2 + (yv / a_ML_mm) ** 2 <= 0.96:
                cand_pts.append((float(xv), float(yv)))
    # Order radially from the medial pivot so Zone-2 dimples and surrounding tracks pack cleanly
    cand_pts.sort(key=lambda pt: (pt[0] ** 2) + ((pt[1] - cfg.y_pivot_ML * 1.0e3) ** 2))
    cand_arr = np.asarray(cand_pts, dtype=float)
    c2_cand = itp_c2(cand_arr)
    s2_cand = itp_s2(cand_arr)
    phi_cand = 0.5 * np.arctan2(s2_cand, c2_cand)
    r_cand = np.clip(itp_r(cand_arr), 1.0, 5.2)

    r_area_vis = 0.72  # visual unit-area radius [mm] (a_maj * a_min = r_area_vis^2 = const, det S_{r*,phi*} = 1)
    sep_margin = 1.32
    placed: list[tuple[float, float, float, float, float, float]] = []
    for idx_c in range(len(cand_pts)):
        xc_k, yc_k = cand_pts[idx_c]
        ph_k = float(phi_cand[idx_c])
        rk = float(r_cand[idx_c])
        cp_k, sp_k = float(np.cos(ph_k)), float(np.sin(ph_k))
        amaj_k = r_area_vis * float(np.sqrt(rk))
        amin_k = r_area_vis / float(np.sqrt(rk))
        ok_place = True
        for xj, yj, cpj, spj, amj, anj in placed:
            ddx, ddy = xc_k - xj, yc_k - yj
            if ddx * ddx + ddy * ddy > ((sep_margin * (amaj_k + amj)) ** 2):
                continue
            u1 = (ddx * cp_k + ddy * sp_k) / (sep_margin * amaj_k)
            v1 = (-ddx * sp_k + ddy * cp_k) / (sep_margin * amin_k)
            if u1 * u1 + v1 * v1 < 1.0:
                ok_place = False
                break
            u2 = (ddx * cpj + ddy * spj) / (sep_margin * amj)
            v2 = (-ddx * spj + ddy * cpj) / (sep_margin * anj)
            if u2 * u2 + v2 * v2 < 1.0:
                ok_place = False
                break
        if ok_place:
            placed.append((xc_k, yc_k, cp_k, sp_k, amaj_k, amin_k))

    chi_profile = np.zeros_like(X3)
    for xk, yk, cpk, spk, amk, ank in placed:
        rad_box = 1.45 * amk
        mask_box = (np.abs(X3 - xk) <= rad_box) & (np.abs(Y3 - yk) <= rad_box)
        if not np.any(mask_box):
            continue
        dx_b = X3[mask_box] - xk
        dy_b = Y3[mask_box] - yk
        um_b = (dx_b * cpk + dy_b * spk) / amk
        un_b = (-dx_b * spk + dy_b * cpk) / ank
        rho2_b = um_b * um_b + un_b * un_b
        chi_profile[mask_box] = np.maximum(chi_profile[mask_box], np.exp(-(rho2_b ** 2.2)))
    chi_relief = -0.36 * chi_profile
    Z3_sculpt = Z3_base + chi_relief

    zone_hue = 0.18 * w_z2 + 0.55 * w_z1 + 0.86 * w_z3 - 0.35 * chi_relief
    ls_d = LightSource(azdeg=318, altdeg=46)
    rgb_sculpt = ls_d.shade(Z3_sculpt, cmap=plt.cm.YlGnBu, vert_exag=1.35, blend_mode="overlay")
    cmap_tint = plt.cm.GnBu((zone_hue - np.min(zone_hue)) / max(float(np.ptp(zone_hue)), 1e-9))
    rgb_final = np.clip(0.58 * rgb_sculpt[:, :, :3] + 0.42 * cmap_tint[:, :, :3], 0.0, 1.0)

    ax3d_d.plot_surface(
        Y3, X3, Z3_sculpt, facecolors=rgb_final,
        rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False,
    )
    y_z3 = a_ML_mm * np.sqrt(0.78) * np.cos(th_b)
    x_z3 = a_AP_mm * np.sqrt(0.78) * np.sin(th_b)
    r_z3_mm = 1.0e3 * condyle_jcurve_radius(np.clip(-x_z3 / 22.0, -0.4, 1.2))
    z_z3 = 4.45 - (x_z3 ** 2) / (2.0 * r_z3_mm) - (y_z3 ** 2) / (2.0 * 20.0)
    ax3d_d.plot(y_z3, x_z3, z_z3, color="#000000", linestyle="--", linewidth=1.25)

    y_z2 = piv_y + 5.0 * np.cos(th_b)
    x_z2 = 5.0 * np.sin(th_b)
    r_z2_mm = 1.0e3 * condyle_jcurve_radius(np.clip(-x_z2 / 22.0, -0.4, 1.2))
    z_z2 = 4.45 - (x_z2 ** 2) / (2.0 * r_z2_mm) - (y_z2 ** 2) / (2.0 * 20.0)
    ax3d_d.plot(y_z2, x_z2, z_z2, color="#0072B2", linestyle=":", linewidth=1.4)

    pill_3d = dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#666666", alpha=0.93, lw=0.7)
    ax3d_d.text2D(-0.24, 0.72, "Zone 2: pivot disc\n" + r"(mean $r^* = %.2f$)" % stats["zone2_mean_r"], transform=ax3d_d.transAxes, fontsize=6.6, ha="left", bbox=pill_3d)
    ax3d_d.text2D(0.50, 0.89, "Zone 1: inclined grooves\n" + r"(mean $r^* = %.2f$)" % stats["zone1_mean_r"], transform=ax3d_d.transAxes, fontsize=6.6, ha="center", bbox=pill_3d)
    ax3d_d.text2D(1.24, 0.72, "Zone 3: peripheral ring\n" + r"(mean $r^* = %.2f$)" % stats["zone3_mean_r"], transform=ax3d_d.transAxes, fontsize=6.6, ha="right", bbox=pill_3d)

    ax3d_d.view_init(elev=35, azim=-60)
    ax3d_d.set_xlim(-15.5, 15.5)
    ax3d_d.set_ylim(-12.5, 12.5)
    ax3d_d.set_zlim(0.0, 4.7)
    ax3d_d.set_zticks([1, 2, 3, 4])
    ax3d_d.set_box_aspect((1.55, 1.15, 0.42))
    ax3d_d.xaxis.pane.fill = False
    ax3d_d.yaxis.pane.fill = False
    ax3d_d.zaxis.pane.fill = False
    ax3d_d.tick_params(pad=0, labelsize=6.8)
    ax3d_d.set_xlabel(r"$y_{\mathrm{ML}}$ [mm]", labelpad=-2, fontsize=7.8)
    ax3d_d.set_ylabel(r"$x_{\mathrm{AP}}$ [mm]", labelpad=-2, fontsize=7.8)
    ax3d_d.set_zlabel(r"$z$ [mm]", labelpad=-4, fontsize=7.6)
    ax3d_d.set_title(r"(c) J-curve condyle relief rendered from $(\varphi^*, r^*)$ of panel (a); non-overlapping display pitch", fontsize=8.1, pad=2)

    ps.save(fig, FIGURES_DIR / "fig09_condyle_3zone_laser_atlas")

    payload = {
        "claim": "CB-06",
        "reference_gel_params": {
            "eta0": cy.eta0,
            "lambda_c": cy.lambda_c,
            "n": cy.n,
            "lambda_ve": ref_lam_ve,
            "F_piston_21G_N": float(ref_inj["F_piston_21G_N"]),
            "split_ratio_max": float(ref_split),
        },
        "unidirectional_offdiagonal_rel": unidir_offdiag_rel,
        "unidirectional_axis_deviation_deg": unidir_axis_dev_deg,
        "equivariance_rel_error": equiv_err,
        "mirror_phi_pos_GML_deg": phi_pos,
        "mirror_phi_neg_GML_deg": phi_neg,
        "mirror_antisymmetry_error_deg": mirror_err,
        "eccentricity_by_n": r_by_n,
        "atlas_reference_gel": stats,
        "atlas_oa_fluid": stats_oa,
        "atlas_prescribed_dome_ansatz": stats_ansatz,
        "pde_vs_ansatz_orientation_dev_median_deg": float(np.median(pde_vs_ansatz_dev)),
        "pde_vs_ansatz_zone2_r_diff": float(abs(stats["zone2_mean_r"] - stats_ansatz["zone2_mean_r"])),
        "atlas_r_max": float(atlas["r_max"]),
        "atlas_rmax12_zone1_mean_r": stats_r12["zone1_mean_r"],
        "atlas_rmax12_zone1_fraction_at_rmax": stats_r12["zone1_fraction_at_rmax"],
        "gel_vs_oa_orientation_dev_median_deg": float(np.median(fluid_dev)),
        "gel_vs_oa_orientation_dev_max_deg": float(np.max(fluid_dev)),
        "grid_9x11_vs_13x15_zone2_r_diff": grid_z2_r_diff,
        "grid_13x15_zone1_mean_r": stats_13["zone1_mean_r"],
        "adjoint_scale_x10_max_orientation_dev_deg": scale_dev,
        "adjoint_scale_x10_max_r_dev": scale_r_dev,
        "adjoint_rotation_median_orientation_dev_deg": adjoint_rot,
        "gait_surrogate": gait,
        "gait_low_speed_windows_percent": reversal_windows,
        "status": "PASSED",
    }
    (DATA_DIR / "cb06_structure_tensor_and_ve_shift.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(
        f"[CB-06] checks passed | equivariance err={res['equivariance_rel_error']:.2e} | "
        f"3D-PDE zone r* = {res['atlas_reference_gel']['zone1_mean_r']:.2f}/{res['atlas_reference_gel']['zone2_mean_r']:.2f}/"
        f"{res['atlas_reference_gel']['zone3_mean_r']:.2f}"
    )
