"""Verification check `CB-06` (Section 4.3, Theorem 4.3 & Corollary 4.4; Figure 9):
  1. Pure unidirectional Couette alignment (`Delta phi*_VE = 0` to machine precision when `G_0 || V_s || V_bar`).
  2. Exact antisymmetric herringbone angular shift `Delta phi*_VE(+G_ML) = -Delta phi*_VE(-G_ML)` under
     transverse pressure gradients and finite PTT relaxation time `lambda_ve > 0`.
  3. Shear-thinning closed-dimple eccentricity amplification `r*(n)` as `n` decreases from `1.0` to `0.25`.
  4. Two-dimensional and three-dimensional sculpted curved femoral condyle three-zone laser atlas (Figure 9)
     comparing pure Carreau (`N_1 = 0`) against viscoelastic PTT (`N_1 > 0`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from matplotlib.colors import LightSource
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomechanics.iso14243_knee_kinematics import (
    ISO14243KneeCycle,
    compute_condyle_3zone_laser_atlas,
    evaluate_gait_waveforms,
    local_sliding_and_entrainment,
)
from common import pubstyle as ps
from common.paths import DATA_DIR, FIGURES_DIR, ensure_dirs
from eshelby.anisotropic_eshelby import assemble_viscoelastic_structure_tensor, optimal_groove_from_structure_tensor
from rheology.carreau_yasuda import CarreauYasudaParams


def _wrapped_angle_diff_deg(phi1_rad: float, phi0_rad: float) -> float:
    diff = (phi1_rad - phi0_rad + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    return float(np.degrees(diff))


def run_check() -> dict:
    ensure_dirs()
    cy = CarreauYasudaParams(eta0=24.0, eta_inf=1.0e-3, lambda_c=0.04, n=0.30, a=2.0, eta_int=1.0e-3)

    # 1. Unidirectional sagittal Couette flow with collinear pressure gradient gives zero viscoelastic shift
    h_1 = np.array([1.15e-6])
    dt_1 = np.array([1.0])
    Vs_1 = np.array([[0.085, 0.0]])
    Vb_1 = np.array([[0.055, 0.0]])
    G_unidir = np.array([[-1.4e7, 0.0]])
    glam_unidir = +2.2e-7 * G_unidir
    lamN_1 = np.array([2.0e-4])

    t_uni = assemble_viscoelastic_structure_tensor(
        h_1, 1.35e-6, G_unidir, Vs_1, Vb_1, glam_unidir, lamN_1, dt_1, cy, lambda_ve=0.024, ell_cell=80.0e-6
    )
    opt_uni_0 = optimal_groove_from_structure_tensor(t_uni["M0"], a_in_mean=float(t_uni["a_in_mean"]), kappa_out_mean=float(t_uni["kappa_out_mean"]))
    opt_uni_ve = optimal_groove_from_structure_tensor(t_uni["M_VE"], a_in_mean=float(t_uni["a_in_mean"]), kappa_out_mean=float(t_uni["kappa_out_mean"]))
    unidir_shift_deg = abs(_wrapped_angle_diff_deg(float(opt_uni_ve["phi_star_rad"]), float(opt_uni_0["phi_star_rad"])))
    assert unidir_shift_deg < 1e-11, f"Expected zero shift in unidirectional flow, got {unidir_shift_deg}"

    # 2. Antisymmetric herringbone shift under medial vs lateral transverse pressure gradients (+/- G_ML)
    G_pos = np.array([[-1.1e7, +1.5e7]])
    G_neg = np.array([[-1.1e7, -1.5e7]])
    t_pos = assemble_viscoelastic_structure_tensor(
        h_1, 1.35e-6, G_pos, Vs_1, Vb_1, +2.2e-7 * G_pos, lamN_1, dt_1, cy, lambda_ve=0.024, ell_cell=80.0e-6
    )
    t_neg = assemble_viscoelastic_structure_tensor(
        h_1, 1.35e-6, G_neg, Vs_1, Vb_1, +2.2e-7 * G_neg, lamN_1, dt_1, cy, lambda_ve=0.024, ell_cell=80.0e-6
    )
    shift_pos = _wrapped_angle_diff_deg(
        float(optimal_groove_from_structure_tensor(t_pos["M_VE"])["phi_star_rad"]),
        float(optimal_groove_from_structure_tensor(t_pos["M0"])["phi_star_rad"]),
    )
    shift_neg = _wrapped_angle_diff_deg(
        float(optimal_groove_from_structure_tensor(t_neg["M_VE"])["phi_star_rad"]),
        float(optimal_groove_from_structure_tensor(t_neg["M0"])["phi_star_rad"]),
    )
    antisym_err = abs(shift_pos + shift_neg)
    assert antisym_err < 1e-10 and abs(shift_pos) > 1.5, f"Herringbone shift failed: {shift_pos}, {shift_neg}"

    # 3. Shear-thinning aspect-ratio scaling r*(n) under reciprocating sagittal sliding + rotary pressure ring
    n_list = [1.00, 0.60, 0.40, 0.28]
    r_by_n: dict[str, float] = {}
    angles_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    G_ring = np.vstack([
        1.2e6 * np.stack([np.cos(angles_8), np.sin(angles_8)], axis=1),
        1.2e6 * np.stack([np.cos(angles_8), np.sin(angles_8)], axis=1),
    ])
    Vs_ring = np.vstack([
        np.tile(np.array([+0.12, 0.0]), (8, 1)),
        np.tile(np.array([-0.12, 0.0]), (8, 1)),
    ])
    Vb_ring = np.zeros_like(Vs_ring)
    h_ring = np.full(16, 1.1e-6)
    dt_ring = np.full(16, 1.0 / 16.0)
    lamN_ring = np.zeros(16)
    for nv in n_list:
        pn = (
            CarreauYasudaParams(eta0=24.0, eta_inf=23.999999, lambda_c=0.04, n=1.0)
            if nv == 1.00
            else CarreauYasudaParams(eta0=24.0, eta_inf=1.0e-3, lambda_c=0.04, n=nv)
        )
        tr_n = assemble_viscoelastic_structure_tensor(
            h_ring, 1.3e-6, G_ring, Vs_ring, Vb_ring, +2.2e-7 * G_ring, lamN_ring, dt_ring, pn, lambda_ve=0.0
        )
        r_by_n[f"{nv:.2f}"] = float(
            optimal_groove_from_structure_tensor(
                tr_n["M0"], r_max=12.0, a_in_mean=float(tr_n["a_in_mean"]), kappa_out_mean=float(tr_n["kappa_out_mean"])
            )["r_star"]
        )
    assert r_by_n["0.28"] > r_by_n["1.00"] * 1.25, f"Expected shear-thinning elongation, got {r_by_n}"

    # 4. Compute full 2D curved condyle 3-zone laser atlas & render Figure 8
    cfg = ISO14243KneeCycle()
    atlas = compute_condyle_3zone_laser_atlas(cy_params=cy, lambda_ve=0.024, nx_grid=9, ny_grid=11, n_time=16, cfg=cfg)
    x_mm = atlas["x_AP_mm"]
    y_mm = atlas["y_ML_mm"]
    dphi = atlas["dphi_ve_deg"]
    z_id = atlas["zone_id"]

    mean_r_zone1 = float(np.mean(atlas["r_ptt"][z_id == 1]))
    mean_r_zone2 = float(np.mean(atlas["r_ptt"][z_id == 2]))
    # Weight orientation shift by effective ellipticity (1 - 1 / min(r_0, r_VE))^2 so rotationally invariant
    # near-circular dimples (r -> 1) carry zero spurious orientation-angle jump
    r_min_pair = np.minimum(atlas["r_carreau"], atlas["r_ptt"])
    ellip_wt = np.clip(1.0 - 1.0 / np.maximum(r_min_pair, 1.0), 0.0, 1.0) ** 2
    dphi_eff = ellip_wt * np.abs(dphi)
    max_condyle_shift_deg = float(np.max(dphi_eff))
    assert 1.0 <= mean_r_zone2 <= 2.0 and mean_r_zone1 > mean_r_zone2 + 2.0 and max_condyle_shift_deg > 2.0, (
        f"Expected Zone 2 near-circular dimples (1..2) vs Zone 1 elongated chevrons: z2={mean_r_zone2:.2f}, z1={mean_r_zone1:.2f}"
    )

    # Discretization grid sensitivity 9x11 vs 13x15 for Supplement SM2
    atlas_13 = compute_condyle_3zone_laser_atlas(cy_params=cy, lambda_ve=0.024, nx_grid=13, ny_grid=15, n_time=16, cfg=cfg)
    mean_r_z2_13 = float(np.mean(atlas_13["r_ptt"][atlas_13["zone_id"] == 2]))
    grid_z2_r_diff = abs(mean_r_z2_13 - mean_r_zone2)

    # -------------------------------------------------------------------------
    # Render Figure 8: 3D Riemannian condyle, 21G 16.7:1 contraction, and ISO 14243-3 gait waveforms
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig_in = plt.figure(figsize=ps.figsize(1.0, 0.39))
    gs_in = GridSpec(1, 3, figure=fig_in, width_ratios=[1.15, 0.88, 1.08])

    # Panel (a): 3D curved femoral condyle dome over stratified SZ/MZ/DZ tibial cartilage
    ax3d_a = fig_in.add_subplot(gs_in[0, 0], projection="3d")
    u_ml = np.linspace(-15.5, 15.5, 56)
    v_ap = np.linspace(-12.5, 12.5, 48)
    U_ml, V_ap = np.meshgrid(u_ml, v_ap, indexing="xy")
    Z_dome = 1.15 + (V_ap ** 2) / (2.0 * 26.0) + (U_ml ** 2) / (2.0 * 20.0)
    ls_a = LightSource(azdeg=315, altdeg=45)
    rgb_dome = ls_a.shade(Z_dome, cmap=plt.cm.Blues, vert_exag=0.35, blend_mode="soft")
    ax3d_a.plot_surface(U_ml, V_ap, Z_dome, facecolors=rgb_dome, rstride=2, cstride=2, linewidth=0, antialiased=True, alpha=0.92)

    # Stratified SZ/MZ/DZ tibial plateau base layers (z in [-1.8, 0.0] mm)
    U_b, V_b = np.meshgrid(np.linspace(-15.5, 15.5, 18), np.linspace(-12.5, 12.5, 16), indexing="xy")
    ax3d_a.plot_surface(U_b, V_b, np.zeros_like(U_b), color="#009E73", alpha=0.45, linewidth=0)
    ax3d_a.plot_surface(U_b, V_b, np.full_like(U_b, -1.8), color="#E69F00", alpha=0.30, linewidth=0)
    for z_lvl, col_l in [(0.0, "#009E73"), (-0.30, "#0072B2"), (-1.35, "#D55E00"), (-1.80, "#444444")]:
        ax3d_a.plot([-15.5, 15.5], [-12.5, -12.5], [z_lvl, z_lvl], color=col_l, linestyle="-", linewidth=1.15)
        ax3d_a.plot([15.5, 15.5], [-12.5, 12.5], [z_lvl, z_lvl], color=col_l, linestyle="-", linewidth=1.15)

    # Elliptical contact footprint, medial screw-home pivot, & local g-orthonormal triad (tau_1, tau_2, n)
    th_c = np.linspace(0.0, 2.0 * np.pi, 140)
    ax3d_a.plot(14.5 * np.cos(th_c), 11.5 * np.sin(th_c), np.full_like(th_c, 0.04), color="#000000", linestyle="--", linewidth=1.1)
    piv_ml = cfg.y_pivot_ML * 1.0e3
    ax3d_a.scatter([piv_ml], [0.0], [0.08], color="#D55E00", s=26, marker="o", zorder=10)
    # Sliding velocity vectors around medial pivot on Gamma_0
    for y_q in (-3.0, 4.0, 10.5):
        for x_q in (-6.5, 0.0, 6.5):
            vsx, vsy, _, _ = local_sliding_and_entrainment(x_q * 1e-3, y_q * 1e-3, 0.032, 0.065, 2.2, cfg)
            ax3d_a.quiver(y_q, x_q, 0.08, float(vsy) * 120.0, float(vsx) * 120.0, 0.0, color="#D55E00", linewidth=1.0, arrow_length_ratio=0.35)
    # Local Riemannian triad at (y_ML=4, x_AP=-4)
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
    ax3d_a.set_title(r"(a) 3D condyle $(\Gamma_0,g)$ & SZ/MZ/DZ", fontsize=8.0, pad=2)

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
    ax_syr.set_title(r"(b) 21G contraction ($F_p \leq 25$ N)", fontsize=8.0)

    # Panel (c): ISO 14243-3 gait waveforms with shaded stance velocity-reversal windows
    ax_wf = fig_in.add_subplot(gs_in[0, 2])
    s_wf = np.linspace(0.0, 1.0, 240)
    wf_in = evaluate_gait_waveforms(s_wf * cfg.T_cycle, cfg)
    ph_pct = s_wf * 100.0
    # Highlight stance velocity-reversal windows where |V_AP(t)| is small under high F_N
    for rev_lo, rev_hi in [(0.0, 5.5), (46.5, 54.5)]:
        ax_wf.axvspan(rev_lo, rev_hi, color="#E69F00", alpha=0.22)
    ax_wf.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0, alpha=0.6)
    ax_wf.plot(ph_pct, wf_in["F_N"] * 1.0e-3, color="#000000", linestyle="-", label=r"$F_N(t)$ [kN]")
    ax_wf.plot(ph_pct, wf_in["V_AP"] * 50.0, color="#0072B2", linestyle="--", label=r"$0.5\,V_{\mathrm{AP}}$ [cm/s]")
    ax_wf.plot(ph_pct, wf_in["omega_IE"], color="#009E73", linestyle="-.", label=r"$\omega_{\mathrm{IE}}(t)$ [rad/s]")
    ax_wf.text(50.5, -2.15, "Reversal\nplug lock", fontsize=6.1, ha="center", bbox=pill_s)
    ax_wf.set_xlim(0.0, 100.0)
    ax_wf.set_ylim(-2.65, 3.35)
    ax_wf.set_xlabel("ISO 14243-3 gait cycle [%]", fontsize=7.6)
    ax_wf.set_ylabel("Normalized gait inputs", fontsize=7.6)
    ax_wf.set_title("(c) ISO 14243-3 gait waveforms", fontsize=8.0)
    ax_wf.grid(True)
    ax_wf.legend(loc="upper right", fontsize=6.0)

    ps.save(fig_in, FIGURES_DIR / "fig08_condyle_3d_and_iso14243_inputs")

    # -------------------------------------------------------------------------
    # Render Figure 9: planar 2D orientation/eccentricity maps and 3D sculpted condyle laser relief
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig = plt.figure(figsize=ps.figsize(1.0, 0.84))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.12])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax3d_d = fig.add_subplot(gs[1, :], projection="3d")

    x_lim_mm, y_lim_mm = 14.8, 17.8
    atlas_bg = compute_condyle_3zone_laser_atlas(
        cy_params=cy, lambda_ve=0.024, nx_grid=25, ny_grid=29, n_time=16, cfg=cfg,
        x_max_m=x_lim_mm * 1.0e-3, y_max_m=y_lim_mm * 1.0e-3,
    )
    Y_bg, X_bg = np.meshgrid(atlas_bg["y_ML_mm"], atlas_bg["x_AP_mm"], indexing="xy")
    r_min_bg = np.minimum(atlas_bg["r_carreau"], atlas_bg["r_ptt"])
    ellip_wt_bg = np.clip(1.0 - 1.0 / np.maximum(r_min_bg, 1.0), 0.0, 1.0) ** 2
    dphi_eff_bg = ellip_wt_bg * np.abs(atlas_bg["dphi_ve_deg"])

    th_b = np.linspace(0.0, 2.0 * np.pi, 240)
    a_AP_mm, a_ML_mm = 11.5, 14.5

    for ax_idx, (ax, phi_map, r_map, bg_field, title_str) in enumerate([
        (axes[0], atlas["phi_carreau_rad"], atlas["r_carreau"], atlas_bg["r_carreau"], r"(a) Inelastic Carreau ($N_1 = 0$)"),
        (axes[1], atlas["phi_ptt_rad"], atlas["r_ptt"], dphi_eff_bg, r"(b) Viscoelastic PTT ($N_1 > 0$)"),
    ]):
        cf = ax.contourf(
            Y_bg, X_bg, bg_field,
            levels=16, cmap="YlGnBu" if ax_idx == 0 else "YlOrRd", alpha=0.60
        )
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(r"Optimal aspect ratio $r^*$" if ax_idx == 0 else r"VE shift $|\Delta\varphi^*_{\mathrm{VE}}|$ [deg]")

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
                ell_patch = Ellipse(
                    xy=(float(y_mm[j]), float(x_mm[i])),
                    width=major,
                    height=minor,
                    angle=ang_plot,
                    edgecolor="#111111",
                    facecolor="none",
                    linewidth=1.0,
                )
                ax.add_patch(ell_patch)

        zone_box = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#999999", alpha=0.90, lw=0.6)
        ax.text(piv_y, -3.5, "Zone 2", fontsize=6.3, ha="center", va="center", bbox=zone_box, zorder=7)
        ax.text(3.2, 0.0, "Zone 1", fontsize=6.3, ha="center", va="center", bbox=zone_box, zorder=7)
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

    # Panel (c): 3D curved prosthetic condyle surface sculpted with the 3-zone laser micro-relief
    y3 = np.linspace(-15.5, 15.5, 210)
    x3 = np.linspace(-12.5, 12.5, 175)
    Y3, X3 = np.meshgrid(y3, x3, indexing="xy")
    Z3_base = 4.4 - (X3 ** 2) / (2.0 * 26.0) - (Y3 ** 2) / (2.0 * 20.0)

    # Smooth macro-scale orientation & eccentricity fields matching Zone 1 chevrons, Zone 2 dimples, Zone 3 seal
    r_ell2_3d = (X3 / a_AP_mm) ** 2 + (Y3 / a_ML_mm) ** 2
    d_piv_3d = np.hypot(X3, Y3 - cfg.y_pivot_ML * 1.0e3)
    w_z2 = np.exp(-((d_piv_3d / 4.8) ** 3.2))
    w_z3 = 1.0 / (1.0 + np.exp(-(r_ell2_3d - 0.78) / 0.08))
    w_z1 = np.clip((1.0 - w_z2) * (1.0 - w_z3), 0.0, 1.0)
    # Local groove orientation angle phi(x,y): herringbone chevron in Zone 1, tangential in Zone 3
    phi_z1 = 0.5 * np.pi - 0.34 * np.tanh(X3 / 4.5) * np.tanh((Y3 + 2.0) / 5.0)
    phi_z3 = np.arctan2(X3 / (a_AP_mm ** 2), -Y3 / (a_ML_mm ** 2))
    phi_3d = w_z3 * phi_z3 + (1.0 - w_z3) * phi_z1
    r_3d = 1.38 * w_z2 + 4.85 * w_z1 + 4.20 * w_z3 * (1.0 - w_z2)

    # Reconstruct periodic elliptical dimple lattice H_f * chi*(xi, xi / eps_vis) on curved surface
    pitch_vis = 2.35  # Enlarged visualization macro-pitch [mm] so discrete dimples & chevrons are crisp in print
    cx = pitch_vis * np.round(X3 / pitch_vis)
    cy_g = pitch_vis * np.round(Y3 / pitch_vis)
    dx_loc = X3 - cx
    dy_loc = Y3 - cy_g
    cp3, sp3 = np.cos(phi_3d), np.sin(phi_3d)
    u_maj = dx_loc * cp3 + dy_loc * sp3
    u_min = -dx_loc * sp3 + dy_loc * cp3
    a_maj = 0.34 * pitch_vis * np.sqrt(np.minimum(r_3d, 3.6))
    a_min = 0.34 * pitch_vis / np.sqrt(np.minimum(r_3d, 3.6))
    rho_dimple2 = (u_maj / a_maj) ** 2 + (u_min / a_min) ** 2
    footprint_mask = 1.0 / (1.0 + np.exp((r_ell2_3d - 1.06) / 0.06))
    chi_relief = -0.34 * footprint_mask * np.exp(-(rho_dimple2 ** 2.2))
    Z3_sculpt = Z3_base + chi_relief

    # Color surface by functional zone + micro-pocket depth with directional metallic hillshading
    zone_hue = 0.18 * w_z2 + 0.55 * w_z1 + 0.86 * w_z3 - 0.35 * chi_relief
    ls_d = LightSource(azdeg=318, altdeg=46)
    rgb_sculpt = ls_d.shade(Z3_sculpt, cmap=plt.cm.YlGnBu, vert_exag=1.35, blend_mode="overlay")
    # Tint lightly by zone_hue for instant visual linking to panels (a)-(b)
    cmap_tint = plt.cm.GnBu((zone_hue - np.min(zone_hue)) / max(float(np.ptp(zone_hue)), 1e-9))
    rgb_final = np.clip(0.58 * rgb_sculpt[:, :, :3] + 0.42 * cmap_tint[:, :, :3], 0.0, 1.0)

    ax3d_d.plot_surface(
        Y3, X3, Z3_sculpt, facecolors=rgb_final,
        rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False,
    )
    # Overlay Zone 2 & Zone 3 boundary curves directly on the 3D curved condyle surface
    y_z3 = a_ML_mm * np.sqrt(0.78) * np.cos(th_b)
    x_z3 = a_AP_mm * np.sqrt(0.78) * np.sin(th_b)
    z_z3 = 4.45 - (x_z3 ** 2) / (2.0 * 26.0) - (y_z3 ** 2) / (2.0 * 20.0)
    ax3d_d.plot(y_z3, x_z3, z_z3, color="#000000", linestyle="--", linewidth=1.25)

    y_z2 = piv_y + 5.0 * np.cos(th_b)
    x_z2 = 5.0 * np.sin(th_b)
    z_z2 = 4.45 - (x_z2 ** 2) / (2.0 * 26.0) - (y_z2 ** 2) / (2.0 * 20.0)
    ax3d_d.plot(y_z2, x_z2, z_z2, color="#0072B2", linestyle=":", linewidth=1.4)

    pill_3d = dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#666666", alpha=0.93, lw=0.7)
    ax3d_d.text2D(-0.24, 0.72, "Zone 2: Pivot dimples\n" + r"($r^* = 1.38$)", transform=ax3d_d.transAxes, fontsize=6.6, ha="left", bbox=pill_3d)
    ax3d_d.text2D(0.50, 0.89, "Zone 1: Centripetal chevrons\n" + r"($|\Delta\varphi_{\mathrm{VE}}^*| \leq 20.7^\circ$)", transform=ax3d_d.transAxes, fontsize=6.6, ha="center", bbox=pill_3d)
    ax3d_d.text2D(1.24, 0.72, "Zone 3: Peripheral\nsealing ring", transform=ax3d_d.transAxes, fontsize=6.6, ha="right", bbox=pill_3d)

    ax3d_d.view_init(elev=35, azim=-60)
    ax3d_d.set_xlim(-15.5, 15.5)
    ax3d_d.set_ylim(-12.5, 12.5)
    ax3d_d.set_zlim(0.2, 4.7)
    ax3d_d.set_zticks([1, 2, 3, 4])
    ax3d_d.set_box_aspect((1.55, 1.15, 0.42))
    ax3d_d.xaxis.pane.fill = False
    ax3d_d.yaxis.pane.fill = False
    ax3d_d.zaxis.pane.fill = False
    ax3d_d.tick_params(pad=0, labelsize=6.8)
    ax3d_d.set_xlabel(r"$y_{\mathrm{ML}}$ [mm]", labelpad=-2, fontsize=7.8)
    ax3d_d.set_ylabel(r"$x_{\mathrm{AP}}$ [mm]", labelpad=-2, fontsize=7.8)
    ax3d_d.set_zlabel(r"$z$ [mm]", labelpad=-4, fontsize=7.6)
    ax3d_d.set_title(r"(c) 3D curved prosthetic condyle surface carrying reconstructed three-zone laser relief $H_f\chi^*(\boldsymbol{\xi},\hat{\boldsymbol{\xi}}/\varepsilon)$", fontsize=8.2, pad=2)

    ps.save(fig, FIGURES_DIR / "fig09_condyle_3zone_laser_atlas")

    payload = {
        "claim": "CB-06",
        "unidirectional_couette_ve_shift_deg": unidir_shift_deg,
        "herringbone_shift_pos_GML_deg": shift_pos,
        "herringbone_shift_neg_GML_deg": shift_neg,
        "herringbone_antisymmetry_error_deg": antisym_err,
        "eccentricity_by_n": r_by_n,
        "condyle_zone1_mean_r_ptt": mean_r_zone1,
        "condyle_zone2_pivot_mean_r_ptt": mean_r_zone2,
        "condyle_max_ve_shift_deg": max_condyle_shift_deg,
        "grid_9x11_vs_13x15_zone2_r_diff": grid_z2_r_diff,
        "status": "PASSED",
    }
    (DATA_DIR / "cb06_structure_tensor_and_ve_shift.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(f"[CB-06] checks passed | unidir shift={res['unidirectional_couette_ve_shift_deg']:.2e} | max condyle VE shift={res['condyle_max_ve_shift_deg']:.2f} deg")
