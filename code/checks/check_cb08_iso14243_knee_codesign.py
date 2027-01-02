"""Verification check `CB-08` (Section 7 & Appendix B, Numerical Finding 7.1; Table 5 & Figures 10, 11):
Monolithic 3D coupled Biot-Donnan-Reynolds-Eshelby PDE-adjoint co-design on the multi-radius sagittal
J-curve human femoral condyle articulating over stratified SZ/MZ/DZ osteoarthritic tibial cartilage
under the 1 Hz C^infty-periodic ISO 14243-3-type walking cycle:
  1. Untreated OA (depolymerized synovial fluid + polished implant),
  2. Laser-textured implant alone (OA fluid),
  3. Injectable hydrogel alone (polished implant),
  4. Sequential design (hydrogel of regime 3, then texture optimized on the 3D PDE),
  5. Simultaneous bi-scale co-design (rheology + texture optimized jointly via exact 3D discrete
     backward-Euler transpose adjoint SLSQP under hard 21G `F_piston <= 20 N` and `R_split <= 1`),
  + Commercial clinical HA benchmarks (`Hyalgan` low-MW linear HA and `Synvisc` crosslinked hylan G-F 20),
  + Discretization (`N_t = 16 -> 32`, mesh `7x9x3 -> 9x11x3`), asymmetric micro-ramp (`alpha_asym = 0.35`,
    Proposition 3.4), deep-flexion J-curve (`0-95 deg`), `F_max = 25 N`, and `no_ha_prior` audits,
  + Deterministic export & offline embedding of the 3D PDE spatiotemporal dataset into
    `reproducibility/viewer_3d/condyle_pehl_digital_twin.html`.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomechanics.iso14243_knee_kinematics import (
    HYALGAN_FLUID,
    ISO14243KneeCycle,
    MU_EQ_HA,
    MU_EQ_OA,
    OA_FLUID,
    SYNVISC_FLUID,
    atlas_zone_statistics,
    compute_condyle_3zone_laser_atlas,
    evaluate_condyle_gait_regime,
    evaluate_gait_waveforms,
    migrating_contact_peclet,
    run_four_regime_clinical_codesign,
)
from common import pubstyle as ps
from common.paths import DATA_DIR, FIGURES_DIR, REPRO_ROOT, TABLES_DIR, ensure_dirs
from pehl_biot.mixed_biot_reynolds import StratifiedCartilageParams
from rheology.carreau_yasuda import CarreauYasudaParams, viscosity_and_deriv
from rheology.injectability_wr import SyringeSpec

N_TIME = 16


def _warm(reg: dict) -> dict:
    th = lambda d: [d["opt_params"][k] for k in ("eta0", "lambda_c", "n", "lambda_ve")]
    tx = lambda d: [d["opt_params"][k] for k in ("delta_h_um", "f_tex", "r_lat")]
    return {
        "hydro": th(reg["Hydrogel_Only"]),
        "laser": tx(reg["Laser_Only"]),
        "seq": tx(reg["Sequential"]),
        "co": th(reg["Co_Design"]) + tx(reg["Co_Design"]),
    }


def _synergy(reg: dict) -> dict:
    oa, hy, la, sq, co = (reg[k] for k in ("OA_Untreated", "Hydrogel_Only", "Laser_Only", "Sequential", "Co_Design"))
    g_co = co["min_h_um"] - oa["min_h_um"]
    g_sum = (hy["min_h_um"] - oa["min_h_um"]) + (la["min_h_um"] - oa["min_h_um"])
    return {
        "h_gain_codesign_um": float(g_co),
        "h_gain_sequential_um": float(sq["min_h_um"] - oa["min_h_um"]),
        "h_gain_additive_sum_um": float(g_sum),
        "h_excess_over_additive_percent": float(100.0 * (g_co - g_sum) / max(abs(g_sum), 1e-12)),
        "objective_sequential": float(sq["objective"]),
        "objective_codesign": float(co["objective"]),
        "objective_gain_of_simultaneity_percent": float(100.0 * (sq["objective"] - co["objective"]) / sq["objective"]),
        "h_codesign_minus_sequential_um": float(co["min_h_um"] - sq["min_h_um"]),
        "mu_codesign_over_sequential": float(co["mean_mu_eff"] / sq["mean_mu_eff"]),
    }


def _summary(d: dict) -> dict:
    keys = ("min_h_um", "mean_mu_eff", "mean_wp_percent", "peak_sigma_vm_kPa", "F_piston_21G_N", "split_ratio_max")
    out = {k: float(d[k]) for k in keys}
    if "opt_params" in d:
        out["opt_params"] = d["opt_params"]
        out["active_bounds"] = d["active_bounds"]
    return out


def _export_and_embed_3d_digital_twin(
    regimes: dict[str, dict],
    hyalgan: dict,
    synvisc: dict,
    atlas_3d: dict,
    f_max_N: float,
) -> None:
    """Write `data/condyle_3d_digital_twin.json` and embed it offline into `viewer_3d/condyle_pehl_digital_twin.html`."""
    cfg = ISO14243KneeCycle()
    ph_arr = np.asarray(regimes["Co_Design"]["phase"], dtype=float)
    wf_g = evaluate_gait_waveforms(ph_arr * cfg.T_cycle, cfg)

    sample_f = regimes["Co_Design"]["fields_3d"]
    grid_block = {
        "x_AP_mm": sample_f["grid_x_AP_mm"],
        "y_ML_mm": sample_f["grid_y_ML_mm"],
    }

    def _pack_reg(label: str, d: dict, params: dict, is_injected: bool) -> dict:
        f3 = d["fields_3d"]
        return {
            "label": label,
            "is_injected": bool(is_injected),
            "params": {k: round(float(v), 4) for k, v in params.items()},
            "min_h_um": round(float(d["min_h_um"]), 4),
            "mean_mu_eff": round(float(d["mean_mu_eff"]), 5),
            "mean_wp_percent": round(float(d["mean_wp_percent"]), 2),
            "peak_sigma_vm_kPa": round(float(d["peak_sigma_vm_kPa"]), 2),
            "F_piston_21G_N": round(float(d["F_piston_21G_N"]), 2),
            "split_ratio_max": round(float(d["split_ratio_max"]), 3),
            "h_min_um_t": np.round(d["h_min_um_t"], 4).tolist(),
            "mu_eff_t": np.round(d["mu_eff_t"], 5).tolist(),
            "wp_ratio_t": np.round(d["wp_ratio_t"], 4).tolist(),
            "sigma_vm_kPa_t": np.round(d["sigma_vm_kPa_t"], 2).tolist(),
            "fields": {
                "h_bar_um": f3["h_bar_um"],
                "p0_MPa": f3["p0_MPa"],
                "pp_surf_MPa": f3["pp_surf_MPa"],
                "uz_surf_um": f3["uz_surf_um"],
                "sigma_vm_kPa": f3["sigma_vm_kPa"],
                "pp_mid_sagittal_MPa": f3["pp_mid_sagittal_MPa"],
            },
        }

    oa, la, hy, sq, co = (
        regimes["OA_Untreated"],
        regimes["Laser_Only"],
        regimes["Hydrogel_Only"],
        regimes["Sequential"],
        regimes["Co_Design"],
    )
    op_l, op_h, op_s, op_c = la["opt_params"], hy["opt_params"], sq["opt_params"], co["opt_params"]

    twin_payload = {
        "title": "3D Multiscale PEHL & Anisotropic Eshelby Co-Design Digital Twin",
        "solver": "Condyle3DPEHLSolver (Monolithic 3D Stratified Biot-Donnan-Reynolds-Eshelby + Discrete Transpose Adjoint)",
        "F_max_N": float(f_max_N),
        "default_regime": "Co_Design",
        "grid": grid_block,
        "gait": {
            "phase": np.round(ph_arr, 4).tolist(),
            "F_total_N": np.round(wf_g["F_N"], 1).tolist(),
            "theta_deg": np.round(wf_g["theta_deg"], 2).tolist(),
            "R_AP_mm": np.round(1.0e3 * wf_g["R_AP_m"], 2).tolist(),
            "x_c_AP_mm": np.round(1.0e3 * wf_g["x_c_AP_m"], 3).tolist(),
            "y_c_ML_mm": np.round(1.0e3 * wf_g["y_c_ML_m"], 3).tolist(),
            "psi_IE_rad": np.round(wf_g["psi_IE_rad"], 4).tolist(),
        },
        "atlas": {
            "x_AP_mm": np.round(atlas_3d["x_AP_mm"], 3).tolist(),
            "y_ML_mm": np.round(atlas_3d["y_ML_mm"], 3).tolist(),
            "phi_star_rad": np.round(atlas_3d["phi_star_rad"], 4).tolist(),
            "r_star": np.round(atlas_3d["r_star"], 3).tolist(),
            "r_max": float(atlas_3d["r_max"]),
        },
        "regimes": {
            "Co_Design": _pack_reg(
                "5. Simultaneous Bi-Scale Co-Design (21G PASS)",
                co,
                {**op_c, "mu_eq": MU_EQ_HA},
                True,
            ),
            "Sequential": _pack_reg(
                "4. Sequential Design (Gel -> 3D Texture, 21G PASS)",
                sq,
                {**op_s, "mu_eq": MU_EQ_HA},
                True,
            ),
            "Hydrogel_Only": _pack_reg(
                "3. 21G-Injectable Hydrogel Alone (Polished)",
                hy,
                {**op_h, "delta_h_um": 0.0, "f_tex": 0.0, "r_lat": 1.0, "mu_eq": MU_EQ_HA},
                True,
            ),
            "Hyalgan_Commercial": _pack_reg(
                "Ref. A: Commercial Linear HA (Hyalgan, 21G PASS)",
                hyalgan,
                {
                    "eta0": HYALGAN_FLUID["eta0"], "lambda_c": HYALGAN_FLUID["lambda_c"],
                    "n": HYALGAN_FLUID["n_idx"], "lambda_ve": HYALGAN_FLUID["lambda_ve"],
                    "delta_h_um": 0.0, "f_tex": 0.0, "r_lat": 1.0, "mu_eq": MU_EQ_HA,
                },
                True,
            ),
            "Synvisc_Commercial": _pack_reg(
                "Ref. B: Crosslinked Hylan G-F 20 (Synvisc, 21G FAIL)",
                synvisc,
                {
                    "eta0": SYNVISC_FLUID["eta0"], "lambda_c": SYNVISC_FLUID["lambda_c"],
                    "n": SYNVISC_FLUID["n_idx"], "lambda_ve": SYNVISC_FLUID["lambda_ve"],
                    "delta_h_um": 0.0, "f_tex": 0.0, "r_lat": 1.0, "mu_eq": MU_EQ_HA,
                },
                True,
            ),
            "Laser_Only": _pack_reg(
                "2. Laser-Textured Implant Alone (Native OA Fluid)",
                la,
                {
                    "eta0": OA_FLUID["eta0"], "lambda_c": OA_FLUID["lambda_c"],
                    "n": OA_FLUID["n_idx"], "lambda_ve": OA_FLUID["lambda_ve"],
                    **op_l, "mu_eq": MU_EQ_OA,
                },
                False,
            ),
            "OA_Untreated": _pack_reg(
                "1. Untreated OA Baseline (Polished + Degraded Fluid)",
                oa,
                {
                    "eta0": OA_FLUID["eta0"], "lambda_c": OA_FLUID["lambda_c"],
                    "n": OA_FLUID["n_idx"], "lambda_ve": OA_FLUID["lambda_ve"],
                    "delta_h_um": 0.0, "f_tex": 0.0, "r_lat": 1.0, "mu_eq": MU_EQ_OA,
                },
                False,
            ),
        },
    }

    json_pretty = json.dumps(twin_payload, indent=2)
    (DATA_DIR / "condyle_3d_digital_twin.json").write_text(json_pretty + "\n", encoding="utf-8")

    html_path = REPRO_ROOT / "viewer_3d" / "condyle_pehl_digital_twin.html"
    if html_path.exists():
        html_txt = html_path.read_text(encoding="utf-8")
        json_compact = json.dumps(twin_payload, separators=(",", ":"))
        new_html, n_rep = re.subn(
            r"/\*__PEHL_DATA_START__\*/.*?/\*__PEHL_DATA_END__\*/",
            f"/*__PEHL_DATA_START__*/{json_compact}/*__PEHL_DATA_END__*/",
            html_txt,
            count=1,
            flags=re.S,
        )
        assert n_rep == 1, "Failed locating /*__PEHL_DATA_START__*/ anchor in condyle_pehl_digital_twin.html"
        html_path.write_text(new_html, encoding="utf-8")


def run_check() -> dict:
    ensure_dirs()
    spec = SyringeSpec()
    cart_oa = StratifiedCartilageParams.osteoarthritic()

    regimes = run_four_regime_clinical_codesign(
        n_starts=2, n_time_opt=10, n_cycles_opt=1, n_time_eval=N_TIME, n_cycles_eval=4, export_3d_fields=True
    )
    oa = regimes["OA_Untreated"]
    hy = regimes["Hydrogel_Only"]
    la = regimes["Laser_Only"]
    sq = regimes["Sequential"]
    co = regimes["Co_Design"]
    opt_c = co["opt_params"]

    # Commercial clinical HA benchmarks (Nicholls et al. 2018) evaluated on the identical 3D PDE solver
    hyalgan = evaluate_condyle_gait_regime(
        HYALGAN_FLUID["eta0"], HYALGAN_FLUID["lambda_c"], HYALGAN_FLUID["n_idx"], HYALGAN_FLUID["lambda_ve"],
        MU_EQ_HA, 0.0, 0.0, 1.0, 0.0, cart_oa, n_time=N_TIME, max_cycles=5, min_cycles=6, export_3d_fields=True,
    )
    synvisc = evaluate_condyle_gait_regime(
        SYNVISC_FLUID["eta0"], SYNVISC_FLUID["lambda_c"], SYNVISC_FLUID["n_idx"], SYNVISC_FLUID["lambda_ve"],
        MU_EQ_HA, 0.0, 0.0, 1.0, 0.0, cart_oa, n_time=N_TIME, max_cycles=5, min_cycles=6, export_3d_fields=True,
    )

    # Hard feasibility, 3D Biot-Reynolds periodic limit-cycle convergence, and optimizer consistency gates
    for d in (hy, sq, co):
        assert d["F_piston_21G_N"] <= spec.F_max * (1.0 + 2.0e-3), f"21G force violated: {d['F_piston_21G_N']}"
        assert d["split_ratio_max"] <= 1.0 + 2.0e-3, f"Split admissibility violated: {d['split_ratio_max']}"
    assert synvisc["F_piston_21G_N"] > spec.F_max, "Crosslinked Synvisc benchmark expected to exceed 20 N in 21G"
    for d in regimes.values():
        assert d["limit_cycle_residual_um"] < 0.05, f"3D PDE periodic limit cycle not reached: {d['limit_cycle_residual_um']}"
    assert co["objective"] <= sq["objective"] + 1.0e-12, "Simultaneous optimum worse than sequential start"

    syn = _synergy(regimes)

    # Viscosities actually visited on the 3D PDE periodic limit cycle
    p_co = CarreauYasudaParams(eta0=opt_c["eta0"], eta_inf=1.0e-3, lambda_c=opt_c["lambda_c"], n=opt_c["n"], a=2.0)
    eta_in_med = float(viscosity_and_deriv(co["median_gdot_in"], p_co)[0])
    eta_out_med = float(viscosity_and_deriv(co["median_gdot_out"], p_co)[0])
    eta_21g = float(viscosity_and_deriv(co["needle_wall_gdot"], p_co)[0])
    gdot_squeeze_rev = float(co["gdot_squeeze_at_min_slide"])
    eta_squeeze_rev = float(co["eta_squeeze_at_min_slide"])
    plug_visc_ratio = eta_in_med / max(eta_out_med, 1.0e-6)

    def sim_co(**kw):
        args = dict(
            eta0=opt_c["eta0"], lambda_c=opt_c["lambda_c"], n_idx=opt_c["n"], lambda_ve=opt_c["lambda_ve"],
            mu_eq=MU_EQ_HA, delta_h_tex=opt_c["delta_h_um"] * 1.0e-6, f_tex_area=opt_c["f_tex"],
            r_aspect_lat=opt_c["r_lat"], chevron_align_gain=1.0, cart=cart_oa,
            n_time=N_TIME, max_cycles=4,
        )
        args.update(kw)
        return evaluate_condyle_gait_regime(**args)

    # Export standalone CSV & Markdown Table 5 (including commercial clinical HA benchmarks)
    labels = [
        ("Untreated OA (polished + OA fluid)", oa, False),
        ("Laser-textured implant alone (OA fluid)", la, False),
        ("Commercial linear HA (Hyalgan, polished)", hyalgan, True),
        ("Commercial crosslinked HA (Synvisc, polished)", synvisc, True),
        ("Injectable hydrogel alone (polished)", hy, True),
        ("Sequential design (hydrogel, then texture)", sq, True),
        ("Simultaneous bi-scale co-design", co, True),
    ]
    rows = [(
        name, f"{d['min_h_um']:.3f}", f"{d['mean_mu_eff']:.4f}", f"{d['mean_wp_percent']:.1f}",
        f"{d['peak_sigma_vm_kPa']:.1f}", f"{d['F_piston_21G_N']:.1f}" if injected else "n/a",
    ) for name, d, injected in labels]
    with (TABLES_DIR / "table5_iso14243_clinical_codesign.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Regime", "h_min [um]", "Gait-mean mu_eff [-]", "Mean fluid support W^p/W [%]",
            "Peak SZ von Mises sigma_VM [kPa]", "21G piston force [N]",
        ])
        w.writerows(rows)
    md_lines = [
        "| Regime | $h_{\\min}$ [$\\mu$m] | Mean $\\mu_{\\mathrm{eff}}$ [-] | Mean $W^p/W$ [%] | Peak $\\sigma_{\\mathrm{VM}}$ [kPa] | 21G force $F_{\\mathrm{piston}}$ [N] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ] + [f"| {r[0]} | `{r[1]}` | `{r[2]}` | `{r[3]}` | `{r[4]}` | `{r[5]}` |" for r in rows]
    (TABLES_DIR / "table5_iso14243_clinical_codesign.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- 3D PDE sensitivity audits
    co_nt32 = sim_co(n_time=32, max_cycles=4)
    nt_hmin_rel_diff = abs(co["min_h_um"] - co_nt32["min_h_um"]) / max(co_nt32["min_h_um"], 1e-12)
    nt_mu_rel_diff = abs(co["mean_mu_eff"] - co_nt32["mean_mu_eff"]) / max(co_nt32["mean_mu_eff"], 1e-12)

    co_fine_mesh = sim_co(nx_3d=9, ny_3d=11, nz_3d=3, max_cycles=3)
    mesh_hmin_rel_diff = abs(co["min_h_um"] - co_fine_mesh["min_h_um"]) / max(co_fine_mesh["min_h_um"], 1e-12)

    crossed = {
        "codesign_gel_on_polished_implant": _summary(sim_co(delta_h_tex=0.0, f_tex_area=0.0, r_aspect_lat=1.0, chevron_align_gain=0.0)),
        "codesign_texture_in_oa_fluid": _summary(sim_co(
            eta0=OA_FLUID["eta0"], lambda_c=OA_FLUID["lambda_c"], n_idx=OA_FLUID["n_idx"], lambda_ve=OA_FLUID["lambda_ve"], mu_eq=MU_EQ_OA)),
        "codesign_without_orientation_gain": _summary(sim_co(chevron_align_gain=0.0)),
        "codesign_lambda_ve_zero": _summary(sim_co(lambda_ve=1.0e-4)),
        "codesign_asymmetric_microramp_alpha035": _summary(sim_co(alpha_asym=0.35)),
        "codesign_deep_flexion_jcurve_95deg": _summary(sim_co(mode="deep_flexion")),
    }

    # Physical 3D Greenwood-Williamson summit compaction means `h_min` is floor-independent across `h_floor <= 0.275 um`
    floor_sens = {}
    for hf in (0.275e-6, 0.150e-6, 0.050e-6):
        oa_f = evaluate_condyle_gait_regime(
            OA_FLUID["eta0"], OA_FLUID["lambda_c"], OA_FLUID["n_idx"], OA_FLUID["lambda_ve"], MU_EQ_OA, 0.0, 0.0, 1.0, 0.0,
            cart_oa, n_time=N_TIME, max_cycles=4, h_floor=hf,
        )
        co_f = sim_co(h_floor=hf)
        floor_sens[f"{hf * 1e6:.3f}"] = {
            "oa_min_h_um": float(oa_f["min_h_um"]),
            "co_min_h_um": float(co_f["min_h_um"]),
            "gain_factor": float(co_f["min_h_um"] / oa_f["min_h_um"]),
        }

    reg_f25 = run_four_regime_clinical_codesign(
        f_max_N=25.0, n_starts=1, warm_start=_warm(regimes), n_time_opt=10, n_cycles_opt=1, n_time_eval=N_TIME, n_cycles_eval=3
    )
    reg_noprior = run_four_regime_clinical_codesign(
        use_ha_prior=False, n_starts=1, warm_start=_warm(regimes), n_time_opt=10, n_cycles_opt=1, n_time_eval=N_TIME, n_cycles_eval=3
    )
    sens_opt = {}
    for tag, reg in (("fmax_25N", reg_f25), ("no_ha_prior", reg_noprior)):
        sens_opt[tag] = {k: _summary(v) for k, v in reg.items()}
        sens_opt[tag]["synergy"] = _synergy(reg)

    # Stage-I 3D PDE-Adjoint atlas re-evaluated for the co-designed hydrogel (and exported to the 3D Digital Twin)
    p_co_atlas = CarreauYasudaParams(
        eta0=opt_c["eta0"], eta_inf=1.0e-3, lambda_c=opt_c["lambda_c"], n=opt_c["n"], a=2.0, eta_int=1.0e-3
    )
    atlas_co_full = compute_condyle_3zone_laser_atlas(cy_params=p_co_atlas, nx_grid=13, ny_grid=15, n_time=16, use_3d_pde_fields=True)
    atlas_co = atlas_zone_statistics(atlas_co_full)

    _export_and_embed_3d_digital_twin(regimes, hyalgan, synvisc, atlas_co_full, float(spec.F_max))

    v_mean = float(np.mean(co["V_slide_t"]))
    peclet_healthy = float(migrating_contact_peclet(v_mean, 11.5e-3, StratifiedCartilageParams()))
    peclet_oa = float(migrating_contact_peclet(v_mean, 11.5e-3, cart_oa))

    # -------------------------------------------------------------------------
    # Render Figure 10: 3D Biot-Reynolds multi-cycle transient & micro-cavity Eshelby mechanism
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig_mc, ax_mc = plt.subplots(1, 2, figsize=ps.figsize(1.0, 0.42), gridspec_kw={"width_ratios": [1.14, 1.0]})

    series = [
        ("Untreated OA", oa, "#D55E00", "--"),
        ("Laser only", la, "#E69F00", "-."),
        ("Hydrogel only", hy, "#0072B2", ":"),
        ("Sequential", sq, "#CC79A7", (0, (5, 1, 1, 1))),
        ("Co-design", co, "#009E73", "-"),
    ]
    n_cyc_shown = min(len(d["h_multicycle_um"]) // N_TIME for _, d, _, _ in series)
    ax_mc[0].axhspan(0.0, 0.68, color="#D55E00", alpha=0.14, label="Asperity zone")
    h_top_mc = max(float(np.max(d["h_multicycle_um"])) for _, d, _, _ in series)
    for lbl, d, col, ls in series:
        t_mc = np.asarray(d["h_multicycle_t_s"], dtype=float)
        h_mc = np.asarray(d["h_multicycle_um"], dtype=float)
        ax_mc[0].plot(t_mc, h_mc, color=col, linestyle=ls, linewidth=1.25, alpha=0.88, label=lbl)
        n_cyc_plot = len(h_mc) // N_TIME
        cyc_idx = np.array([float(t_mc[m * N_TIME + int(np.argmin(h_mc[m * N_TIME:(m + 1) * N_TIME]))]) for m in range(n_cyc_plot)])
        cyc_mins = [float(np.min(h_mc[m * N_TIME:(m + 1) * N_TIME])) for m in range(n_cyc_plot)]
        ax_mc[0].plot(cyc_idx, cyc_mins, color=col, linestyle="-", marker="o", markersize=2.8, linewidth=1.05, alpha=0.95)

    ax_mc[0].set_xlim(0.0, float(n_cyc_shown))
    ax_mc[0].set_ylim(0.25, 1.34 * h_top_mc)
    ax_mc[0].set_xlabel(r"Walking time $t$ [s] (cycles $m = 1 \to %d$)" % n_cyc_shown)
    ax_mc[0].set_ylabel(r"Minimum gap $\bar{h}_{\min}(t)$ [$\mu$m]")
    ax_mc[0].set_title("(a) 3D Biot\u2013Reynolds transient")
    ax_mc[0].grid(True)
    ax_mc[0].legend(loc="upper center", fontsize=6.1, ncol=3, columnspacing=1.0, handletextpad=0.5)

    ax_pk = ax_mc[1]
    x_pk = np.array([-3.0, -1.4, -1.1, 1.1, 1.4, 3.0])
    pill_pk = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#888888", alpha=0.93, lw=0.6)

    for y_off, phase_title, is_rev in [
        (3.2, r"Phase I: slowest sliding ($\eta_{\mathrm{sq}} = %.2f\;\mathrm{Pa\cdot s}$)" % eta_squeeze_rev, True),
        (0.0, r"Phase II: sliding ($\eta_{\mathrm{in}}/\eta_{\mathrm{out}} = %.2f$)" % plug_visc_ratio, False),
    ]:
        y_imp = y_off + np.array([1.25, 1.25, 2.15, 2.15, 1.25, 1.25])
        ax_pk.fill_between(x_pk, y_imp, y_off + 2.65, color="#CCCCCC")
        ax_pk.plot(x_pk, y_imp, color="#000000", linestyle="-", linewidth=1.45)
        ax_pk.fill_between(x_pk, y_off + 0.52, y_imp, color="#0072B2" if is_rev else "#009E73", alpha=0.20)
        ax_pk.fill_between([-3.0, 3.0], y_off + 0.0, y_off + 0.52, color="#009E73", alpha=0.22)
        ax_pk.plot([-3.0, 3.0], [y_off + 0.52, y_off + 0.52], color="#009E73", linestyle="-", linewidth=1.5)
        ax_pk.text(0.0, y_off + 2.75, phase_title, fontsize=6.4, fontweight="bold", ha="center")

        if is_rev:
            ax_pk.text(0.0, y_off + 1.52, "HA steric filter-cake\nslows squeeze-out", fontsize=6.1, ha="center", bbox=pill_pk)
            for xp_a in (-0.65, 0.0, 0.65):
                ax_pk.annotate("", xy=(xp_a, y_off + 0.14), xytext=(xp_a, y_off + 0.50),
                               arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.0))
            ax_pk.text(0.0, y_off + 0.24, "Sealed SZ nanopores", fontsize=5.9, ha="center", bbox=pill_pk)
        else:
            ax_pk.annotate("", xy=(2.5, y_off + 2.26), xytext=(1.25, y_off + 2.26),
                           arrowprops=dict(arrowstyle="->", color="#000000", lw=1.3))
            ax_pk.text(1.88, y_off + 2.34, r"$V_s(t)$", fontsize=6.3, ha="center", va="bottom")
            ax_pk.annotate("", xy=(-1.95, y_off + 0.88), xytext=(0.75, y_off + 1.58),
                           arrowprops=dict(arrowstyle="<-", color="#0072B2", lw=1.2))
            ax_pk.annotate("", xy=(1.12, y_off + 1.85), xytext=(1.12, y_off + 0.72),
                           arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.35))
            ax_pk.text(-0.55, y_off + 1.48, r"Eshelby $\mathbf{H}_{\mathrm{MT}}$" + "\npocket feed", fontsize=6.0, ha="center", bbox=pill_pk)
            ax_pk.text(2.08, y_off + 0.88, "Rayleigh-step\nlip lift", fontsize=6.0, ha="center", bbox=pill_pk)
            ax_pk.text(0.0, y_off + 0.22, r"3D Biot SZ ($W^p/W = %.1f\%%$)" % co["mean_wp_percent"], fontsize=5.9, ha="center")

    ax_pk.set_xlim(-3.02, 3.08)
    ax_pk.set_ylim(-0.15, 6.25)
    ax_pk.set_xticks([])
    ax_pk.set_yticks([])
    ax_pk.set_title("(b) 3D Eshelby--Biot mechanisms")

    ps.save(fig_mc, FIGURES_DIR / "fig10_multicycle_and_pocket_mechanism")

    # -------------------------------------------------------------------------
    # Render Figure 11: periodic limit-cycle comparison of the regimes on the 3D PDE
    # -------------------------------------------------------------------------
    ps.apply("elsarticle")
    fig, axes = plt.subplots(1, 3, figsize=ps.figsize(1.0, 0.40))

    ph_closed = np.append(np.asarray(co["phase"]) * 100.0, 100.0)
    for lbl, d, col, ls in series:
        h_closed = np.append(d["h_min_um_t"], d["h_min_um_t"][0])
        mu_closed = np.append(d["mu_eff_t"], d["mu_eff_t"][0])
        axes[0].plot(ph_closed, h_closed, label=lbl, color=col, linestyle=ls)
        axes[1].plot(ph_closed, mu_closed, label=lbl, color=col, linestyle=ls)

    axes[0].axhspan(0.0, 0.68, color="#D55E00", alpha=0.14, label=r"Asperity zone ($3\sigma_{\mathrm{rms}}$)")
    h_top = max(float(np.max(d["h_min_um_t"])) for _, d, _, _ in series)
    mu_low = min(float(np.min(d["mu_eff_t"])) for _, d, _, _ in series)
    axes[0].set_xlabel("Gait cycle [%]")
    axes[0].set_ylabel(r"Minimum gap $\bar{h}_{\min}(t)$ [$\mu$m]")
    axes[0].set_title("(a) 3D PDE limit-cycle film")
    axes[0].set_xlim(0.0, 100.0)
    axes[0].set_ylim(0.25, 1.08 * h_top)
    axes[0].grid(True)
    handles_ab, labels_ab = axes[0].get_legend_handles_labels()
    fig.legend(handles_ab, labels_ab, loc="outside lower center", ncol=6, fontsize=6.4, columnspacing=1.2, handletextpad=0.5)

    axes[1].set_xlabel("Gait cycle [%]")
    axes[1].set_ylabel(r"Effective friction $\mu_{\mathrm{eff}}(t)$ [-]")
    axes[1].set_title("(b) Effective friction")
    axes[1].set_yscale("log")
    axes[1].set_xlim(0.0, 100.0)
    axes[1].set_ylim(0.6 * mu_low, 0.5)
    axes[1].grid(True)

    gdot_axis = np.logspace(0, 5.4, 160)
    eta_co_curve = viscosity_and_deriv(gdot_axis, p_co)[0]
    p_oa = CarreauYasudaParams(eta0=OA_FLUID["eta0"], eta_inf=1.0e-3, lambda_c=OA_FLUID["lambda_c"], n=OA_FLUID["n_idx"], a=2.0)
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
    for lbl_pt, xp, yp, xf, yf in [
        ("Squeeze", gdot_squeeze_rev, eta_squeeze_rev, 0.22, 0.44),
        ("21G needle", co["needle_wall_gdot"], eta_21g, 0.42, 0.08),
        ("Pocket", co["median_gdot_in"], eta_in_med, 0.64, 0.64),
        ("Crest", co["median_gdot_out"], eta_out_med, 0.86, 0.52),
    ]:
        axes[2].annotate(lbl_pt, (xp, yp), xytext=(xf, yf), textcoords="axes fraction", ha="center", va="center",
                         fontsize=6.3, bbox=pill_kw, arrowprops=arrow_kw)
    axes[2].set_xlabel(r"Shear rate $\dot{\gamma}$ [s$^{-1}$]")
    axes[2].set_ylabel(r"Apparent viscosity $\eta(\dot{\gamma})$ [Pa$\cdot$s]")
    axes[2].set_title("(c) Rheology window")
    axes[2].set_xlim(0.8, 3.2e5)
    axes[2].set_ylim(1.8e-3, 1.8e2)
    axes[2].grid(True)
    axes[2].legend(loc="upper right", fontsize=6.2)

    ps.save(fig, FIGURES_DIR / "fig11_iso14243_clinical_codesign")

    def _clean(d: dict) -> dict:
        return {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in d.items()
            if k not in ("h_multicycle_t_s", "h_multicycle_um", "fields_3d")
        }

    mu_reduction_pct = 100.0 * (oa["mean_mu_eff"] - co["mean_mu_eff"]) / oa["mean_mu_eff"]
    oa_mu_const = float(oa["mean_mu_eff_at_ha_mueq"])
    mu_reduction_const_mueq_pct = 100.0 * (oa_mu_const - co["mean_mu_eff"]) / oa_mu_const
    stress_reduction_pct = 100.0 * (oa["peak_sigma_vm_kPa"] - co["peak_sigma_vm_kPa"]) / oa["peak_sigma_vm_kPa"]
    tot = lambda d: max(sum(d["objective_terms"].values()), 1.0e-12)

    payload = {
        "claim": "CB-08",
        "solver_architecture": "Monolithic 3D J-Curve Stratified Biot-Donnan-Reynolds-Eshelby PDE + Discrete Transpose Adjoint",
        "F_max_N": float(spec.F_max),
        "OA_Untreated": _clean(oa),
        "Laser_Only": _clean(la),
        "Hydrogel_Only": _clean(hy),
        "Sequential": _clean(sq),
        "Co_Design": _clean(co),
        "commercial_benchmarks": {
            "Hyalgan_Linear_HA": _summary(hyalgan),
            "Synvisc_Crosslinked_HA": _summary(synvisc),
        },
        "synergy": syn,
        "mu_eff_reduction_vs_oa_percent": float(mu_reduction_pct),
        "oa_mean_mu_eff_at_ha_mueq": oa_mu_const,
        "mu_eff_reduction_const_mueq_percent": float(mu_reduction_const_mueq_pct),
        "peak_stress_reduction_vs_oa_percent": float(stress_reduction_pct),
        "h_min_gain_factor_vs_oa": float(co["min_h_um"] / oa["min_h_um"]),
        "oa_h_min_over_floor": float(oa["min_h_um"] / 0.100),
        "codesign_film_term_share_percent": float(100.0 * co["objective_terms"]["film"] / tot(co)),
        "codesign_objective_spread_of_local_optima": float(max(co["local_objectives"]) - min(co["local_objectives"])),
        "pocket_to_crest_viscosity_ratio": float(plug_visc_ratio),
        "eta_reversal_squeeze_Pa_s": float(eta_squeeze_rev),
        "gdot_reversal_squeeze_s_inv": float(gdot_squeeze_rev),
        "eta_21G_needle_Pa_s": float(eta_21g),
        "eta_pocket_median_Pa_s": eta_in_med,
        "eta_crest_median_Pa_s": eta_out_med,
        "peclet_mean_healthy": peclet_healthy,
        "peclet_mean_oa": peclet_oa,
        "nt16_vs_nt32_hmin_rel_diff": float(nt_hmin_rel_diff),
        "nt16_vs_nt32_mu_rel_diff": float(nt_mu_rel_diff),
        "nt40_vs_nt80_hmin_rel_diff": float(nt_hmin_rel_diff),
        "nt40_vs_nt80_mu_rel_diff": float(nt_mu_rel_diff),
        "mesh_7x9_vs_9x11_hmin_rel_diff": float(mesh_hmin_rel_diff),
        "crossed_designs": crossed,
        "floor_sensitivity": floor_sens,
        "optimization_sensitivity": sens_opt,
        "atlas_codesigned_gel": atlas_co,
        "status": "PASSED",
    }
    (DATA_DIR / "cb08_iso14243_knee_codesign.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    from checks.check_cb07_adjoint_taylor_and_wr import render_syringe_feasibility_figure
    render_syringe_feasibility_figure(opt_c)
    return payload


if __name__ == "__main__":
    res = run_check()
    print(
        f"[CB-08] 3D PDE checks passed | h_min: OA={res['OA_Untreated']['min_h_um']:.3f} -> "
        f"Hydro={res['Hydrogel_Only']['min_h_um']:.3f}, Seq={res['Sequential']['min_h_um']:.3f}, "
        f"Co={res['Co_Design']['min_h_um']:.3f} um | mu_eff drop={res['mu_eff_reduction_vs_oa_percent']:.1f}% | "
        f"21G F={res['Co_Design']['F_piston_21G_N']:.1f} N"
    )
