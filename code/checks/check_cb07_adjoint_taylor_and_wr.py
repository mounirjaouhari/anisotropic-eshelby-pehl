"""Verification check `CB-07` (Section 5.2, Proposition 5.1 & Eq. 41; Figure 7 & Figure SM1):
  1. Second-order `O(s^2)` directional Taylor-remainder convergence of the monolithic backward-Euler
     coupled stratified osmotic Biot-Reynolds discrete transpose adjoint `(J_fwd^n)^T Lambda^n`:
     - wrt 4D rheological hydrogel parameters `theta = (eta_0, lambda_c, n, lambda_ve)` (at fixed `mu_eq`), and
     - wrt periodic micro-cell laser texture profile modes `chi_modes`.
  2. Second-order `O(s^2)` Taylor convergence of the algebraic Weissenberg-Rabinowitsch-Bagley
     21G syringe injectability constraint `G_inj(theta) <= 0` and optimal-slice 21G feasibility map.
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
from pehl_biot.coupled_pehl_solver import CoupledStripPEHLSolver
from pehl_biot.mixed_biot_reynolds import StratifiedCartilageParams
from rheology.carreau_yasuda import CarreauYasudaParams
from rheology.injectability_wr import SyringeSpec, evaluate_injectability_constraint


def run_check() -> dict:
    ensure_dirs()

    # 1. Full time-stepping coupled Biot-Reynolds discrete transpose adjoint Taylor test
    cart = StratifiedCartilageParams()
    solver = CoupledStripPEHLSolver(cart, Nx=13, Nz=5, enable_sz_tension_stiffening=True, exudation_sign=-1.0)
    N_t = 6
    dt = 0.04
    t_steps = (np.arange(N_t) + 1) * dt
    F_N_steps = 750.0 + 350.0 * np.sin(np.pi * t_steps / (N_t * dt))
    Vs_steps = 0.065 * np.cos(0.8 * np.pi * t_steps / (N_t * dt))
    Vbar_steps = 0.045 * np.ones(N_t)

    theta0 = np.array([22.0, 0.045, 0.34, 0.020], dtype=float)
    chi0 = np.array([-0.32, 0.42, 0.22, -0.32], dtype=float)

    adj = solver.evaluate_cost_and_adjoint_gradients(dt, F_N_steps, Vs_steps, Vbar_steps, theta0, chi0)
    J0 = float(adj["J_total"])
    g_theta = np.asarray(adj["grad_theta"], dtype=float)
    g_chi = np.asarray(adj["grad_chi"], dtype=float)

    d_theta = np.array([2.5, -0.006, 0.035, 0.003], dtype=float)
    d_chi = np.array([0.08, -0.11, 0.06, -0.03], dtype=float)

    steps = [1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3]
    rem_theta: list[float] = []
    rem_chi: list[float] = []

    for s in steps:
        th_s = theta0 + s * d_theta
        tr_th = solver.solve_trajectory(dt, F_N_steps, Vs_steps, Vbar_steps, th_s, chi0)
        J_th = sum(
            dt * float(solver.step_cost(tr_th["Y_hist"][n], float(F_N_steps[n]), float(Vs_steps[n]), float(Vbar_steps[n]), th_s, chi0))
            for n in range(N_t)
        )
        rem_theta.append(abs(J_th - J0 - s * float(np.dot(g_theta, d_theta))))

        ch_s = chi0 + s * d_chi
        tr_ch = solver.solve_trajectory(dt, F_N_steps, Vs_steps, Vbar_steps, theta0, ch_s)
        J_ch = sum(
            dt * float(solver.step_cost(tr_ch["Y_hist"][n], float(F_N_steps[n]), float(Vs_steps[n]), float(Vbar_steps[n]), theta0, ch_s))
            for n in range(N_t)
        )
        rem_chi.append(abs(J_ch - J0 - s * float(np.dot(g_chi, d_chi))))

    # Fit log-log slope over the asymptotic steps
    slope_theta = float(np.polyfit(np.log10(steps[1:]), np.log10(rem_theta[1:]), 1)[0])
    slope_chi = float(np.polyfit(np.log10(steps[1:]), np.log10(rem_chi[1:]), 1)[0])
    assert abs(slope_theta - 2.0) < 0.04 and abs(slope_chi - 2.0) < 0.04, (
        f"Coupled adjoint Taylor slopes failed: theta={slope_theta}, chi={slope_chi}"
    )

    # 2. Algebraic Weissenberg-Rabinowitsch-Bagley 21G syringe Taylor test (including lambda_ve)
    p0 = CarreauYasudaParams(eta0=28.0, eta_inf=1.0e-3, lambda_c=0.35, n=0.30, a=2.0)
    lam_ve0 = 0.022
    spec = SyringeSpec()
    wr0 = evaluate_injectability_constraint(p0, spec, lambda_ve=lam_ve0)
    G_inj0 = float(wr0["G_inj"])
    g_wr5 = np.append(np.asarray(wr0["grad_theta4"]), float(wr0["dG_dlambda_ve"]))
    d_wr5 = np.array([2.0, -0.008, 0.03, 0.15, 0.004])

    rem_wr: list[float] = []
    for s in steps:
        ps_s = CarreauYasudaParams(
            eta0=p0.eta0 + s * d_wr5[0],
            eta_inf=p0.eta_inf,
            lambda_c=p0.lambda_c + s * d_wr5[1],
            n=p0.n + s * d_wr5[2],
            a=p0.a + s * d_wr5[3],
        )
        Gs = float(evaluate_injectability_constraint(ps_s, spec, lambda_ve=lam_ve0 + s * d_wr5[4])["G_inj"])
        rem_wr.append(abs(Gs - G_inj0 - s * float(np.dot(g_wr5, d_wr5))))

    slope_wr = float(np.polyfit(np.log10(steps[1:]), np.log10(rem_wr[1:]), 1)[0])
    assert abs(slope_wr - 2.0) < 0.03 and G_inj0 < 0.0, f"WR Taylor failed: slope={slope_wr}, G_inj0={G_inj0}"

    # Compute maximum admissible Newtonian viscosity eta0_max_Newt at F_max = 25 N (Poiseuille exact)
    # Q_inj = (pi R^4 / (8 eta L)) * DeltaP_max  =>  eta_max_Newt = (pi R^4 DeltaP_max) / (8 L Q_inj)
    eta0_max_newt = float((np.pi * (spec.R_needle ** 4) * spec.delta_p_max) / (8.0 * spec.L_needle * spec.Q_inj))

    # 3. Render Supplement Figure SM1 (1D BJS analytical slip + Discrete Adjoint Taylor slopes)
    cb01_path = DATA_DIR / "cb01_passivity_and_bjs.json"
    cb01_data = json.loads(cb01_path.read_text(encoding="utf-8"))
    bjs_c = cb01_data["bjs_curve"]

    ps.apply("elsarticle")
    fig_sm, ax_sm = plt.subplots(1, 2, figsize=ps.figsize(1.0, 0.37))

    ax_sm[0].plot(bjs_c["ratios"], bjs_c["amp_1w"], label="1-wall BJS (Eq. 104)")
    ax_sm[0].plot(bjs_c["ratios"], bjs_c["amp_2w"], label="2-wall BJS")
    ax_sm[0].scatter([bjs_c["ref_x"]], [bjs_c["ref_y"]], color="#000000", zorder=5, s=22)
    ax_sm[0].annotate(
        f"Ref. ({bjs_c['ref_y']:.2f}" + r"$\times$)", (bjs_c["ref_x"], bjs_c["ref_y"]),
        xytext=(0.98, 4.3), fontsize=6.6,
        arrowprops=dict(arrowstyle="-", color="#444444", lw=0.8),
    )
    ax_sm[0].set_xlim(0.0, 2.05)
    ax_sm[0].set_ylim(0.5, 16.2)
    ax_sm[0].set_xlabel(r"Slip ratio $\ell_- / h$")
    ax_sm[0].set_ylabel(r"Poiseuille mobility gain $\Phi$")
    ax_sm[0].set_title("(a) Porous-depletion slip gain")
    ax_sm[0].grid(True)
    ax_sm[0].legend(loc="upper left", fontsize=6.6)

    s_arr = np.asarray(steps)
    ref_s2 = rem_theta[-1] * ((s_arr / steps[-1]) ** 2)
    ax_sm[1].loglog(s_arr, rem_theta, marker="o", label="Biot\u2013Reynolds " + r"$\nabla_{\boldsymbol{\theta}}\hat{\mathcal{J}}$")
    ax_sm[1].loglog(s_arr, rem_chi, marker="s", label="Biot\u2013Reynolds " + r"$\nabla_{\chi}\hat{\mathcal{J}}$")
    ax_sm[1].loglog(s_arr, np.asarray(rem_wr) * 1.0e5, marker="^", label=r"$10^5 \times$ " + "WR\u2013Bagley " + r"$\nabla \mathcal{G}_{\mathrm{inj}}$")
    ax_sm[1].loglog(s_arr, ref_s2, color="#000000", linestyle="--", label=r"Exact $\mathcal{O}(s^2)$ slope")
    ax_sm[1].set_ylim(6.0e-12, 5.5e-4)
    ax_sm[1].set_xlabel(r"Perturbation step size $s$")
    ax_sm[1].set_ylabel(r"First-order Taylor remainder $|R_1(s)|$")
    ax_sm[1].set_title(f"(b) Discrete adjoint slopes ({slope_theta:.2f}, {slope_chi:.2f})")
    ax_sm[1].grid(True)
    ax_sm[1].legend(loc="upper left", fontsize=6.6)

    ps.save(fig_sm, FIGURES_DIR / "fig_sm01_unit_and_taylor_tests")

    # 4. Render Main Body Figure 7 on the exact co-designed slice (lambda_c* = 0.228 s, lambda_ve* = 0.032 s)
    from rheology.injectability_wr import compute_piston_force_at_target_flow
    lam_c_opt = 0.2279738
    lam_ve_opt = 0.0318785
    eta0_star = 22.104212
    n_star = 0.309445

    eta_grid = np.logspace(-0.5, 2.1, 44)  # 0.31 to 125 Pa.s
    n_grid = np.linspace(0.20, 0.95, 40)
    G_map_mL_s = np.zeros((len(n_grid), len(eta_grid)))
    for i_n, nv in enumerate(n_grid):
        for j_e, ev in enumerate(eta_grid):
            p_ij = CarreauYasudaParams(eta0=float(ev), eta_inf=1.0e-3, lambda_c=lam_c_opt, n=float(nv), a=2.0)
            res_ij = evaluate_injectability_constraint(p_ij, spec, lambda_ve=lam_ve_opt)
            G_map_mL_s[i_n, j_e] = float(res_ij["G_inj"]) * 1.0e6  # mL/s (< 0 is injectable!)

    eta_sweep = np.linspace(0.5, 38.0, 48)
    f_tot_list: list[float] = []
    f_cap_list: list[float] = []
    f_bag_list: list[float] = []
    for ev in eta_sweep:
        p_ev = CarreauYasudaParams(eta0=float(ev), eta_inf=1.0e-3, lambda_c=lam_c_opt, n=n_star, a=2.0)
        pf = compute_piston_force_at_target_flow(p_ev, lambda_ve=lam_ve_opt, spec=spec)
        f_cap = spec.F_glide + spec.A_barrel * (2.0 * spec.L_needle / spec.R_needle) * pf["tau_w_inj_Pa"]
        f_bag = spec.A_barrel * spec.C_bagley * pf["N1_w_inj_Pa"]
        f_tot_list.append(float(pf["F_piston_21G_N"]))
        f_cap_list.append(float(f_cap))
        f_bag_list.append(float(f_bag))
    pf_star = compute_piston_force_at_target_flow(
        CarreauYasudaParams(eta0=eta0_star, eta_inf=1.0e-3, lambda_c=lam_c_opt, n=n_star, a=2.0),
        lambda_ve=lam_ve_opt, spec=spec,
    )

    ps.apply("elsarticle")
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize(1.0, 0.38))

    EE, NN = np.meshgrid(eta_grid, n_grid, indexing="xy")
    cf = axes[0].contourf(EE, NN, -G_map_mL_s, levels=16, cmap="RdYlBu")
    axes[0].contour(EE, NN, G_map_mL_s, levels=[0.0], colors=["#000000"], linewidths=1.8)
    cb = fig.colorbar(cf, ax=axes[0], fraction=0.046, pad=0.03)
    cb.set_label(r"Flow margin $Q(\tau_{w,\max}) - Q_{\mathrm{inj}}$ [mL/s]")
    axes[0].scatter([eta0_star], [n_star], color="#000000", marker="*", s=82, zorder=6, label=r"Co-design ($\eta_0^*=22.1, n^*=0.31$)")
    axes[0].axvline(eta0_max_newt, color="#D55E00", linestyle=":", linewidth=1.4, label=f"Newt. limit ({eta0_max_newt:.2f} Pa\u00b7s)")
    axes[0].text(
        0.44, 0.27, "Injectable\n" + r"($F_p \leq 25$ N)",
        fontsize=6.5, color="#000000",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#999999", alpha=0.90, lw=0.6),
    )
    axes[0].set_xscale("log")
    axes[0].set_xlim(0.14, 125.0)
    axes[0].set_ylim(0.20, 0.95)
    axes[0].set_xlabel(r"Zero-shear viscosity $\eta_0$ [Pa$\cdot$s]")
    axes[0].set_ylabel(r"Shear-thinning index $n$")
    axes[0].set_title(r"(a) 21G feasibility ($\lambda_c^*=0.228$ s, $\lambda_{\mathrm{ve}}^*=0.032$ s)")
    axes[0].legend(loc="upper right", fontsize=6.4)

    axes[1].plot(eta_sweep, f_tot_list, color="#0072B2", linestyle="-", label=r"Total piston force $F_{\mathrm{piston}}$")
    axes[1].plot(eta_sweep, f_cap_list, color="#009E73", linestyle="--", label=r"Capillary shear + seal $F_{\mathrm{glide}}$")
    axes[1].plot(eta_sweep, f_bag_list, color="#CC79A7", linestyle="-.", label=r"Cardano" + "\u2013" + r"Bagley entrance $C_{\mathrm{Bag}}N_1$")
    axes[1].axhline(spec.F_max, color="#D55E00", linestyle=":", linewidth=1.35, label=r"Clinical ceiling $F_{\max} = 25$ N")
    axes[1].scatter([eta0_star], [pf_star["F_piston_21G_N"]], color="#000000", marker="*", s=82, zorder=6)
    axes[1].annotate(
        f"Co-design\n({pf_star['F_piston_21G_N']:.1f} N)",
        (eta0_star, pf_star["F_piston_21G_N"]),
        xytext=(24.8, 13.5), fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#999999", alpha=0.90, lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85),
    )
    axes[1].set_xlim(0.0, 38.0)
    axes[1].set_ylim(0.0, 42.5)
    axes[1].set_xlabel(r"Zero-shear viscosity $\eta_0$ [Pa$\cdot$s] ($n^*=0.31$)")
    axes[1].set_ylabel(r"21G extrusion force $F_{\mathrm{piston}}$ [N]")
    axes[1].set_title("(b) Capillary vs. entrance force breakdown")
    axes[1].grid(True)
    axes[1].legend(loc="upper left", fontsize=6.2)

    ps.save(fig, FIGURES_DIR / "fig07_adjoint_taylor_and_syringe")

    payload = {
        "claim": "CB-07",
        "step_sizes": steps,
        "coupled_biot_reynolds_theta_remainders": rem_theta,
        "coupled_biot_reynolds_chi_remainders": rem_chi,
        "wr_bagley_remainders": rem_wr,
        "taylor_slope_theta": slope_theta,
        "taylor_slope_chi": slope_chi,
        "taylor_slope_wr_bagley": slope_wr,
        "G_inj_ref_m3_per_s": G_inj0,
        "newtonian_max_injectable_eta0_Pa_s": eta0_max_newt,
        "status": "PASSED",
    }
    (DATA_DIR / "cb07_adjoint_taylor_and_wr.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_check()
    print(
        f"[CB-07] checks passed | slopes: theta={res['taylor_slope_theta']:.3f}, "
        f"chi={res['taylor_slope_chi']:.3f}, WR={res['taylor_slope_wr_bagley']:.3f}"
    )
