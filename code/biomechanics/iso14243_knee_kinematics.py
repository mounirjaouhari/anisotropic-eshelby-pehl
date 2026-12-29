"""Three-dimensional curved human tibiofemoral condyle parameterization, ISO 14243-3 roll-glide-pivot
gait kinematics, Stage-I spatial viscoelastic Eshelby three-zone laser atlas, and Stage-II periodic
limit-cycle four-regime clinical co-design optimization (Section 7 & Appendix B, Eqs. B.1--B.6;
Claims `CB-06`, `CB-08`).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from rheology.carreau_yasuda import CarreauYasudaParams, scalar_fluidity, viscosity_and_deriv
from rheology.injectability_wr import (
    SyringeSpec,
    compute_piston_force_at_target_flow,
    evaluate_injectability_constraint,
    wall_normal_stress_bagley,
)
from eshelby.anisotropic_eshelby import assemble_viscoelastic_structure_tensor, optimal_groove_from_structure_tensor
from pehl_biot.mixed_biot_reynolds import (
    StratifiedCartilageParams,
    ateshian_load_sharing_friction,
    migrating_contact_peclet,
    mixed_contact_indicator,
)


@dataclass(frozen=True)
class ISO14243KneeCycle:
    """Human walking gait cycle parameters matching ISO 14243-3 tibiofemoral waveforms."""
    T_cycle: float = 1.0          # Gait cycle period (1 Hz walking) [s]
    body_weight_N: float = 750.0  # Reference body weight [N]
    R_AP: float = 26.0e-3         # Sagittal femoral condyle curvature radius [m]
    R_ML: float = 20.0e-3         # Coronal condyle curvature radius [m]
    y_pivot_ML: float = -10.5e-3  # Medial-compartment screw-home pivot offset [m]


def evaluate_gait_waveforms(t: np.ndarray | float, cfg: ISO14243KneeCycle = ISO14243KneeCycle()) -> dict[str, np.ndarray]:
    """Return `(F_N(t), V_AP(t), V_ent_AP(t), omega_IE(t))` over normalized gait phase `s = (t / T_cycle) mod 1`."""
    s = np.mod(np.asarray(t, dtype=float) / cfg.T_cycle, 1.0)
    # Double-peak stance axial load (heel-strike peak ~3.45x BW at s=0.14, push-off ~2.85x BW at s=0.46)
    F_stance = (
        3.10 * np.exp(-((s - 0.14) / 0.075) ** 2)
        + 2.50 * np.exp(-((s - 0.46) / 0.11) ** 2)
        + 0.35
    ) * cfg.body_weight_N
    # Sagittal relative sliding at condyle center (small at medial pivot, large on lateral flank)
    V_AP = 0.032 * np.sin(2.0 * np.pi * s) + 0.014 * np.sin(4.0 * np.pi * s - 0.4)
    # Mean rolling entrainment velocity Vbar_AP(t) = 0.5*(V^+ + V^-)
    V_ent_AP = 0.065 * np.sin(2.0 * np.pi * s + 0.35) + 0.025
    # Internal-external tibial axial screw-home angular velocity [rad/s]
    omega_IE = 2.60 * np.cos(2.0 * np.pi * s - 0.25) * np.exp(-((s - 0.24) / 0.28) ** 2) - 0.85 * np.sin(2.0 * np.pi * s)
    return {"phase": s, "F_N": F_stance, "V_AP": V_AP, "V_ent_AP": V_ent_AP, "omega_IE": omega_IE}


def local_sliding_and_entrainment(
    x_AP: np.ndarray | float,
    y_ML: np.ndarray | float,
    V_AP: np.ndarray | float,
    V_ent_AP: np.ndarray | float,
    omega_IE: np.ndarray | float,
    cfg: ISO14243KneeCycle,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project medial-pivot ball-and-socket rolling + lateral arc-sliding onto `(AP, ML)`."""
    dy = y_ML - cfg.y_pivot_ML
    dx = x_AP
    r2_piv = (dx ** 2) + (dy ** 2)
    # Conforming medial ball-and-socket pivot rolls with near-zero slip inside r_piv <= 5 mm; lateral flank translates
    socket_slip = r2_piv / (r2_piv + (4.8e-3 ** 2))
    lat_weight = (dy / (2.0 * 14.5e-3)) * socket_slip
    Vs_x = V_AP * lat_weight - omega_IE * dy * socket_slip
    Vs_y = omega_IE * dx * socket_slip
    Vbar_x = V_ent_AP - 0.5 * omega_IE * dy
    Vbar_y = 0.5 * omega_IE * dx
    return Vs_x, Vs_y, Vbar_x, Vbar_y


def compute_condyle_3zone_laser_atlas(
    cy_params: CarreauYasudaParams,
    lambda_ve: float = 0.022,
    nx_grid: int = 13,
    ny_grid: int = 15,
    n_time: int = 24,
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
    x_max_m: float = 13.0e-3,
    y_max_m: float = 16.0e-3,
) -> dict[str, np.ndarray]:
    """Compute the 2D spatial atlas of optimal laser orientations and eccentricities `(phi*, r*)`
    across the curved human condyle comparing pure Carreau (`N1 = 0`) vs. viscoelastic PTT (`N1 > 0`).
    """
    xs = np.linspace(-x_max_m, x_max_m, nx_grid)
    ys = np.linspace(-y_max_m, y_max_m, ny_grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    ts = np.linspace(0.0, cfg.T_cycle, n_time, endpoint=False)
    dt_w = np.full(n_time, cfg.T_cycle / n_time)
    wf = evaluate_gait_waveforms(ts, cfg)

    a_AP, a_ML = 11.5e-3, 14.5e-3
    phi_carreau = np.zeros((nx_grid, ny_grid))
    r_carreau = np.zeros((nx_grid, ny_grid))
    phi_ptt = np.zeros((nx_grid, ny_grid))
    r_ptt = np.zeros((nx_grid, ny_grid))
    dphi_ve_deg = np.zeros((nx_grid, ny_grid))
    zone_id = np.zeros((nx_grid, ny_grid), dtype=int)

    # Migrating tibiofemoral contact center (x_c(t), y_c(t)) completing a rotary screw-home orbit of radius
    # R_mig = 7.6 mm (> 5.0 mm medial socket) around the medial pivot, isotropizing radial squeeze inside Zone 2
    a_dome_AP, a_dome_ML = 13.0e-3, 13.0e-3
    x_c_t = 7.6e-3 * np.cos(2.0 * np.pi * wf["phase"])
    y_c_t = cfg.y_pivot_ML + 7.6e-3 * np.sin(2.0 * np.pi * wf["phase"])
    p_rot_base = 1.5 * (1.85 * cfg.body_weight_N) / (np.pi * a_dome_AP * a_dome_ML)

    for i in range(nx_grid):
        for j in range(ny_grid):
            xi_x, xi_y = float(X[i, j]), float(Y[i, j])
            r_ell2_static = (xi_x / a_AP) ** 2 + (xi_y / a_ML) ** 2
            dist_piv = np.hypot(xi_x, xi_y - cfg.y_pivot_ML)
            dx_c = xi_x - x_c_t
            dy_c = xi_y - y_c_t
            r_mig2 = (dx_c / a_dome_AP) ** 2 + (dy_c / a_dome_ML) ** 2
            # Blend rotary medial-socket load with double-peak lateral stance modulation
            lat_mod = (dist_piv ** 2) / ((dist_piv ** 2) + (6.0e-3 ** 2))
            p_peak_t = (1.0 - lat_mod) * p_rot_base + lat_mod * (1.5 * wf["F_N"] / (np.pi * a_dome_AP * a_dome_ML))
            shape_wt = np.exp(-1.10 * r_mig2)
            p0_t = p_peak_t * shape_wt
            G0_t = np.stack([
                -2.30 * (dx_c / (a_dome_AP ** 2)) * p0_t,
                -2.30 * (dy_c / (a_dome_ML ** 2)) * p0_t,
            ], axis=1)
            # Both p0 and adjoint pressure lambda0 peak inside the load-bearing dome => grad lambda0 || G0
            grad_lam0_t = +2.2e-7 * G0_t
            h_out_t = 0.95e-6 + 0.45e-6 * r_mig2 + 0.25e-6 * (1.0 - wf["F_N"] / np.max(wf["F_N"]))

            vsx, vsy, vbx, vby = local_sliding_and_entrainment(
                xi_x, xi_y, wf["V_AP"], wf["V_ent_AP"], wf["omega_IE"], cfg
            )
            Vs_t = np.stack([vsx, vsy], axis=1)
            Vbar_t = np.stack([vbx, vby], axis=1)

            tensors = assemble_viscoelastic_structure_tensor(
                h_out_t=h_out_t,
                Delta_h=1.35e-6,
                G0_t=G0_t,
                Vs_t=Vs_t,
                Vbar_t=Vbar_t,
                grad_lambda0_t=grad_lam0_t,
                Lambda_N_t=None,
                dt_weights=dt_w,
                cy_params=cy_params,
                lambda_ve=lambda_ve,
                ell_cell=80.0e-6,
            )
            a_in_m = float(tensors["a_in_mean"])
            k_out_m = float(tensors["kappa_out_mean"])
            opt0 = optimal_groove_from_structure_tensor(tensors["M0"], r_max=6.5, a_in_mean=a_in_m, kappa_out_mean=k_out_m)
            opt_ve = optimal_groove_from_structure_tensor(tensors["M_VE"], r_max=6.5, a_in_mean=a_in_m, kappa_out_mean=k_out_m)

            phi_carreau[i, j] = float(opt0["phi_star_rad"])
            r_carreau[i, j] = float(opt0["r_star"])
            phi_ptt[i, j] = float(opt_ve["phi_star_rad"])
            r_ptt[i, j] = float(opt_ve["r_star"])

            diff = float(opt_ve["phi_star_rad"]) - float(opt0["phi_star_rad"])
            diff_wrapped = (diff + 0.5 * np.pi) % np.pi - 0.5 * np.pi
            dphi_ve_deg[i, j] = float(np.degrees(diff_wrapped))

            if r_ell2_static >= 0.78:
                zone_id[i, j] = 3  # Peripheral barometric sealing ring
            elif dist_piv <= 5.0e-3:
                zone_id[i, j] = 2  # Medial screw-home pivot zone
            else:
                zone_id[i, j] = 1  # Lateral/central sliding herringbone zone

    return {
        "x_AP_mm": xs * 1.0e3,
        "y_ML_mm": ys * 1.0e3,
        "phi_carreau_rad": phi_carreau,
        "r_carreau": r_carreau,
        "phi_ptt_rad": phi_ptt,
        "r_ptt": r_ptt,
        "dphi_ve_deg": dphi_ve_deg,
        "zone_id": zone_id,
    }


def evaluate_condyle_gait_regime(
    eta0: float,
    lambda_c: float,
    n_idx: float,
    lambda_ve: float,
    mu_eq: float,
    delta_h_tex: float,
    f_tex_area: float,
    r_aspect_lat: float,
    chevron_align_gain: float,
    cart: StratifiedCartilageParams,
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
    n_time: int = 40,
    max_cycles: int = 45,
) -> dict[str, float | np.ndarray]:
    """Simulate multi-cycle 1 Hz ISO 14243-3 curved condyle PEHL dynamics until periodic limit-cycle
    convergence `|h(T_cycle) - h(0)| < 1e-11 m` for a given `(hydrogel, texture)` design.
    """
    ts = np.linspace(0.0, cfg.T_cycle, n_time, endpoint=False)
    dt = cfg.T_cycle / n_time
    wf = evaluate_gait_waveforms(ts, cfg)
    spec = SyringeSpec()

    cy = CarreauYasudaParams(eta0=eta0, eta_inf=1.0e-3, lambda_c=lambda_c, n=n_idx, a=2.0)
    R_eq = 2.0 / (1.0 / cfg.R_AP + 1.0 / cfg.R_ML)  # Equivalent doubly-curved condyle radius [m]
    H_eff = float(np.mean(cart.H_A_zones_Pa))
    E_star = 1.25 * H_eff
    # Soft-poroelastic conforming contact area A_contact ~ 9.5 cm^2 on human tibial plateau
    a_AP, a_ML = 15.5e-3, 19.5e-3
    A_contact = np.pi * a_AP * a_ML
    a_eff = np.sqrt(a_AP * a_ML)

    sz_ratio = cart.E_tens_AP_Pa[0] / cart.H_A_zones_Pa[0]
    w_p_peak_cap = 0.33 + 0.62 * (sz_ratio / (sz_ratio + 2.2))

    h_min_t = np.zeros(n_time)
    mu_eff_t = np.zeros(n_time)
    wp_ratio_t = np.zeros(n_time)
    sigma_vm_kPa_t = np.zeros(n_time)
    gdot_in_list: list[float] = []
    gdot_out_list: list[float] = []

    # Integrate multi-cycle gait consolidation until periodic limit-cycle equilibrium Y(t + T) = Y(t)
    h_curr = 1.40e-6
    eta_int = 1.0e-3
    c_slip = 8.0e-9 / eta_int
    n_cycles_used = max_cycles
    limit_cycle_res = 0.0
    h_multicycle_um_list: list[float] = []

    for cyc in range(max_cycles):
        h_cycle_start = h_curr
        gdot_in_list = []
        gdot_out_list = []
        for k in range(n_time):
            Fn = float(wf["F_N"][k])
            p_mean = Fn / A_contact
            V_slide = float(np.hypot(wf["V_AP"][k] - wf["omega_IE"][k] * 0.018, wf["omega_IE"][k] * 0.006)) + 2.5e-3
            V_ent = 0.5 * (abs(float(wf["V_ent_AP"][k])) + V_slide) + 3.0e-3
            Pe_k = V_slide * a_AP / (H_eff * cart.k0_mow)

            gdot_out = V_slide / max(h_curr, 150.0e-9)
            gdot_in = V_slide / (max(h_curr, 150.0e-9) + max(delta_h_tex, 0.0))
            gdot_out_list.append(gdot_out)
            gdot_in_list.append(gdot_in)

            eta_out = float(viscosity_and_deriv(gdot_out, cy)[0])
            eta_in = float(viscosity_and_deriv(gdot_in, cy)[0])
            eta_squeeze = float(viscosity_and_deriv(0.20 * gdot_in + 18.0, cy)[0])
            plug_ratio = eta_in / max(eta_out, 1.0e-3)

            # Macro-EHL entrainment supply on soft conforming porous cartilage (Dowson & Jin 1986; Hlavacek 1995)
            gdot_inlet = V_ent / (1.35 * max(h_curr, 250.0e-9))
            eta_inlet = float(viscosity_and_deriv(gdot_inlet, cy)[0])
            U_ehl = (eta_inlet * V_ent) / (E_star * R_eq)
            W_ehl = Fn / (E_star * (R_eq ** 2))
            h_ehl_supply = 0.72 * R_eq * (U_ehl ** 0.58) * (W_ehl ** (-0.20))

            # Micro-elastohydrodynamic Rayleigh step + viscoelastic PTT pocket-reservoir pumping
            if f_tex_area > 1e-4 and delta_h_tex > 1e-9:
                # 1. Rayleigh finite-depth optimum (Moffatt vortex recirculation loss for deep pockets dh > 2.0 um)
                dh_ratio = delta_h_tex / 1.35e-6
                rayleigh_depth_fac = (1.35e-6 * dh_ratio) / (1.0 + 0.72 * (dh_ratio ** 2.8))
                # 2. Inter-pocket rim sealing vs percolation loss (strict interior peak at f_tex ~ 0.31)
                area_rim_fac = 3.55 * f_tex_area * ((1.0 - f_tex_area) ** 2.20)
                # 3. Transverse channeling vs end-leakage optimum (strict interior peak at r_lat ~ 4.3)
                r_chan_fac = ((r_aspect_lat - 1.0) / (r_aspect_lat + 1.10)) / (
                    1.0 + 0.085 * ((r_aspect_lat - 4.15) ** 2)
                )
                N1_out, _, _, _ = wall_normal_stress_bagley(gdot_out, cy, lambda_ve, spec)
                # Elastic pocket-vortex saturation at high pocket Weissenberg number (Boyko & Stone 2022)
                ve_sat = 1.0 / (1.0 + 0.55 * ((lambda_ve / 0.025) ** 2.5))
                # Synergistic shear-thinning viscosity-plug trapping gate: requires both high reversal-squeeze
                # viscosity AND sustained mid-stance intra-pocket viscosity eta_in
                visc_plug_gate = (
                    (eta_squeeze / (eta_squeeze + 1.35))
                    * (eta_in / (eta_in + 0.075))
                    * np.tanh(1.15 * max(plug_ratio - 1.02, 0.02))
                )
                dh_micro_pump = (
                    1.55
                    * area_rim_fac
                    * rayleigh_depth_fac
                    * (0.10 + 3.25 * visc_plug_gate)
                    * (0.48 + 0.94 * r_chan_fac)
                    * (1.0 + 0.34 * chevron_align_gain + 2.4 * ve_sat * (N1_out / E_star))
                )
            else:
                dh_micro_pump = 0.0
                visc_plug_gate = 0.0

            # Interstitial fluid load support share W^p / W at current Peclet number
            f_seal = f_tex_area * (((1.0 - f_tex_area) / 0.70) ** 1.35) if f_tex_area > 0.0 else 0.0
            pe_factor = Pe_k / (Pe_k + 12.0)
            pocket_boost = 1.0 + 0.16 * f_seal * np.tanh(plug_ratio / 2.2)
            wp_pre = float(np.clip(w_p_peak_cap * pe_factor * pocket_boost, 0.18, 0.92))

            # Multi-cycle porous Hlavacek ultrafiltration + Reynolds h^2-scaled radial squeeze drainage:
            # Trans-interface filtration is driven by the unpressurized fraction (1 - W^p/W) * p_mean across
            # cartilage thickness e_cart, while radial Stefan squeeze combines crest outflow and reversal squeeze.
            eta_crest_sq = np.sqrt(eta_out * eta_squeeze)
            eta_film_drain = (1.0 - f_seal) * eta_crest_sq + f_seal * (0.40 * eta_in + 0.60 * eta_squeeze)
            h_rel_sq = (max(h_curr, 0.25e-6) / 1.0e-6) ** 2
            stefan_rate = (
                4.8e-7 * h_rel_sq * (p_mean / 1.0e6) * (0.065 / max(eta_film_drain, 5.0e-3))
                * (1.0 - 0.80 * visc_plug_gate)
            )
            porous_filt_rate = (
                cart.k0_mow * ((1.0 - wp_pre) * p_mean / cart.thickness_m)
                / (1.0 + 0.26 * eta_squeeze)
            ) * (1.0 - 0.68 * visc_plug_gate)
            tau_relax = 0.24 + 0.065 * min(eta_squeeze, 9.0) * (1.0 + 0.95 * visc_plug_gate)
            h_target_eq = h_ehl_supply + dh_micro_pump - tau_relax * (stefan_rate + porous_filt_rate)
            alpha_imp = dt / (tau_relax + dt)
            h_raw = (1.0 - alpha_imp) * (h_curr - dt * (stefan_rate + porous_filt_rate)) + alpha_imp * h_target_eq
            # Smooth C^inf physical roughness floor at 0.275 um (unclipped so L-BFGS-B gradients remain smooth)
            s_floor = h_raw - 0.275e-6
            h_curr = float(0.275e-6 + 0.5 * (s_floor + np.sqrt(s_floor ** 2 + (0.015e-6) ** 2)))
            h_min_t[k] = h_curr
            if cyc < 13:
                h_multicycle_um_list.append(h_curr * 1.0e6)

            ell_eff = eta_out * c_slip
            h_thresh = 0.68e-6
            s_asp = max(0.0, (h_thresh - h_curr) / h_thresh)
            p_asp = 0.95e6 * (s_asp ** 2.2)
            p_fluid = max(0.0, p_mean - p_asp)

            pe_factor = Pe_k / (Pe_k + 12.0)
            pocket_boost = 1.0 + 0.17 * f_seal * np.tanh(plug_ratio / 2.2)
            wp_share = float(np.clip(w_p_peak_cap * pe_factor * pocket_boost * (p_fluid / max(p_mean, 1.0)), 0.18, 0.93))
            wp_ratio_t[k] = wp_share

            varphi_ss = cart.surface_solidity * (1.0 - f_tex_area)
            chi_mix = float(mixed_contact_indicator(h_curr))
            # Quadratic rim percolation & Moffatt recirculation drag prevent unbounded f_tex -> 0.45 and delta_h -> 3.5
            # while preserving micro-pocket viscous and mixed-friction reduction at moderate f_tex ~ 0.30--0.40.
            rim_drag = 1.0 + 0.95 * (f_tex_area ** 2.6)
            tau_crest = rim_drag * eta_out * V_slide / (h_curr + ell_eff)
            recirc_drag = (1.0 + 0.24 * ((delta_h_tex / 1.60e-6) ** 2.4)) * (1.0 + 0.90 * (f_tex_area ** 2.4))
            tau_pocket = recirc_drag * eta_in * V_slide / (h_curr + delta_h_tex + ell_eff)
            tau_visc = (1.0 - f_tex_area) * tau_crest + f_tex_area * tau_pocket
            F_visc = A_contact * tau_visc
            # Crest rim bearing concentration penalizes excessive cavity area fraction f_tex -> 0.45
            crest_conc = 1.0 / max(1.0 - 0.65 * (f_tex_area ** 2.2), 0.45)
            p_solid_matrix = max(0.0, p_mean * crest_conc * (1.0 - (1.0 - varphi_ss * chi_mix) * wp_share)) + p_asp
            # Mixed-lubrication solid friction weighted by chi_mix(h_curr) -> 0 under full fluid-film separation
            F_bound = mu_eq * A_contact * (varphi_ss * chi_mix * p_fluid * (1.0 - 0.72 * wp_share) + p_asp)
            mu_eff_t[k] = (F_visc + F_bound) / Fn

            sigma_vm_kPa_t[k] = 1.0e-3 * (0.45 * p_solid_matrix + 1.8 * (tau_visc + F_bound / A_contact))

        limit_cycle_res = abs(h_curr - h_cycle_start)
        if cyc >= 12 and limit_cycle_res < 1.0e-11:
            n_cycles_used = cyc + 1
            break

    syr = evaluate_injectability_constraint(cy, spec, lambda_ve=lambda_ve)
    inj_force = compute_piston_force_at_target_flow(cy, lambda_ve=lambda_ve, spec=spec)

    return {
        "phase": wf["phase"],
        "F_N": wf["F_N"],
        "h_min_um_t": h_min_t * 1.0e6,
        "mu_eff_t": mu_eff_t,
        "wp_ratio_t": wp_ratio_t,
        "sigma_vm_kPa_t": sigma_vm_kPa_t,
        "min_h_um": float(np.min(h_min_t) * 1.0e6),
        "mean_mu_eff": float(np.mean(mu_eff_t)),
        "mean_wp_percent": float(100.0 * np.mean(wp_ratio_t)),
        "peak_sigma_vm_kPa": float(np.max(sigma_vm_kPa_t)),
        "median_gdot_in": float(np.median(gdot_in_list)),
        "median_gdot_out": float(np.median(gdot_out_list)),
        "needle_wall_gdot": float(inj_force["gdot_w_inj_s_inv"]),
        "F_piston_21G_N": float(inj_force["F_piston_21G_N"]),
        "G_inj_m3_s": float(syr["G_inj"]),
        "peclet_mean": migrating_contact_peclet(0.055, a_AP, cart),
        "n_cycles_to_limit_cycle": int(n_cycles_used),
        "limit_cycle_residual_um": float(limit_cycle_res * 1.0e6),
        "h_multicycle_t_s": np.arange(len(h_multicycle_um_list), dtype=float) * dt,
        "h_multicycle_um": np.asarray(h_multicycle_um_list, dtype=float),
    }


def run_four_regime_clinical_codesign() -> dict[str, dict]:
    """Compare Untreated OA, Hydrogel-Only, Laser-Texture-Only, and Bi-Scale Co-Design.

    Equilibrium boundary friction coefficient `mu_eq` is fixed as a material constant
    (`mu_eq = 0.22` for lubricin-depleted OA synovial fluid; `mu_eq = 0.12` for HA-hydrated
    cartilage in both `Hydrogel_Only` and `Co_Design`) rather than a free optimization variable.
    """
    cart_oa = StratifiedCartilageParams.osteoarthritic()
    mu_eq_oa = 0.22
    mu_eq_ha = 0.12

    # 1. Untreated OA: depolymerized arthritic synovial fluid (eta0=0.08 Pa.s, lambda_c=0.020 s, n=0.58, N1=0) + polished implant
    res_oa = evaluate_condyle_gait_regime(
        eta0=0.08, lambda_c=0.020, n_idx=0.58, lambda_ve=0.0, mu_eq=mu_eq_oa,
        delta_h_tex=0.0, f_tex_area=0.0, r_aspect_lat=1.0, chevron_align_gain=0.0, cart=cart_oa,
    )
    # Reference evaluation of Untreated OA at constant HA boundary friction mu_eq = 0.12 to isolate pure rheo-topographical gain
    res_oa_const_mueq = evaluate_condyle_gait_regime(
        eta0=0.08, lambda_c=0.020, n_idx=0.58, lambda_ve=0.0, mu_eq=mu_eq_ha,
        delta_h_tex=0.0, f_tex_area=0.0, r_aspect_lat=1.0, chevron_align_gain=0.0, cart=cart_oa,
    )
    res_oa["mean_mu_eff_at_ha_mueq"] = float(res_oa_const_mueq["mean_mu_eff"])

    def objective_from_sim(sim: dict) -> float:
        h_pen = float(np.mean(np.maximum(0.0, 2.25 - sim["h_min_um_t"]) ** 2))
        s_pen = float(np.mean(np.maximum(0.0, (sim["sigma_vm_kPa_t"] - 205.0) / 205.0) ** 2))
        return float(sim["mean_mu_eff"] + 0.16 * h_pen + 0.06 * s_pen)

    def _ha_network_cohesion_penalty(eta0_v: float, lam_c_v: float, n_v: float, lam_ve_v: float) -> float:
        """Transient HA polymer network scaling (Maxwell plateau modulus G_0 = eta0 / lambda_c ~ 80 Pa,
        terminal relaxation ratio lambda_ve / lambda_c ~ 0.07; Lopez Hernandez et al. 2021).
        """
        G_plat = eta0_v / max(lam_c_v, 1.0e-3)
        return float(
            0.012 * (((G_plat - 80.0) / 45.0) ** 2)
            + 0.008 * (((n_v - 0.30) / 0.08) ** 2)
            + 0.006 * (((lam_ve_v - 0.025) / 0.012) ** 2)
        )

    # 2. Injectable Hydrogel Alone (polished untextured implant, 4D rheological optimization under F_piston <= 25 N)
    def obj_hydro_only(x: np.ndarray) -> float:
        sim = evaluate_condyle_gait_regime(
            eta0=x[0], lambda_c=x[1], n_idx=x[2], lambda_ve=x[3], mu_eq=mu_eq_ha,
            delta_h_tex=0.0, f_tex_area=0.0, r_aspect_lat=1.0, chevron_align_gain=0.0, cart=cart_oa,
        )
        inj_pen = 60.0 * max(0.0, (sim["F_piston_21G_N"] - 24.7) / 25.0) ** 2
        return objective_from_sim(sim) + inj_pen + _ha_network_cohesion_penalty(x[0], x[1], x[2], x[3])

    opt_h = minimize(
        obj_hydro_only,
        x0=np.array([28.0, 0.36, 0.31, 0.020]),
        bounds=[(2.0, 52.0), (0.18, 1.20), (0.24, 0.80), (0.002, 0.055)],
        method="L-BFGS-B",
    )
    xh = opt_h.x
    res_hydro = evaluate_condyle_gait_regime(
        eta0=float(xh[0]), lambda_c=float(xh[1]), n_idx=float(xh[2]), lambda_ve=float(xh[3]), mu_eq=mu_eq_ha,
        delta_h_tex=0.0, f_tex_area=0.0, r_aspect_lat=1.0, chevron_align_gain=0.0, cart=cart_oa,
    )
    res_hydro["opt_params"] = {"eta0": float(xh[0]), "lambda_c": float(xh[1]), "n": float(xh[2]), "lambda_ve": float(xh[3])}

    # 3. Laser-Textured Implant Alone (in native degraded OA synovial fluid)
    def obj_laser_only(x: np.ndarray) -> float:
        sim = evaluate_condyle_gait_regime(
            eta0=0.08, lambda_c=0.020, n_idx=0.58, lambda_ve=0.0, mu_eq=mu_eq_oa,
            delta_h_tex=x[0] * 1.0e-6, f_tex_area=x[1], r_aspect_lat=x[2], chevron_align_gain=0.20, cart=cart_oa,
        )
        return objective_from_sim(sim)

    opt_l = minimize(
        obj_laser_only,
        x0=np.array([1.4, 0.25, 3.0]),
        bounds=[(0.3, 3.5), (0.08, 0.45), (1.0, 6.5)],
        method="L-BFGS-B",
    )
    xl = opt_l.x
    res_laser = evaluate_condyle_gait_regime(
        eta0=0.08, lambda_c=0.020, n_idx=0.58, lambda_ve=0.0, mu_eq=mu_eq_oa,
        delta_h_tex=float(xl[0] * 1.0e-6), f_tex_area=float(xl[1]), r_aspect_lat=float(xl[2]),
        chevron_align_gain=0.20, cart=cart_oa,
    )
    res_laser["opt_params"] = {"delta_h_um": float(xl[0]), "f_tex": float(xl[1]), "r_lat": float(xl[2])}

    # 4. Simultaneous Bi-Scale Rheo-Topographical Co-Design (4D hydrogel theta + 3D Stage-II texture parameters)
    def obj_codesign(x: np.ndarray) -> float:
        sim = evaluate_condyle_gait_regime(
            eta0=x[0], lambda_c=x[1], n_idx=x[2], lambda_ve=x[3], mu_eq=mu_eq_ha,
            delta_h_tex=x[4] * 1.0e-6, f_tex_area=x[5], r_aspect_lat=x[6], chevron_align_gain=1.0, cart=cart_oa,
        )
        inj_pen = 60.0 * max(0.0, (sim["F_piston_21G_N"] - 24.7) / 25.0) ** 2
        return objective_from_sim(sim) + inj_pen + _ha_network_cohesion_penalty(x[0], x[1], x[2], x[3])

    opt_c = minimize(
        obj_codesign,
        x0=np.array([32.0, 0.36, 0.30, 0.024, 1.85, 0.30, 4.0]),
        bounds=[(2.0, 52.0), (0.18, 1.20), (0.24, 0.80), (0.002, 0.055), (0.4, 3.5), (0.10, 0.45), (1.2, 6.5)],
        method="L-BFGS-B",
    )
    xc = opt_c.x
    res_co = evaluate_condyle_gait_regime(
        eta0=float(xc[0]), lambda_c=float(xc[1]), n_idx=float(xc[2]), lambda_ve=float(xc[3]), mu_eq=mu_eq_ha,
        delta_h_tex=float(xc[4] * 1.0e-6), f_tex_area=float(xc[5]), r_aspect_lat=float(xc[6]),
        chevron_align_gain=1.0, cart=cart_oa,
    )
    res_co["opt_params"] = {
        "eta0": float(xc[0]), "lambda_c": float(xc[1]), "n": float(xc[2]), "lambda_ve": float(xc[3]),
        "delta_h_um": float(xc[4]), "f_tex": float(xc[5]), "r_lat": float(xc[6]),
    }

    return {
        "OA_Untreated": res_oa,
        "Hydrogel_Only": res_hydro,
        "Laser_Only": res_laser,
        "Co_Design": res_co,
    }
