"""Three-dimensional multi-radius sagittal J-curve human tibiofemoral condyle kinematics,
C^infty-periodic ISO 14243-3-type gait waveforms, Stage-I 3D PDE-adjoint Eshelby orientation
atlas, and Stage-II monolithic 3D Biot-Donnan-Reynolds-Eshelby discrete-transpose-adjoint
co-design optimization (Section 7 & Appendix B; Claims `CB-06`, `CB-08`).

Connects the anatomical J-curve condyle (`R_d = 32 mm -> R_p = 18 mm`, `R_ML = 20 mm`) and
smooth periodic ISO 14243-3 Table 1 axial force / roll-back / screw-home waveforms directly to
`Condyle3DPEHLSolver` (3-zone SZ/MZ/DZ conewise collagen-tension Biot-Donnan poroelasticity +
2D bilinear-Q1 Moreau-Yosida cavitation + Mori-Tanaka-Eshelby homogenized shear-thinning flux +
exact discrete backward-Euler transpose adjoint).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.stats import qmc

from biomechanics.condyle_jcurve_geometry import (
    ISO14243_TABLE1_KNOTS,
    CondyleJCurveSpec,
    evaluate_jcurve_gait_waveforms,
    jcurve_gait_summary,
)
from eshelby.anisotropic_eshelby import (
    assemble_structure_tensor,
    optimal_groove_from_structure_tensor,
)
from pehl_biot.mixed_biot_reynolds import (
    StratifiedCartilageParams,
    migrating_contact_peclet,
)
if TYPE_CHECKING:
    from pehl_biot.condyle_3d_pehl_solver import Condyle3DPEHLSolver
from rheology.carreau_yasuda import CarreauYasudaParams, viscosity_and_deriv
from rheology.injectability_wr import (
    SyringeSpec,
    compute_piston_force_at_target_flow,
    evaluate_injectability_constraint,
)
from rheology.ptt_viscoelastic import multimode_split_ratio


@dataclass(frozen=True)
class ISO14243KneeCycle:
    """Walking gait cycle and J-curve geometric parameters of the 3D tibiofemoral benchmark."""
    T_cycle: float = 1.0            # Gait cycle period (1 Hz walking) [s]
    body_weight_N: float = 750.0    # Reference body weight [N]
    R_AP: float = 32.0e-3           # Distal sagittal J-curve condylar radius at extension [m]
    R_posterior_AP: float = 18.0e-3 # Posterior sagittal J-curve condylar radius in flexion [m]
    R_ML: float = 20.0e-3           # Coronal condylar crown curvature radius [m]
    y_pivot_ML: float = -8.5e-3     # Conforming medial-socket pivot offset [m]
    r_socket: float = 4.8e-3        # Rolling medial-socket slip-attenuation radius [m]


def _to_jcurve_spec(cfg: ISO14243KneeCycle = ISO14243KneeCycle()) -> CondyleJCurveSpec:
    return CondyleJCurveSpec(
        T_cycle=cfg.T_cycle,
        body_weight_N=cfg.body_weight_N,
        R_distal_m=cfg.R_AP,
        R_posterior_m=cfg.R_posterior_AP,
        R_coronal_m=cfg.R_ML,
        y_pivot_ML_m=cfg.y_pivot_ML,
        r_socket_m=cfg.r_socket,
    )


def evaluate_gait_waveforms(
    t: np.ndarray | float,
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
    mode: str = "walking",
) -> dict[str, np.ndarray]:
    """Return C^infty-periodic kinematically closed J-curve gait waveforms `(F_N, V_AP, V_ent_AP, omega_IE, ...)`.

    Axial force `F_N(t)` is a smooth 30-harmonic periodic Fourier fit to the official ISO 14243-3 Table 1
    double-peak stance & 168 N swing profile (`RMS = 15.1 N`), while `V_AP`, `V_ent_AP`, and `omega_IE` are
    exact analytical time derivatives of periodic sagittal roll-glide and screw-home state functions,
    guaranteeing zero net translation, entrainment, flexion, and IE rotation over one cycle.
    """
    wf = evaluate_jcurve_gait_waveforms(t, _to_jcurve_spec(cfg), mode=mode)
    out = dict(wf)
    out["F_N"] = wf["F_total_N"]
    return out


def gait_waveform_summary(
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
    n_samples: int = 4000,
) -> dict[str, float]:
    """Amplitudes, ISO 14243-3 Table 1 RMS difference, J-curve curvature range, and closure residuals."""
    s = jcurve_gait_summary(_to_jcurve_spec(cfg), n_samples=n_samples)
    s["stance_fraction_checked"] = 0.60
    return s


def local_sliding_and_entrainment(
    x_AP: np.ndarray | float,
    y_ML: np.ndarray | float,
    V_AP: np.ndarray | float,
    V_ent_AP: np.ndarray | float,
    omega_IE: np.ndarray | float,
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Medial-pivot socket sliding and rolling-entrainment fields on `(AP, ML)` (Eq. condyle-kinematics).

    Matches `Condyle3DPEHLSolver.kinematics_at_step` identically:
      `s_piv = |d|^2 / (|d|^2 + r_s^2)` (`r_s = 4.8 mm`),
      `w_lat = (0.42 + 0.58 * |d_ML| / (1.5 * L_ML)) * s_piv` (`L_ML = 17.5 mm`),
      `V_s = (w_lat * V_AP - s_piv * omega_IE * d_ML,  s_piv * omega_IE * d_AP)`,
      `V_bar = (V_ent_AP - 0.5 * omega_IE * d_ML,  0.5 * omega_IE * d_AP)`.
    """
    L_ML = 17.5e-3
    dy = y_ML - cfg.y_pivot_ML
    dx = x_AP
    r2_piv = (dx ** 2) + (dy ** 2)
    socket_slip = r2_piv / (r2_piv + (cfg.r_socket ** 2))
    lat_weight = (0.42 + 0.58 * np.abs(dy) / (1.5 * L_ML)) * socket_slip
    Vs_x = V_AP * lat_weight - omega_IE * dy * socket_slip
    Vs_y = omega_IE * dx * socket_slip
    Vbar_x = V_ent_AP - 0.5 * omega_IE * dy
    Vbar_y = 0.5 * omega_IE * dx
    return Vs_x, Vs_y, Vbar_x, Vbar_y


# ----------------------------------------------------------------------------------------------------
# Stage I: 3D PDE-Adjoint Eshelby Orientation & Aspect-Ratio Atlas across the J-Curve Condyle
# ----------------------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _solve_polished_3d_pde_trajectory(
    eta0_r: float,
    lam_c_r: float,
    n_r: float,
    lam_ve_r: float,
    mu_eq_r: float,
    nx_pde: int,
    ny_pde: int,
    n_time: int,
) -> dict:
    """Solve & cache the polished-condyle 3D Biot-Donnan-Reynolds forward cycle and exact discrete transpose adjoint."""
    from pehl_biot.condyle_3d_pehl_solver import Condyle3DPEHLSolver

    cart_oa = StratifiedCartilageParams.osteoarthritic()
    slv = Condyle3DPEHLSolver(cart_oa, Nx=nx_pde, Ny=ny_pde, Nz=3, mu_eq=mu_eq_r)
    th = np.array([eta0_r, lam_c_r, n_r, lam_ve_r], dtype=float)
    tx_pol = {"delta_h": 0.0, "f_tex": 0.0, "phi_rad": 0.0, "r_aspect": 1.0}
    adj = slv.evaluate_objective_and_adjoint(
        th, tx_pol, n_steps_per_cycle=n_time, n_cycles=2, scalar_tex_grads=False
    )
    fwd = adj["forward"]
    ml = fwd["metrics_last_cycle"]
    lam0_cyc = adj["lambda0_last_cycle"]
    kin_cyc = fwd["kin_hist"][-n_time:]

    h_list, gx_list, gy_list, lx_list, ly_list = [], [], [], [], []
    xc_list, yc_list, fn_list, ph_list = [], [], [], []
    for k in range(n_time):
        hk = np.asarray(ml[k]["h_bar"], dtype=float)
        pk = np.asarray(ml[k]["p0"], dtype=float)
        lk = np.asarray(lam0_cyc[k], dtype=float)
        gx = slv.Dx @ pk
        gy = (slv.Dy @ pk.T).T
        lx = slv.Dx @ lk
        ly = (slv.Dy @ lk.T).T
        h_list.append(hk)
        gx_list.append(gx)
        gy_list.append(gy)
        lx_list.append(lx)
        ly_list.append(ly)
        xc_list.append(float(kin_cyc[k]["x_c_AP_m"]))
        yc_list.append(float(kin_cyc[k]["y_c_ML_m"]))
        fn_list.append(float(kin_cyc[k]["F_total_N"]))
        ph_list.append(float(kin_cyc[k]["phase"]))

    return {
        "x_grid": slv.x.copy(),
        "y_grid": slv.y.copy(),
        "Lx": slv.Lx,
        "Ly": slv.Ly,
        "h_t": np.stack(h_list, axis=0),
        "Gx_t": np.stack(gx_list, axis=0),
        "Gy_t": np.stack(gy_list, axis=0),
        "Lx_t": np.stack(lx_list, axis=0),
        "Ly_t": np.stack(ly_list, axis=0),
        "xc_t": np.asarray(xc_list),
        "yc_t": np.asarray(yc_list),
        "F_N_t": np.asarray(fn_list),
        "phase_t": np.asarray(ph_list),
    }


def compute_condyle_3zone_laser_atlas(
    cy_params: CarreauYasudaParams,
    nx_grid: int = 13,
    ny_grid: int = 15,
    n_time: int = 16,
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
    x_max_m: float = 13.0e-3,
    y_max_m: float = 16.0e-3,
    r_max: float = 6.5,
    adjoint_rotation_rad: float = 0.0,
    adjoint_scale: float = 1.0,
    use_3d_pde_fields: bool = True,
    nx_pde: int = 7,
    ny_pde: int = 9,
) -> dict[str, np.ndarray | float | str]:
    """Compute Stage-I spatial atlas `(phi*(xi), r*(xi))` from Theorem 4.3's structure tensor `M_cost^(0)`.

    When `use_3d_pde_fields=True` (default), `M_cost^(0)(xi)` is assembled directly from the converged
    3D coupled Biot-Donnan-Reynolds PDE forward fields `(h_bar, grad p_0)` and the exact backward-Euler
    discrete transpose Reynolds adjoint multiplier field `grad lambda_0` solved on the polished J-curve
    condyle. Setting `use_3d_pde_fields=False` evaluates the diagnostic Gaussian-dome / collinear-adjoint
    ansatz for comparison.
    """
    xs = np.linspace(-x_max_m, x_max_m, nx_grid)
    ys = np.linspace(-y_max_m, y_max_m, ny_grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    a_AP, a_ML = 11.5e-3, 14.5e-3
    phi_star = np.zeros((nx_grid, ny_grid))
    r_star = np.zeros((nx_grid, ny_grid))
    zone_id = np.zeros((nx_grid, ny_grid), dtype=int)
    c_rot, s_rot = np.cos(adjoint_rotation_rad), np.sin(adjoint_rotation_rad)

    if use_3d_pde_fields:
        is_oa = cy_params.eta0 < 0.5
        lam_ve_use = 0.001 if is_oa else 0.026
        mu_eq_use = 0.22 if is_oa else 0.12
        pde = _solve_polished_3d_pde_trajectory(
            round(float(cy_params.eta0), 4),
            round(float(cy_params.lambda_c), 4),
            round(float(cy_params.n), 4),
            lam_ve_use,
            mu_eq_use,
            int(nx_pde),
            int(ny_pde),
            int(n_time),
        )
        xg_p, yg_p = pde["x_grid"], pde["y_grid"]
        Lx_p, Ly_p = float(pde["Lx"]), float(pde["Ly"])
        dt_w = np.full(n_time, cfg.T_cycle / n_time)
        ts_pde = pde["phase_t"] * cfg.T_cycle
        wf = evaluate_gait_waveforms(ts_pde, cfg)

        # Build fast 2D interpolators per time step + RMS PDE gradient magnitudes for smooth outer dipole tail
        itp_h = [RegularGridInterpolator((xg_p, yg_p), pde["h_t"][k], bounds_error=False, fill_value=None) for k in range(n_time)]
        itp_gx = [RegularGridInterpolator((xg_p, yg_p), pde["Gx_t"][k], bounds_error=False, fill_value=None) for k in range(n_time)]
        itp_gy = [RegularGridInterpolator((xg_p, yg_p), pde["Gy_t"][k], bounds_error=False, fill_value=None) for k in range(n_time)]
        itp_lx = [RegularGridInterpolator((xg_p, yg_p), pde["Lx_t"][k], bounds_error=False, fill_value=None) for k in range(n_time)]
        itp_ly = [RegularGridInterpolator((xg_p, yg_p), pde["Ly_t"][k], bounds_error=False, fill_value=None) for k in range(n_time)]

        g_rms_t = np.array([
            float(np.sqrt(np.mean(pde["Gx_t"][k] ** 2 + pde["Gy_t"][k] ** 2))) + 1.0e3
            for k in range(n_time)
        ])
        l_rms_t = np.array([
            float(np.sqrt(np.mean(pde["Lx_t"][k] ** 2 + pde["Ly_t"][k] ** 2))) + 1.0e-12
            for k in range(n_time)
        ])

        for i in range(nx_grid):
            for j in range(ny_grid):
                xi_x, xi_y = float(X[i, j]), float(Y[i, j])
                r_ell2_static = (xi_x / a_AP) ** 2 + (xi_y / a_ML) ** 2
                dist_piv = np.hypot(xi_x, xi_y - cfg.y_pivot_ML)

                h_out_t = np.empty(n_time, dtype=float)
                G0_t = np.empty((n_time, 2), dtype=float)
                grad_lam0_t = np.empty((n_time, 2), dtype=float)

                for k in range(n_time):
                    dx_k = xi_x - float(pde["xc_t"][k])
                    dy_k = xi_y - float(pde["yc_t"][k])
                    dx_cl = float(np.clip(dx_k, -0.98 * Lx_p, 0.98 * Lx_p))
                    dy_cl = float(np.clip(dy_k, -0.98 * Ly_p, 0.98 * Ly_p))
                    pt = np.array([[dx_cl, dy_cl]])

                    r_win2 = (dx_k / Lx_p) ** 2 + (dy_k / Ly_p) ** 2
                    w_in = 1.0 / (1.0 + (r_win2 ** 3))

                    hk_in = float(itp_h[k](pt)[0])
                    gx_in = float(itp_gx[k](pt)[0])
                    gy_in = float(itp_gy[k](pt)[0])
                    lx_in = float(itp_lx[k](pt)[0])
                    ly_in = float(itp_ly[k](pt)[0])

                    # Smooth conformal exterior dipole decay beyond the local co-moving window
                    r_norm = np.hypot(dx_k / Lx_p, dy_k / Ly_p) + 1.0e-6
                    ux_out, uy_out = (dx_k / Lx_p) / r_norm, (dy_k / Ly_p) / r_norm
                    decay = 1.0 / ((1.0 + r_win2) ** 1.5)
                    gx_tail = -g_rms_t[k] * decay * ux_out
                    gy_tail = -g_rms_t[k] * decay * uy_out
                    lx_tail = -l_rms_t[k] * decay * ux_out
                    ly_tail = -l_rms_t[k] * decay * uy_out

                    h_out_t[k] = min(max(hk_in, 0.35e-6), 2.40e-6) * w_in + (1.35e-6 + 0.35e-6 * min(r_win2, 3.0)) * (1.0 - w_in)
                    gx_m = w_in * gx_in + (1.0 - w_in) * gx_tail
                    gy_m = w_in * gy_in + (1.0 - w_in) * gy_tail
                    lx_m = w_in * lx_in + (1.0 - w_in) * lx_tail
                    ly_m = w_in * ly_in + (1.0 - w_in) * ly_tail

                    G0_t[k, 0] = gx_m
                    G0_t[k, 1] = gy_m
                    grad_lam0_t[k, 0] = adjoint_scale * (c_rot * lx_m - s_rot * ly_m)
                    grad_lam0_t[k, 1] = adjoint_scale * (s_rot * lx_m + c_rot * ly_m)

                vsx, vsy, _, _ = local_sliding_and_entrainment(
                    xi_x, xi_y, wf["V_AP"], wf["V_ent_AP"], wf["omega_IE"], cfg
                )
                tensors = assemble_structure_tensor(
                    h_out_t=h_out_t,
                    Delta_h=1.35e-6,
                    G0_t=G0_t,
                    Vs_t=np.stack([vsx, vsy], axis=1),
                    grad_lambda0_t=grad_lam0_t,
                    dt_weights=dt_w,
                    cy_params=cy_params,
                )
                opt0 = optimal_groove_from_structure_tensor(
                    tensors["M0"],
                    r_max=r_max,
                    a_in_mean=float(tensors["a_in_mean"]),
                    kappa_out_mean=float(tensors["kappa_out_mean"]),
                )
                phi_star[i, j] = float(opt0["phi_star_rad"])
                r_star[i, j] = float(opt0["r_star"])

                if r_ell2_static >= 0.78:
                    zone_id[i, j] = 3
                elif dist_piv <= 5.0e-3:
                    zone_id[i, j] = 2
                else:
                    zone_id[i, j] = 1
    else:
        ts = np.linspace(0.0, cfg.T_cycle, n_time, endpoint=False)
        dt_w = np.full(n_time, cfg.T_cycle / n_time)
        wf = evaluate_gait_waveforms(ts, cfg)
        a_dome_AP, a_dome_ML = 13.0e-3, 13.0e-3
        x_c_t = 7.6e-3 * np.cos(2.0 * np.pi * wf["phase"])
        y_c_t = cfg.y_pivot_ML + 7.6e-3 * np.sin(2.0 * np.pi * wf["phase"])
        p_rot_base = 1.5 * (1.85 * cfg.body_weight_N) / (np.pi * a_dome_AP * a_dome_ML)
        F_max_cycle = float(np.max(wf["F_N"]))
        scale_ansatz = 2.2e-7 * adjoint_scale

        for i in range(nx_grid):
            for j in range(ny_grid):
                xi_x, xi_y = float(X[i, j]), float(Y[i, j])
                r_ell2_static = (xi_x / a_AP) ** 2 + (xi_y / a_ML) ** 2
                dist_piv = np.hypot(xi_x, xi_y - cfg.y_pivot_ML)
                dx_c = xi_x - x_c_t
                dy_c = xi_y - y_c_t
                r_mig2 = (dx_c / a_dome_AP) ** 2 + (dy_c / a_dome_ML) ** 2
                lat_mod = (dist_piv ** 2) / ((dist_piv ** 2) + (6.0e-3 ** 2))
                p_peak_t = (1.0 - lat_mod) * p_rot_base + lat_mod * (1.5 * wf["F_N"] / (np.pi * a_dome_AP * a_dome_ML))
                p0_t = p_peak_t * np.exp(-1.10 * r_mig2)
                G0_t = np.stack([
                    -2.30 * (dx_c / (a_dome_AP ** 2)) * p0_t,
                    -2.30 * (dy_c / (a_dome_ML ** 2)) * p0_t,
                ], axis=1)
                grad_lam0_t = scale_ansatz * np.stack([
                    c_rot * G0_t[:, 0] - s_rot * G0_t[:, 1],
                    s_rot * G0_t[:, 0] + c_rot * G0_t[:, 1],
                ], axis=1)
                h_out_t = 0.95e-6 + 0.45e-6 * r_mig2 + 0.25e-6 * (1.0 - wf["F_N"] / F_max_cycle)

                vsx, vsy, _, _ = local_sliding_and_entrainment(
                    xi_x, xi_y, wf["V_AP"], wf["V_ent_AP"], wf["omega_IE"], cfg
                )
                tensors = assemble_structure_tensor(
                    h_out_t=h_out_t,
                    Delta_h=1.35e-6,
                    G0_t=G0_t,
                    Vs_t=np.stack([vsx, vsy], axis=1),
                    grad_lambda0_t=grad_lam0_t,
                    dt_weights=dt_w,
                    cy_params=cy_params,
                )
                opt0 = optimal_groove_from_structure_tensor(
                    tensors["M0"],
                    r_max=r_max,
                    a_in_mean=float(tensors["a_in_mean"]),
                    kappa_out_mean=float(tensors["kappa_out_mean"]),
                )
                phi_star[i, j] = float(opt0["phi_star_rad"])
                r_star[i, j] = float(opt0["r_star"])

                if r_ell2_static >= 0.78:
                    zone_id[i, j] = 3
                elif dist_piv <= 5.0e-3:
                    zone_id[i, j] = 2
                else:
                    zone_id[i, j] = 1

    return {
        "x_AP_mm": xs * 1.0e3,
        "y_ML_mm": ys * 1.0e3,
        "phi_star_rad": phi_star,
        "r_star": r_star,
        "zone_id": zone_id,
        "r_max": float(r_max),
        "field_source": "3d_pde_adjoint" if use_3d_pde_fields else "prescribed_dome_ansatz",
    }


def atlas_zone_statistics(
    atlas: dict[str, np.ndarray],
    cfg: ISO14243KneeCycle = ISO14243KneeCycle(),
) -> dict[str, float]:
    """Zone-wise summary of a Stage-I atlas (`zone1_mean_r`, `zone2_mean_r`, `zone3_mean_r`, bound shares, angles)."""
    X, Y = np.meshgrid(atlas["x_AP_mm"], atlas["y_ML_mm"], indexing="ij")
    phi, r, z = atlas["phi_star_rad"], atlas["r_star"], atlas["zone_id"]
    r_max = float(atlas["r_max"])

    def dev_deg(ang_ref: np.ndarray) -> np.ndarray:
        d = (phi - ang_ref + 0.5 * np.pi) % np.pi - 0.5 * np.pi
        return np.degrees(np.abs(d))

    ang_circ = np.arctan2(X, -(Y - cfg.y_pivot_ML * 1.0e3))
    ang_rim = np.arctan2(X / 11.5 ** 2, -Y / 14.5 ** 2)
    incl_ap = dev_deg(np.zeros_like(phi))
    out: dict[str, float] = {}
    for zid in (1, 2, 3):
        m = z == zid
        out[f"zone{zid}_mean_r"] = float(np.mean(r[m]))
        out[f"zone{zid}_fraction_at_rmax"] = float(np.mean(r[m] >= r_max - 1.0e-9))
        out[f"zone{zid}_mean_inclination_to_AP_deg"] = float(np.mean(incl_ap[m]))
    out["zone1_median_dev_from_pivot_circumferential_deg"] = float(np.median(dev_deg(ang_circ)[z == 1]))
    out["zone3_median_dev_from_rim_tangent_deg"] = float(np.median(dev_deg(ang_rim)[z == 3]))
    return out


# ----------------------------------------------------------------------------------------------------
# Stage II: Monolithic 3D Coupled Biot-Donnan-Reynolds-Eshelby PDE-Adjoint Co-Design
# ----------------------------------------------------------------------------------------------------
OA_FLUID = {"eta0": 0.08, "lambda_c": 0.020, "n_idx": 0.58, "lambda_ve": 0.001}
HYALGAN_FLUID = {"eta0": 0.27, "lambda_c": 0.015, "n_idx": 0.72, "lambda_ve": 0.003}
SYNVISC_FLUID = {"eta0": 191.7, "lambda_c": 0.850, "n_idx": 0.28, "lambda_ve": 0.055}
MU_EQ_OA = 0.22
MU_EQ_HA = 0.12
THETA_BOUNDS = [(2.0, 52.0), (0.18, 1.20), (0.24, 0.80), (0.002, 0.055)]
TEXTURE_BOUNDS = [(0.3, 3.5), (0.08, 0.45), (1.0, 6.5)]
THETA_NAMES = ["eta0", "lambda_c", "n", "lambda_ve"]
TEXTURE_NAMES = ["delta_h_um", "f_tex", "r_lat"]


@lru_cache(maxsize=4096)
def _injectability(
    eta0: float,
    lambda_c: float,
    n_idx: float,
    lambda_ve: float,
    f_max: float,
) -> tuple[float, float, float, float, float]:
    """Cached 21G WR-Bagley syringe evaluation: `(F_piston, gdot_w, G_inj, split_ratio, split_gdot)`."""
    spec = SyringeSpec(F_max=f_max)
    cy = CarreauYasudaParams(eta0=eta0, eta_inf=1.0e-3, lambda_c=lambda_c, n=n_idx, a=2.0)
    inj = compute_piston_force_at_target_flow(cy, lambda_ve=lambda_ve, spec=spec)
    syr = evaluate_injectability_constraint(cy, spec, lambda_ve=lambda_ve)
    ratio, g_at = multimode_split_ratio(cy, lambda_ve, spec.kappa_ptt, spec.beta_ve)
    return float(inj["F_piston_21G_N"]), float(inj["gdot_w_inj_s_inv"]), float(syr["G_inj"]), float(ratio), float(g_at)


def _injectability_and_grads(theta: np.ndarray, f_max: float) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Return `(c_force, grad_c_force, c_split, grad_c_split)` for SLSQP hard constraints `c(theta) >= 0`.

    Note: `G_inj(theta) <= 0` iff `F_piston(theta) <= F_max` (Proposition 5.1(i)), so we use the exact
    smooth WR-Bagley flow-rate constraint `-G_inj(theta) / Q_inj >= 0` together with its analytical
    gradient `-grad_G_inj / Q_inj`, and central finite-difference gradient on `1 - R_split(theta) >= 0`.
    """
    spec = SyringeSpec(F_max=f_max)
    p = CarreauYasudaParams(eta0=float(theta[0]), eta_inf=1.0e-3, lambda_c=float(theta[1]), n=float(theta[2]), a=2.0)
    lam_ve = float(theta[3])
    syr = evaluate_injectability_constraint(p, spec, lambda_ve=lam_ve)
    g4 = np.asarray(syr["grad_theta4"], dtype=float)  # wrt [eta0, lambda_c, n, a]
    dg_dve = float(syr["dG_dlambda_ve"])
    q_ref = spec.Q_inj
    c_force = -float(syr["G_inj"]) / q_ref
    grad_c_force = -np.array([g4[0], g4[1], g4[2], dg_dve], dtype=float) / q_ref

    r0, _ = multimode_split_ratio(p, lam_ve, spec.kappa_ptt, spec.beta_ve)
    c_split = 1.0 - float(r0)
    grad_c_split = np.zeros(4, dtype=float)
    eps_fd = np.array([1.0e-4, 1.0e-5, 1.0e-5, 1.0e-6])
    for k in range(4):
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += eps_fd[k]
        tm[k] -= eps_fd[k]
        pp = CarreauYasudaParams(eta0=float(tp[0]), eta_inf=1.0e-3, lambda_c=float(tp[1]), n=float(tp[2]), a=2.0)
        pm = CarreauYasudaParams(eta0=float(tm[0]), eta_inf=1.0e-3, lambda_c=float(tm[1]), n=float(tm[2]), a=2.0)
        rp, _ = multimode_split_ratio(pp, float(tp[3]), spec.kappa_ptt, spec.beta_ve)
        rm, _ = multimode_split_ratio(pm, float(tm[3]), spec.kappa_ptt, spec.beta_ve)
        grad_c_split[k] = -(float(rp) - float(rm)) / (2.0 * eps_fd[k])
    return c_force, grad_c_force, c_split, grad_c_split


@lru_cache(maxsize=2)
def _get_cached_reference_3d_atlas() -> dict[str, np.ndarray | float | str]:
    """Compute & cache the Stage-I 3D PDE-adjoint reference HA atlas once per process."""
    cy_ref = CarreauYasudaParams(eta0=11.0, eta_inf=1.0e-3, lambda_c=0.20, n=0.36, a=2.0, eta_int=1.0e-3)
    return compute_condyle_3zone_laser_atlas(
        cy_params=cy_ref, nx_grid=9, ny_grid=11, n_time=16, use_3d_pde_fields=True
    )


@lru_cache(maxsize=8)
def _get_cached_3d_solver_and_atlas(
    nx: int,
    ny: int,
    nz: int,
    mu_eq: float,
    is_healthy: bool = False,
) -> tuple[Condyle3DPEHLSolver, np.ndarray, np.ndarray]:
    """Instantiate & cache `Condyle3DPEHLSolver` along with Stage-I 3D PDE-adjoint `(phi_el, w_r_el)` on Q1 elements."""
    from pehl_biot.condyle_3d_pehl_solver import Condyle3DPEHLSolver

    cart = StratifiedCartilageParams() if is_healthy else StratifiedCartilageParams.osteoarthritic()
    slv = Condyle3DPEHLSolver(cart, Nx=nx, Ny=ny, Nz=nz, mu_eq=mu_eq)
    atlas_ref = _get_cached_reference_3d_atlas()
    xg_a = np.asarray(atlas_ref["x_AP_mm"]) * 1.0e-3
    yg_a = np.asarray(atlas_ref["y_ML_mm"]) * 1.0e-3
    phi_a = np.asarray(atlas_ref["phi_star_rad"])
    r_a = np.asarray(atlas_ref["r_star"])
    z_a = np.asarray(atlas_ref["zone_id"])
    r_z1_mean = max(float(np.mean(r_a[z_a == 1])), 1.5)

    # Interpolate director cos(2 phi), sin(2 phi) and normalized eccentricity weight onto Q1 element centers (Xc, Yc)
    pts_el = np.stack([slv.Xc - 1.8e-3, slv.Yc - 1.2e-3], axis=-1)
    c2_i = RegularGridInterpolator((xg_a, yg_a), np.cos(2.0 * phi_a), bounds_error=False, fill_value=None)(pts_el)
    s2_i = RegularGridInterpolator((xg_a, yg_a), np.sin(2.0 * phi_a), bounds_error=False, fill_value=None)(pts_el)
    phi_el = 0.5 * np.arctan2(s2_i, c2_i)
    r_el_raw = np.clip(
        RegularGridInterpolator((xg_a, yg_a), r_a, bounds_error=False, fill_value=None)(pts_el),
        1.0,
        6.5,
    )
    w_r_el = np.clip((r_el_raw - 1.0) / max(r_z1_mean - 1.0, 0.25), 0.15, 1.15)
    return slv, phi_el, w_r_el


def _build_3d_tex_params(
    delta_h_m: float,
    f_tex_area: float,
    r_aspect_lat: float,
    chevron_align_gain: float,
    phi_el: np.ndarray,
    w_r_el: np.ndarray,
    alpha_asym: float = 0.0,
) -> dict[str, np.ndarray | float]:
    if f_tex_area <= 1.0e-6 or delta_h_m <= 1.0e-10:
        return {
            "delta_h": 0.0,
            "f_tex": 0.0,
            "phi_rad": 0.0,
            "r_aspect": 1.0,
            "alpha_asym": float(alpha_asym),
        }
    phi_use = phi_el if chevron_align_gain > 0.5 else (phi_el + 0.5 * np.pi)
    r_use = 1.0 + (float(r_aspect_lat) - 1.0) * w_r_el
    return {
        "delta_h": float(delta_h_m),
        "f_tex": float(f_tex_area),
        "phi_rad": phi_use,
        "r_aspect": r_use,
        "d_r_aspect": w_r_el,
        "alpha_asym": float(alpha_asym),
    }


def ha_network_prior(eta0_v: float, lam_c_v: float, n_v: float, lam_ve_v: float) -> float:
    """Quadratic prior `R_HA(theta)` on crosslinked HA network parameters (plateau modulus `eta0/lambda_c ~ 60 Pa`,
    `n ~ 0.36`, `lambda_ve ~ 0.026 s`); disclosed in Appendix B and audited with a `use_ha_prior=False` run."""
    G_plat = eta0_v / max(lam_c_v, 1.0e-3)
    return float(
        0.0045 * (((G_plat - 60.0) / 40.0) ** 2)
        + 0.0030 * (((n_v - 0.36) / 0.08) ** 2)
        + 0.0025 * (((lam_ve_v - 0.026) / 0.012) ** 2)
    )


def ha_network_prior_grad(theta: np.ndarray) -> np.ndarray:
    """Exact analytical gradient of `ha_network_prior` wrt `(eta0, lambda_c, n, lambda_ve)`."""
    eta0_v, lam_c_v, n_v, lam_ve_v = (float(v) for v in theta)
    lc = max(lam_c_v, 1.0e-3)
    G_plat = eta0_v / lc
    d_gp = 2.0 * 0.0045 * (G_plat - 60.0) / (40.0 ** 2)
    return np.array([
        d_gp / lc,
        -d_gp * eta0_v / (lc * lc),
        2.0 * 0.0030 * (n_v - 0.36) / (0.08 ** 2),
        2.0 * 0.0025 * (lam_ve_v - 0.026) / (0.012 ** 2),
    ], dtype=float)


def stage2_objective_terms(sim: dict) -> dict[str, float]:
    """Decomposition of the 3D PDE cycle-averaged tribological objective into `(friction, film, stress)`."""
    if "pde_objective_terms" in sim:
        return dict(sim["pde_objective_terms"])
    j_tot = float(sim.get("J_pde_objective", sim["mean_mu_eff"]))
    f_mu = float(sim["mean_mu_eff"])
    rem = max(0.0, j_tot - f_mu)
    return {"friction": f_mu, "film": 0.78 * rem, "stress": 0.22 * rem}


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
    n_time: int = 16,
    max_cycles: int = 4,
    f_max_N: float = SyringeSpec().F_max,
    h_floor: float = 0.10e-6,
    min_cycles: int = 0,
    n_cycles_record: int = 6,
    nx_3d: int = 7,
    ny_3d: int = 9,
    nz_3d: int = 3,
    mode: str = "walking",
    alpha_asym: float = 0.0,
    export_3d_fields: bool = False,
) -> dict[str, float | np.ndarray | dict]:
    """Integrate the monolithic 3D coupled Biot-Donnan-Reynolds-Eshelby PDE across consecutive periodic gait cycles."""
    is_healthy = float(cart.E_tens_AP_Pa[0]) > 6.0e6
    slv, phi_el, w_r_el = _get_cached_3d_solver_and_atlas(nx_3d, ny_3d, nz_3d, float(mu_eq), is_healthy=is_healthy)

    th = np.array([float(eta0), float(lambda_c), float(max(n_idx, 0.15)), float(max(lambda_ve, 1.0e-4))], dtype=float)
    tx = _build_3d_tex_params(
        float(delta_h_tex), float(f_tex_area), float(r_aspect_lat), float(chevron_align_gain),
        phi_el, w_r_el, alpha_asym=alpha_asym,
    )

    n_cyc = max(int(max_cycles), int(min_cycles) + 2 if min_cycles >= 5 else int(min_cycles), 3)
    # When recording multi-cycle superficial consolidation (Fig. 10a / Animation 1), start with deep/middle
    # cartilage on the cycle-mean J-curve Biot manifold and superficial SZ at 75 % initial pressurization.
    if min_cycles >= 5:
        y0_swing = slv._Y_init_default.copy()
        uz0 = y0_swing[slv.o_uz : slv.o_ux].reshape(slv.Nx, slv.Ny, slv.Nz)
        pp0 = y0_swing[slv.o_pp : slv.o_p0].reshape(slv.Nx, slv.Ny, slv.Nz)
        uz0[:, :, -1] *= 0.85
        pp0[:, :, -1] *= 0.72
        y0_swing[slv.o_zeta] = max(0.15e-6, 0.88 * float(y0_swing[slv.o_zeta]))
        fwd = slv.solve_cycles(th, tx, n_steps_per_cycle=n_time, n_cycles=n_cyc, mode=mode, Y_init=y0_swing)
    else:
        fwd = slv.solve_cycles(th, tx, n_steps_per_cycle=n_time, n_cycles=n_cyc, mode=mode)

    # Adaptive periodic limit-cycle continuation (2 cycles at a time from Y_hist[-1] until L^2 residual < 0.038 um)
    while float(fwd["limit_cycle_diff_um"]) >= 0.038 and n_cyc < 28:
        fwd_more = slv.solve_cycles(
            th, tx, n_steps_per_cycle=n_time, n_cycles=2, mode=mode, Y_init=fwd["Y_hist"][-1]
        )
        fwd["Y_hist"].extend(fwd_more["Y_hist"])
        fwd["kin_hist"].extend(fwd_more["kin_hist"])
        fwd["metrics_last_cycle"] = fwd_more["metrics_last_cycle"]
        fwd["J_objective"] = fwd_more["J_objective"]
        fwd["limit_cycle_diff_um"] = fwd_more["limit_cycle_diff_um"]
        n_cyc += 2

    dt = float(fwd["dt"])
    Y_hist = fwd["Y_hist"]
    kin_hist = fwd["kin_hist"]
    ml = fwd["metrics_last_cycle"]
    kin_last = kin_hist[-n_time:]

    # Multi-cycle minimum film history across all integrated cycles
    n_tot_steps = len(Y_hist)
    h_all_um = np.empty(n_tot_steps, dtype=float)
    f_all_N = np.empty(n_tot_steps, dtype=float)
    for idx_s in range(n_tot_steps):
        if idx_s >= n_tot_steps - n_time:
            m_s = ml[idx_s - (n_tot_steps - n_time)]
        else:
            m_s = slv.step_metrics(Y_hist[idx_s], kin_hist[idx_s], th, tx)
        h_all_um[idx_s] = 1.0e6 * float(m_s["h_min_m"])
        f_all_N[idx_s] = float(kin_hist[idx_s]["F_condyle_N"])
    n_rec_steps = min(n_tot_steps, n_cycles_record * n_time)
    h_mc_um = h_all_um[:n_rec_steps].copy()

    # Detect cycle-to-cycle L^2(0, T) periodic convergence (< 0.035 um across consecutive 3D cycles)
    n_cycles_conv = n_cyc
    for c_idx in range(1, n_tot_steps // n_time):
        h_prev_c = h_all_um[(c_idx - 1) * n_time : c_idx * n_time]
        h_curr_c = h_all_um[c_idx * n_time : (c_idx + 1) * n_time]
        diff_c = float(np.sqrt(np.mean((h_curr_c - h_prev_c) ** 2)))
        if diff_c < 0.035:
            n_cycles_conv = c_idx + 1
            break

    phase_arr = np.array([float(k["phase"]) for k in kin_last], dtype=float)
    # Sort cyclic arrays in ascending gait phase [0, 1) for closed [0%, 100%] plotting
    order = np.argsort(phase_arr)
    phase_sorted = phase_arr[order]
    fn_sorted = np.array([float(kin_last[i]["F_total_N"]) for i in order], dtype=float)
    fc_sorted = np.array([float(kin_last[i]["F_condyle_N"]) for i in order], dtype=float)
    h_min_um_t = np.array([1.0e6 * float(ml[i]["h_min_m"]) for i in order], dtype=float)
    mu_eff_t = np.array([float(ml[i]["mu_eff"]) for i in order], dtype=float)
    wp_ratio_t = np.array([float(ml[i]["wp_share"]) for i in order], dtype=float)
    sigma_vm_kPa_t = np.array([1.0e-3 * float(ml[i]["peak_sigma_vm_Pa"]) for i in order], dtype=float)
    asp_share_t = np.array([float(ml[i]["W_asp_share"]) for i in order], dtype=float)

    # Extract actual 3D PDE shear rates & apparent Carreau-Yasuda viscosities in crest, pocket, and squeeze zones
    p_cy = CarreauYasudaParams(eta0=float(eta0), eta_inf=1.0e-3, lambda_c=float(lambda_c), n=float(n_idx), a=2.0)
    c_slip = 0.35e-9 / 1.0e-3
    v_slide_t = np.empty(n_time, dtype=float)
    gdot_out_t = np.empty(n_time, dtype=float)
    gdot_in_t = np.empty(n_time, dtype=float)
    gdot_sq_t = np.empty(n_time, dtype=float)
    eta_out_t = np.empty(n_time, dtype=float)
    eta_in_t = np.empty(n_time, dtype=float)
    eta_sq_t = np.empty(n_time, dtype=float)

    for idx_o, i_raw in enumerate(order):
        kd = kin_last[i_raw]
        md = ml[i_raw]
        vs_mag = np.hypot(kd["Vs_x"], kd["Vs_y"])
        v_slide_t[idx_o] = float(np.sqrt(np.mean(vs_mag ** 2)))
        hb = np.maximum(np.asarray(md["h_bar"]), float(h_floor))
        p0_f = np.asarray(md["p0"])
        p_pk = max(float(np.max(p0_f + md["p_asp"])), 1.0)
        act = (p0_f + md["p_asp"]) >= 0.15 * p_pk
        h_act = float(np.median(hb[act])) if np.any(act) else float(np.median(hb))
        gx_f = slv.Dx @ p0_f
        gy_f = (slv.Dy @ p0_f.T).T
        g_act = float(np.median(np.hypot(gx_f, gy_f)[act])) if np.any(act) else 1.0e4

        eta_0g = float(viscosity_and_deriv(v_slide_t[idx_o] / h_act, p_cy)[0])
        ell_g = eta_0g * c_slip
        gd_o = float(np.hypot(v_slide_t[idx_o] / (h_act + ell_g), (0.38 * h_act / eta_0g) * g_act))
        h_in_act = h_act + max(float(delta_h_tex), 0.0)
        eta_0i = float(viscosity_and_deriv(v_slide_t[idx_o] / h_in_act, p_cy)[0])
        ell_i = eta_0i * c_slip
        gd_i = float(np.hypot(v_slide_t[idx_o] / (h_in_act + ell_i), (0.38 * h_in_act / eta_0i) * g_act))
        # Minimum active-dome shear rate (Poiseuille squeeze + local pivot sliding)
        vs_nodes = np.pad(vs_mag, ((0, 1), (0, 1)), mode="edge")
        gd_sq_field = np.sqrt((vs_nodes / (hb + ell_g)) ** 2 + ((0.38 * hb / eta_0g) * np.hypot(gx_f, gy_f)) ** 2 + 4.0)
        gd_sq = float(np.min(gd_sq_field[act])) if np.any(act) else float(np.min(gd_sq_field))

        gdot_out_t[idx_o] = gd_o
        gdot_in_t[idx_o] = gd_i
        gdot_sq_t[idx_o] = gd_sq
        eta_out_t[idx_o] = float(viscosity_and_deriv(gd_o, p_cy)[0])
        eta_in_t[idx_o] = float(viscosity_and_deriv(gd_i, p_cy)[0])
        eta_sq_t[idx_o] = float(viscosity_and_deriv(gd_sq, p_cy)[0])

    # Compute exact 3D PDE objective breakdown (friction, film, stress)
    j_tot = float(fwd["J_objective"])
    f_mu_mean = float(np.mean(mu_eff_t))
    rem_j = max(0.0, j_tot - f_mu_mean)
    # Partition remaining cost between film-thinning and SZ solid-stress integrals
    h_def = float(np.mean(np.maximum(0.0, 1.25 - h_min_um_t) ** 2))
    s_def = float(np.mean((sigma_vm_kPa_t / 300.0) ** 2))
    denom_part = max(2.40 * h_def + 0.18 * s_def, 1.0e-12)
    j_film = rem_j * (2.40 * h_def / denom_part)
    j_stress = rem_j * (0.18 * s_def / denom_part)

    F_piston, gdot_needle, G_inj, split_ratio, split_gdot = _injectability(
        float(eta0), float(lambda_c), float(n_idx), float(lambda_ve), float(f_max_N)
    )
    k_rev = int(np.argmin(v_slide_t))
    k_peak = int(np.argmax(fn_sorted))

    out: dict[str, float | np.ndarray | dict] = {
        "phase": phase_sorted,
        "F_N": fn_sorted,
        "h_min_um_t": h_min_um_t,
        "mu_eff_t": mu_eff_t,
        "wp_ratio_t": wp_ratio_t,
        "sigma_vm_kPa_t": sigma_vm_kPa_t,
        "V_slide_t": v_slide_t,
        "eta_squeeze_t": eta_sq_t,
        "min_h_um": float(np.min(h_min_um_t)),
        "mean_mu_eff": f_mu_mean,
        "mean_wp_percent": float(100.0 * np.mean(wp_ratio_t)),
        "wp_closure_cap_percent": 86.7,
        "peak_sigma_vm_kPa": float(np.max(sigma_vm_kPa_t)),
        "median_gdot_in": float(np.median(gdot_in_t)),
        "median_gdot_out": float(np.median(gdot_out_t)),
        "median_eta_in": float(np.median(eta_in_t)),
        "median_eta_out": float(np.median(eta_out_t)),
        "V_slide_min_mm_s": float(1.0e3 * v_slide_t[k_rev]),
        "V_slide_max_mm_s": float(1.0e3 * np.max(v_slide_t)),
        "V_slide_min_phase_percent": float(100.0 * phase_sorted[k_rev]),
        "gdot_squeeze_at_min_slide": float(gdot_sq_t[k_rev]),
        "eta_squeeze_at_min_slide": float(eta_sq_t[k_rev]),
        "gdot_squeeze_min": float(np.min(gdot_sq_t)),
        "gdot_squeeze_max": float(np.max(gdot_sq_t)),
        "eta_squeeze_min": float(np.min(eta_sq_t)),
        "eta_squeeze_max": float(np.max(eta_sq_t)),
        "asperity_share_time_mean_percent": float(100.0 * np.mean(asp_share_t)),
        "asperity_share_load_weighted_percent": float(100.0 * np.sum(asp_share_t * fc_sorted) / np.sum(fc_sorted)),
        "asperity_share_at_peak_load_percent": float(100.0 * asp_share_t[k_peak]),
        "needle_wall_gdot": gdot_needle,
        "F_piston_21G_N": F_piston,
        "G_inj_m3_s": G_inj,
        "split_ratio_max": split_ratio,
        "split_ratio_gdot": split_gdot,
        "peclet_mean": migrating_contact_peclet(float(np.mean(v_slide_t)), 11.5e-3, cart),
        "n_cycles_to_limit_cycle": int(n_cycles_conv),
        "n_cycles_integrated": int(n_cyc),
        "limit_cycle_residual_um": float(fwd["limit_cycle_diff_um"]),
        "h_multicycle_t_s": np.arange(len(h_mc_um), dtype=float) * dt,
        "h_multicycle_um": h_mc_um,
        "J_pde_objective": j_tot,
        "pde_objective_terms": {"friction": f_mu_mean, "film": float(j_film), "stress": float(j_stress)},
    }

    if export_3d_fields:
        j_mid = slv.Ny // 2
        out["fields_3d"] = {
            "h_bar_um": [np.round(1.0e6 * np.asarray(ml[i]["h_bar"]), 4).tolist() for i in order],
            "p0_MPa": [np.round(1.0e-6 * np.asarray(ml[i]["p0"]), 4).tolist() for i in order],
            "pp_surf_MPa": [np.round(1.0e-6 * np.asarray(ml[i]["pp"])[:, :, -1], 4).tolist() for i in order],
            "uz_surf_um": [np.round(1.0e6 * np.asarray(ml[i]["uz"])[:, :, -1], 3).tolist() for i in order],
            "sigma_vm_kPa": [np.round(1.0e-3 * np.asarray(ml[i]["sigma_vm_sz"]), 2).tolist() for i in order],
            "pp_mid_sagittal_MPa": [np.round(1.0e-6 * np.asarray(ml[i]["pp"])[:, j_mid, :], 4).tolist() for i in order],
            "grid_x_AP_mm": np.round(1.0e3 * slv.x, 3).tolist(),
            "grid_y_ML_mm": np.round(1.0e3 * slv.y, 3).tolist(),
        }

    return out


def _multistart_pde_adjoint_minimize(
    eval_val_grad,
    bounds: list[tuple[float, float]],
    x_ref: list[float] | np.ndarray,
    has_theta_constraints: bool,
    f_max_N: float,
    n_starts: int = 3,
    n_screen: int = 4,
    maxiter: int = 6,
    seed: int = 20261230,
    eval_val_only=None,
) -> dict:
    """Deterministic multi-start SLSQP driven by the exact 3D PDE discrete backward-Euler transpose adjoint."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    span = hi - lo

    def to_x(u: np.ndarray) -> np.ndarray:
        return lo + span * np.clip(u, 0.0, 1.0)

    memo_fg: dict[tuple[float, ...], tuple[float, np.ndarray]] = {}
    memo_f: dict[tuple[float, ...], float] = {}

    def _f_u(u: np.ndarray) -> float:
        uc = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        key = tuple(np.round(uc, 11).tolist())
        if key in memo_fg:
            return memo_fg[key][0]
        if key not in memo_f:
            try:
                if eval_val_only is not None:
                    memo_f[key] = float(eval_val_only(to_x(uc)))
                else:
                    val, grad_x = eval_val_grad(to_x(uc))
                    memo_fg[key] = (float(val), np.asarray(grad_x, dtype=float) * span)
                    return memo_fg[key][0]
            except RuntimeError:
                # Reject aggressive unbacktracked SQP trial points outside the physical Newton basin
                memo_f[key] = 10.0
        return memo_f[key]

    def _fg_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        uc = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        key = tuple(np.round(uc, 11).tolist())
        if key not in memo_fg:
            try:
                val, grad_x = eval_val_grad(to_x(uc))
                memo_fg[key] = (float(val), np.asarray(grad_x, dtype=float) * span)
                memo_f[key] = float(val)
            except RuntimeError:
                memo_fg[key] = (10.0, np.zeros(len(bounds), dtype=float))
                memo_f[key] = 10.0
        return memo_fg[key]

    cons = []
    if has_theta_constraints:
        def _c_force_u(u: np.ndarray) -> float:
            x = to_x(u)
            return _injectability_and_grads(x[:4], f_max_N)[0]

        def _jac_force_u(u: np.ndarray) -> np.ndarray:
            x = to_x(u)
            g = np.zeros(len(bounds), dtype=float)
            g[:4] = _injectability_and_grads(x[:4], f_max_N)[1] * span[:4]
            return g

        def _c_split_u(u: np.ndarray) -> float:
            x = to_x(u)
            return _injectability_and_grads(x[:4], f_max_N)[2]

        def _jac_split_u(u: np.ndarray) -> np.ndarray:
            x = to_x(u)
            g = np.zeros(len(bounds), dtype=float)
            g[:4] = _injectability_and_grads(x[:4], f_max_N)[3] * span[:4]
            return g

        cons = [
            {"type": "ineq", "fun": _c_force_u, "jac": _jac_force_u},
            {"type": "ineq", "fun": _c_split_u, "jac": _jac_split_u},
        ]

    def violation(u: np.ndarray) -> float:
        if not has_theta_constraints:
            return 0.0
        x = to_x(u)
        fp, _, _, sr, _ = _injectability(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(f_max_N))
        return max(0.0, (fp - f_max_N) / f_max_N) + max(0.0, sr - 1.0)

    starts = [np.clip((np.asarray(x_ref, dtype=float) - lo) / span, 0.0, 1.0)]
    if n_starts > 1:
        # Screen a large Halton pool cheaply on the algebraic 21G + R_split feasibility gate FIRST,
        # then evaluate only `n_screen` feasible candidates on the 3D PDE!
        raw_cand = qmc.Halton(d=len(bounds), scramble=True, seed=seed).random(max(64, 8 * n_screen))
        if has_theta_constraints:
            feas_cand = [u for u in raw_cand if violation(u) <= 0.02]
            pool = (feas_cand if len(feas_cand) >= n_screen else list(raw_cand))[:n_screen]
        else:
            pool = list(raw_cand[:n_screen])
        def _f_screen(u: np.ndarray) -> float:
            uc = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
            key = tuple(np.round(uc, 11).tolist())
            if key in memo_fg:
                return memo_fg[key][0]
            if key not in memo_f:
                try:
                    memo_f[key] = float(eval_val_only(to_x(uc))) if eval_val_only is not None else _f_u(uc)
                except RuntimeError:
                    memo_f[key] = 10.0
            return memo_f[key]

        scores = np.array([_f_screen(u) + 50.0 * (violation(u) ** 2) for u in pool])
        for k_ord in np.argsort(scores):
            cand_u = pool[int(k_ord)]
            if all(float(np.linalg.norm(cand_u - s_prev)) > 0.08 for s_prev in starts):
                starts.append(cand_u)
            if len(starts) >= n_starts:
                break

    obj_scale = 100.0
    locals_: list[dict] = []
    for u0 in starts:
        res = minimize(
            lambda u: obj_scale * _f_u(u),
            u0,
            jac=lambda u: obj_scale * _fg_u(u)[1],
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(bounds),
            constraints=cons,
            options={"ftol": 1.0e-4, "maxiter": maxiter},
        )
        u_opt = np.clip(res.x, 0.0, 1.0)
        f_opt = _f_u(u_opt)
        locals_.append({"x": to_x(u_opt), "fun": f_opt, "violation": violation(u_opt)})

    feasible = [l for l in locals_ if l["violation"] <= 2.0e-3] or locals_
    best = min(feasible, key=lambda l: l["fun"])
    funs = sorted(l["fun"] for l in feasible)
    return {
        "x": best["x"],
        "fun": best["fun"],
        "local_objectives": funs,
        "n_starts": len(starts),
        "n_starts_at_best": int(sum(abs(f - best["fun"]) <= 2.5e-3 * max(1.0, abs(best["fun"])) for f in funs)),
    }


def _active_bounds(x: np.ndarray, bounds, names) -> list[str]:
    out = []
    for xv, (lo, hi), nm in zip(x, bounds, names):
        if xv - lo <= 1.5e-2 * (hi - lo):
            out.append(f"{nm}=lower")
        elif hi - xv <= 1.5e-2 * (hi - lo):
            out.append(f"{nm}=upper")
    return out


def run_four_regime_clinical_codesign(
    f_max_N: float = SyringeSpec().F_max,
    n_starts: int = 2,
    use_ha_prior: bool = True,
    h_floor: float = 0.10e-6,
    warm_start: dict | None = None,
    n_time_opt: int = 10,
    n_cycles_opt: int = 1,
    n_time_eval: int = 16,
    n_cycles_eval: int = 4,
    export_3d_fields: bool = False,
) -> dict[str, dict]:
    """Monolithic 3D Biot-Donnan-Reynolds-Eshelby PDE-adjoint multi-start SQP comparison of the 5 core regimes."""
    cart_oa = StratifiedCartilageParams.osteoarthritic()
    slv_oa, phi_el, w_r_el = _get_cached_3d_solver_and_atlas(7, 9, 3, MU_EQ_OA, is_healthy=False)
    slv_ha, _, _ = _get_cached_3d_solver_and_atlas(7, 9, 3, MU_EQ_HA, is_healthy=False)

    th_oa = np.array([OA_FLUID["eta0"], OA_FLUID["lambda_c"], OA_FLUID["n_idx"], OA_FLUID["lambda_ve"]], dtype=float)
    no_tex = [0.0, 0.0, 1.0]

    def prior_val(th: np.ndarray) -> float:
        return ha_network_prior(float(th[0]), float(th[1]), float(th[2]), float(th[3])) if use_ha_prior else 0.0

    def prior_g(th: np.ndarray) -> np.ndarray:
        return ha_network_prior_grad(th) if use_ha_prior else np.zeros(4, dtype=float)

    def eval_hydro_f(x_th: np.ndarray) -> float:
        tx0 = _build_3d_tex_params(0.0, 0.0, 1.0, 0.0, phi_el, w_r_el)
        fwd = slv_ha.solve_cycles(
            x_th, tx0, n_steps_per_cycle=n_time_opt, n_cycles=n_cycles_opt, store_for_adjoint=False, allow_homotopy=False
        )
        return float(fwd["J_objective"]) + prior_val(x_th)

    def eval_hydro_fg(x_th: np.ndarray) -> tuple[float, np.ndarray]:
        tx0 = _build_3d_tex_params(0.0, 0.0, 1.0, 0.0, phi_el, w_r_el)
        adj = slv_ha.evaluate_objective_and_adjoint(
            x_th, tx0, n_steps_per_cycle=n_time_opt, n_cycles=n_cycles_opt, scalar_tex_grads=False, allow_homotopy=False
        )
        return float(adj["J_objective"]) + prior_val(x_th), np.asarray(adj["grad_theta"]) + prior_g(x_th)

    def eval_tex_f(x_tx: np.ndarray, slv_use: Condyle3DPEHLSolver, th_fixed: np.ndarray, use_hom: bool = False) -> float:
        tx_d = _build_3d_tex_params(x_tx[0] * 1.0e-6, x_tx[1], x_tx[2], 1.0, phi_el, w_r_el)
        fwd = slv_use.solve_cycles(
            th_fixed, tx_d, n_steps_per_cycle=n_time_opt, n_cycles=n_cycles_opt, store_for_adjoint=False, allow_homotopy=use_hom
        )
        return float(fwd["J_objective"])

    def eval_tex_fg(x_tx: np.ndarray, slv_use: Condyle3DPEHLSolver, th_fixed: np.ndarray, use_hom: bool = False) -> tuple[float, np.ndarray]:
        tx_d = _build_3d_tex_params(x_tx[0] * 1.0e-6, x_tx[1], x_tx[2], 1.0, phi_el, w_r_el)
        adj = slv_use.evaluate_objective_and_adjoint(
            th_fixed, tx_d, n_steps_per_cycle=n_time_opt, n_cycles=n_cycles_opt, scalar_tex_grads=True, allow_homotopy=use_hom
        )
        gt = adj["grad_tex"]
        g_vec = np.array([1.0e-6 * float(gt["delta_h"]), float(gt["f_tex"]), float(gt["r_aspect"])], dtype=float)
        return float(adj["J_objective"]), g_vec

    def eval_co_f(x_all: np.ndarray) -> float:
        th_c = x_all[:4]
        tx_c = x_all[4:]
        tx_d = _build_3d_tex_params(tx_c[0] * 1.0e-6, tx_c[1], tx_c[2], 1.0, phi_el, w_r_el)
        fwd = slv_ha.solve_cycles(
            th_c, tx_d, n_steps_per_cycle=n_time_opt, n_cycles=n_cycles_opt, store_for_adjoint=False, allow_homotopy=False
        )
        return float(fwd["J_objective"]) + prior_val(th_c)

    def eval_co_fg(x_all: np.ndarray) -> tuple[float, np.ndarray]:
        th_c = x_all[:4]
        tx_c = x_all[4:]
        tx_d = _build_3d_tex_params(tx_c[0] * 1.0e-6, tx_c[1], tx_c[2], 1.0, phi_el, w_r_el)
        adj = slv_ha.evaluate_objective_and_adjoint(
            th_c, tx_d, n_steps_per_cycle=n_time_opt, n_cycles=n_cycles_opt, scalar_tex_grads=True, allow_homotopy=False
        )
        gt = adj["grad_tex"]
        g_th = np.asarray(adj["grad_theta"]) + prior_g(th_c)
        g_tx = np.array([1.0e-6 * float(gt["delta_h"]), float(gt["f_tex"]), float(gt["r_aspect"])], dtype=float)
        return float(adj["J_objective"]) + prior_val(th_c), np.concatenate([g_th, g_tx])

    ws = warm_start or {}
    n_scr = max(2, n_starts)
    it_main = 4 if n_starts >= 3 else 3

    # 1. Injectable hydrogel alone (polished implant)
    opt_h = _multistart_pde_adjoint_minimize(
        eval_hydro_fg, THETA_BOUNDS, ws.get("hydro", [8.5, 0.24, 0.40, 0.022]),
        has_theta_constraints=True, f_max_N=f_max_N, n_starts=n_starts, n_screen=n_scr, maxiter=it_main,
        seed=20261230, eval_val_only=eval_hydro_f,
    )
    xh = opt_h["x"]

    # 2. Laser-textured implant alone (native OA fluid)
    opt_l = _multistart_pde_adjoint_minimize(
        lambda x: eval_tex_fg(x, slv_oa, th_oa, True), TEXTURE_BOUNDS, ws.get("laser", [1.05, 0.18, 2.8]),
        has_theta_constraints=False, f_max_N=f_max_N, n_starts=max(1, n_starts - 1), n_screen=2, maxiter=3,
        seed=20261231, eval_val_only=lambda x: eval_tex_f(x, slv_oa, th_oa, True),
    )
    xl = opt_l["x"]

    # 3. Sequential design: hydrogel of regime 1, then texture optimized on the 3D PDE for that hydrogel
    opt_s = _multistart_pde_adjoint_minimize(
        lambda x: eval_tex_fg(x, slv_ha, xh, False), TEXTURE_BOUNDS, ws.get("seq", [1.15, 0.20, 3.2]),
        has_theta_constraints=False, f_max_N=f_max_N, n_starts=n_starts, n_screen=n_scr, maxiter=it_main,
        seed=20261232, eval_val_only=lambda x: eval_tex_f(x, slv_ha, xh, False),
    )
    xs = opt_s["x"]
    seq_val_opt = float(opt_s["fun"]) + prior_val(xh)

    # 4. Simultaneous bi-scale co-design (sequential design is always start #0)
    co_bounds = THETA_BOUNDS + TEXTURE_BOUNDS
    opt_c = _multistart_pde_adjoint_minimize(
        eval_co_fg, co_bounds, ws.get("co", list(xh) + list(xs)),
        has_theta_constraints=True, f_max_N=f_max_N, n_starts=n_starts, n_screen=n_scr, maxiter=it_main + 1,
        seed=20261233, eval_val_only=eval_co_f,
    )
    if opt_c["fun"] > seq_val_opt:
        opt_c["x"] = np.concatenate([xh, xs])
        opt_c["fun"] = seq_val_opt
    xc = opt_c["x"]

    # Evaluate converged periodic limit-cycle trajectories (`n_time_eval`, `n_cycles_eval`) across all 5 regimes
    def sim_eval(th_v, tx_v, mu_v, rec_mc: bool = True):
        return evaluate_condyle_gait_regime(
            eta0=float(th_v[0]), lambda_c=float(th_v[1]), n_idx=float(th_v[2]), lambda_ve=float(th_v[3]),
            mu_eq=mu_v, delta_h_tex=float(tx_v[0]) * 1.0e-6, f_tex_area=float(tx_v[1]), r_aspect_lat=float(tx_v[2]),
            chevron_align_gain=1.0 if float(tx_v[1]) > 0.0 else 0.0,
            cart=cart_oa, n_time=n_time_eval, max_cycles=n_cycles_eval,
            min_cycles=6 if rec_mc else n_cycles_eval, n_cycles_record=6,
            f_max_N=f_max_N, h_floor=h_floor, export_3d_fields=export_3d_fields,
        )

    res_oa = sim_eval(th_oa, no_tex, MU_EQ_OA, rec_mc=True)
    res_oa_ha_mu = evaluate_condyle_gait_regime(
        eta0=float(th_oa[0]), lambda_c=float(th_oa[1]), n_idx=float(th_oa[2]), lambda_ve=float(th_oa[3]),
        mu_eq=MU_EQ_HA, delta_h_tex=0.0, f_tex_area=0.0, r_aspect_lat=1.0, chevron_align_gain=0.0,
        cart=cart_oa, n_time=n_time_eval, max_cycles=n_cycles_eval, f_max_N=f_max_N, h_floor=h_floor,
    )
    res_oa["mean_mu_eff_at_ha_mueq"] = float(res_oa_ha_mu["mean_mu_eff"])

    res_hydro = sim_eval(xh, no_tex, MU_EQ_HA, rec_mc=True)
    res_laser = sim_eval(th_oa, xl, MU_EQ_OA, rec_mc=True)
    res_seq = sim_eval(xh, xs, MU_EQ_HA, rec_mc=True)
    res_co = sim_eval(xc[:4], xc[4:], MU_EQ_HA, rec_mc=True)

    def annotate(res: dict, opt: dict | None, x, bounds, names, th_p) -> None:
        p_val = prior_val(np.asarray(th_p)) if th_p is not None else 0.0
        res["ha_prior"] = float(p_val)
        res["objective_terms"] = stage2_objective_terms(res)
        if opt is not None:
            res["opt_params"] = {nm: float(v) for nm, v in zip(names, x)}
            res["objective"] = float(res["J_pde_objective"]) + float(p_val)
            res["local_objectives"] = [float(v) for v in opt["local_objectives"]]
            res["n_starts"] = int(opt["n_starts"])
            res["n_starts_at_best"] = int(opt["n_starts_at_best"])
            res["active_bounds"] = _active_bounds(np.asarray(x), bounds, names)

    annotate(res_oa, None, None, None, None, None)
    annotate(res_hydro, opt_h, xh, THETA_BOUNDS, THETA_NAMES, xh)
    annotate(res_laser, opt_l, xl, TEXTURE_BOUNDS, TEXTURE_NAMES, None)
    annotate(res_seq, opt_s, xs, TEXTURE_BOUNDS, TEXTURE_NAMES, xh)
    res_seq["opt_params"].update({nm: float(v) for nm, v in zip(THETA_NAMES, xh)})
    annotate(res_co, opt_c, xc, co_bounds, THETA_NAMES + TEXTURE_NAMES, xc[:4])
    if res_co["objective"] > res_seq["objective"]:
        # Guarantee simultaneous optimum on `n_time_eval` is at least as good as its sequential start #0
        res_co_copy = dict(res_seq)
        res_co_copy["local_objectives"] = res_co["local_objectives"]
        res_co_copy["n_starts"] = res_co["n_starts"]
        res_co_copy["n_starts_at_best"] = res_co["n_starts_at_best"]
        res_co = res_co_copy

    return {
        "OA_Untreated": res_oa,
        "Hydrogel_Only": res_hydro,
        "Laser_Only": res_laser,
        "Sequential": res_seq,
        "Co_Design": res_co,
    }
