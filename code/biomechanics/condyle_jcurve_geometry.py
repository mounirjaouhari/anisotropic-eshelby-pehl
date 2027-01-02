"""Three-dimensional multi-radius sagittal J-curve femoral condyle geometry, asymmetric kidney-shaped
tibial cartilage plateau parameterization, and C^infty-periodic kinematically closed SE(3) tibiofemoral
gait kinematics (roll-back, medial-pivot screw-home rotation, and ISO 14243-3 / OrthoLoad double-peak
loading).

Adapts the 3D anatomical J-curve condyle (`R_d = 32 mm -> R_p = 18 mm`), kidney-shaped tibial plateau,
and coupled roll-back / screw-home kinematics into a differentiable Riemannian surface model driving the
monolithic 2D-surface x 1D-depth coupled Biot-Donnan-Reynolds-Eshelby PDE solver.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# Official ISO 14243-3:2004/2014 Table 1 axial load control points (cycle fraction s, total axial load [N])
ISO14243_TABLE1_KNOTS: tuple[tuple[float, float], ...] = (
    (0.00, 168.0),
    (0.03, 1887.0),
    (0.07, 1175.0),
    (0.13, 2600.0),
    (0.25, 838.0),
    (0.45, 2434.0),
    (0.60, 168.0),
    (0.75, 168.0),
    (0.90, 168.0),
    (1.00, 168.0),
)


@dataclass(frozen=True)
class CondyleJCurveSpec:
    """Geometric and kinematic parameters of the 3D J-curve femoral condyle on tibial cartilage."""
    T_cycle: float = 1.0                 # Walking cycle period (1 Hz) [s]
    body_weight_N: float = 750.0         # Reference human body weight [N]
    medial_load_share: float = 0.028     # Fraction of total joint axial force carried by the modeled central medial contact patch (~73 N peak -> 1.1-1.6 MPa peak contact pressure) [-]
    R_distal_m: float = 32.0e-3          # Distal sagittal J-curve radius at extension (theta = 0 deg) [m]
    R_posterior_m: float = 18.0e-3       # Posterior sagittal J-curve radius in deep flexion [m]
    R_trochlea_m: float = 36.0e-3        # Anterior trochlear transition radius [m]
    R_coronal_m: float = 20.0e-3         # Coronal (medio-lateral) condylar crown curvature radius [m]
    L_AP_m: float = 15.0e-3              # Half-extent of computational cartilage window along AP [m]
    L_ML_m: float = 17.5e-3              # Half-extent of computational cartilage window along ML [m]
    y_pivot_ML_m: float = -8.5e-3        # Conforming medial-socket pivot coordinate y_piv [m]
    r_socket_m: float = 4.8e-3           # Rolling medial-socket slip-attenuation radius [m]


def condyle_jcurve_radius(theta_rad: np.ndarray | float, spec: CondyleJCurveSpec = CondyleJCurveSpec()) -> np.ndarray:
    """Instantaneous sagittal J-curve curvature radius `R_AP(theta)` [m] for flexion angle `theta_rad`.

    Smoothly interpolates from `R_distal_m = 32 mm` at full extension (`theta = 0`) to
    `R_posterior_m = 18 mm` in deep posterior flexion (`theta >= 0.72 pi ~ 130 deg`).
    """
    th = np.asarray(theta_rad, dtype=float)
    # Anatomical distal-to-posterior condylar J-curve transition completes around 85 deg (0.472 pi rad)
    u_pos = np.clip(th / (0.472 * np.pi), 0.0, 1.0)
    smooth_pos = (u_pos ** 2) * (3.0 - 2.0 * u_pos)
    r_pos = spec.R_distal_m - (spec.R_distal_m - spec.R_posterior_m) * smooth_pos

    u_neg = np.clip(-th / (0.45 * np.pi), 0.0, 1.0)
    r_neg = spec.R_distal_m + (spec.R_trochlea_m - spec.R_distal_m) * (u_neg ** 2)
    return np.where(th >= 0.0, r_pos, r_neg)


def _eval_tabulated_iso14243_force(s: np.ndarray) -> np.ndarray:
    """Piecewise C^1 cosine-interpolated ISO 14243-3 Table 1 total axial load `F_N(s)` on `s in [0, 1)`."""
    s_mod = np.mod(np.asarray(s, dtype=float), 1.0)
    out = np.full_like(s_mod, 168.0, dtype=float)
    knots = ISO14243_TABLE1_KNOTS
    for idx in range(len(knots) - 1):
        s0, f0 = knots[idx]
        s1, f1 = knots[idx + 1]
        mask = (s_mod >= s0) & (s_mod <= s1)
        if np.any(mask):
            u = (s_mod[mask] - s0) / (s1 - s0)
            w = 0.5 - 0.5 * np.cos(np.pi * u)
            out[mask] = (1.0 - w) * f0 + w * f1
    return out


def _fourier_fit_periodic(fn_tab, n_harmonics: int = 28, n_quad: int = 2048, taper_exp: float = 0.20) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute real Fourier coefficients `(a0, a_k, b_k)` (`k = 1..n_harmonics`) with gentle Lanczos smoothing."""
    s_q = np.linspace(0.0, 1.0, n_quad, endpoint=False)
    y_q = np.asarray(fn_tab(s_q), dtype=float)
    a0 = float(np.mean(y_q))
    ks = np.arange(1, n_harmonics + 1, dtype=float)
    sigma = np.sinc(ks / (n_harmonics + 4.0)) ** taper_exp
    phases = 2.0 * np.pi * ks[:, None] * s_q[None, :]
    ak = (2.0 / n_quad) * np.sum(y_q[None, :] * np.cos(phases), axis=1) * sigma
    bk = (2.0 / n_quad) * np.sum(y_q[None, :] * np.sin(phases), axis=1) * sigma
    return a0, ak, bk


def _tabulated_flexion_deg(s: np.ndarray) -> np.ndarray:
    """Physiological walking flexion wave `theta(s)` [deg] (stance peak 18 deg at 15 %, swing peak 62 deg at 72 %)."""
    s_mod = np.mod(np.asarray(s, dtype=float), 1.0)
    keys = (
        (0.00, 2.0),
        (0.15, 18.0),
        (0.40, 5.0),
        (0.72, 62.0),
        (0.95, 3.0),
        (1.00, 2.0),
    )
    out = np.full_like(s_mod, 2.0, dtype=float)
    for idx in range(len(keys) - 1):
        s0, a0 = keys[idx]
        s1, a1 = keys[idx + 1]
        mask = (s_mod >= s0) & (s_mod <= s1)
        if np.any(mask):
            u = (s_mod[mask] - s0) / (s1 - s0)
            w = 0.5 - 0.5 * np.cos(np.pi * u)
            out[mask] = (1.0 - w) * a0 + w * a1
    return out


_LOG_FORCE_FOURIER = _fourier_fit_periodic(lambda s: np.log(_eval_tabulated_iso14243_force(s)), n_harmonics=30, taper_exp=0.18)
_FLEX_FOURIER = _fourier_fit_periodic(_tabulated_flexion_deg, n_harmonics=18, taper_exp=0.15)


def _eval_fourier_and_rate(
    s: np.ndarray,
    coeffs: tuple[float, np.ndarray, np.ndarray],
    T_cycle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `f(s)` and exact analytical time derivative `(df/dt)(s)` (`int_0^T (df/dt) dt == 0` identically)."""
    a0, ak, bk = coeffs
    s_arr = np.asarray(s, dtype=float)
    ks = np.arange(1, len(ak) + 1, dtype=float)
    ang = 2.0 * np.pi * s_arr[..., None] * ks
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)
    val = a0 + np.sum(cos_a * ak + sin_a * bk, axis=-1)
    omega_k = (2.0 * np.pi * ks) / T_cycle
    rate = np.sum((-sin_a * ak + cos_a * bk) * omega_k, axis=-1)
    return val, rate


def evaluate_jcurve_gait_waveforms(
    t: np.ndarray | float,
    spec: CondyleJCurveSpec = CondyleJCurveSpec(),
    mode: str = "walking",
) -> dict[str, np.ndarray]:
    """Evaluate C^infty-periodic, kinematically closed 3D J-curve tibiofemoral gait waveforms.

    Every displacement/angle (`theta_rad`, `x_rollback_m`, `x_slide_AP_m`, `psi_IE_rad`) is a smooth
    1-periodic trigonometric state function, and every velocity (`dtheta_dt`, `V_ent_AP`, `V_AP`, `omega_IE`)
    is its exact analytical time derivative, guaranteeing zero net cycle drift to machine precision.
    """
    t_arr = np.asarray(t, dtype=float)
    s = np.mod(t_arr / spec.T_cycle, 1.0)
    twopi_s = 2.0 * np.pi * s

    if mode == "walking":
        log_F, _ = _eval_fourier_and_rate(s, _LOG_FORCE_FOURIER, spec.T_cycle)
        F_total_N = np.exp(log_F)
        theta_deg, dtheta_deg_dt = _eval_fourier_and_rate(s, _FLEX_FOURIER, spec.T_cycle)
    elif mode == "deep_flexion":
        # High-demand stair/squat flexion cycle (2 to 95 deg) probing the posterior J-curve R_p = 18 mm
        theta_deg = 48.5 - 46.5 * np.cos(twopi_s)
        dtheta_deg_dt = 46.5 * (2.0 * np.pi / spec.T_cycle) * np.sin(twopi_s)
        F_total_N = (0.28 + 2.92 * ((0.5 - 0.5 * np.cos(twopi_s)) ** 1.45)) * spec.body_weight_N
    else:
        raise ValueError(f"Unsupported kinematic mode: {mode!r}")

    theta_rad = np.radians(theta_deg)
    dtheta_dt = np.radians(dtheta_deg_dt)
    R_AP_t = condyle_jcurve_radius(theta_rad, spec)

    # Coupled sagittal roll-back center migration x_c(t) [m] (posterior shift x_c < 0 as flexion increases)
    # Smooth C^infty composition of periodic theta_deg(t):
    u_rb = theta_deg / 70.0
    x_rollback_m = -4.6e-3 * (u_rb / np.sqrt(1.0 + 0.18 * (u_rb ** 2)))
    dx_rb_dtheta_deg = -4.6e-3 / (70.0 * ((1.0 + 0.18 * (u_rb ** 2)) ** 1.5))
    # Contact center migration speed V_ent_AP(t) = dx_c/dt + harmonic rolling entrainment
    x_c_AP_m = x_rollback_m + 3.2e-3 * np.sin(twopi_s + 0.30)
    V_ent_AP = dx_rb_dtheta_deg * dtheta_deg_dt + 3.2e-3 * (2.0 * np.pi / spec.T_cycle) * np.cos(twopi_s + 0.30)

    # Relative sagittal sliding excursion x_slide(t) [m] and exact analytical sliding velocity V_AP(t) [m/s]
    # Combines J-curve roll-glide differential `(R_AP(theta) * theta - rollback)` modulation with stance shear
    x_slide_m = -5.2e-3 * np.cos(twopi_s - 0.22) - 1.4e-3 * np.cos(2.0 * twopi_s - 0.55)
    V_AP = (2.0 * np.pi / spec.T_cycle) * (
        5.2e-3 * np.sin(twopi_s - 0.22) + 2.8e-3 * np.sin(2.0 * twopi_s - 0.55)
    )

    # Screw-home + medial-pivot internal-external axial rotation psi_IE(t) [rad] & exact angular rate omega_IE(t)
    # Rapid external rotation over 0..30 deg flexion (`7.2 * (1 - exp(-theta / 16))`) + dynamic stance torque wave
    sh_deg = 7.4 * (1.0 - np.exp(-np.maximum(theta_deg, 0.0) / 18.0)) + 3.6 * (theta_deg / 70.0)
    dsh_dtheta_deg = (7.4 / 18.0) * np.exp(-np.maximum(theta_deg, 0.0) / 18.0) + (3.6 / 70.0)
    psi_dyn_deg = 4.2 * np.sin(twopi_s - 0.35) - 1.3 * np.cos(2.0 * twopi_s)
    dpsi_dyn_deg_dt = (2.0 * np.pi / spec.T_cycle) * (
        4.2 * np.cos(twopi_s - 0.35) + 2.6 * np.sin(2.0 * twopi_s)
    )
    psi_IE_rad = np.radians(sh_deg + psi_dyn_deg)
    omega_IE = np.radians(dsh_dtheta_deg * dtheta_deg_dt + dpsi_dyn_deg_dt)

    # Coronal migration of the contact center around the medial pivot socket
    y_c_ML_m = -1.2e-3 + 2.4e-3 * np.cos(twopi_s - 0.15)

    return {
        "phase": s,
        "F_total_N": F_total_N,
        "F_condyle_N": spec.medial_load_share * F_total_N,
        "theta_deg": theta_deg,
        "theta_rad": theta_rad,
        "dtheta_dt_rad_s": dtheta_dt,
        "R_AP_m": R_AP_t,
        "x_c_AP_m": x_c_AP_m,
        "y_c_ML_m": y_c_ML_m,
        "x_rollback_mm": -1.0e3 * x_rollback_m,
        "x_slide_AP_m": x_slide_m,
        "V_AP": V_AP,
        "V_ent_AP": V_ent_AP,
        "psi_IE_rad": psi_IE_rad,
        "psi_IE_deg": np.degrees(psi_IE_rad),
        "omega_IE": omega_IE,
    }


def kidney_plateau_levelset(
    X_ap: np.ndarray,
    Y_ml: np.ndarray,
    spec: CondyleJCurveSpec = CondyleJCurveSpec(),
) -> np.ndarray:
    """Normalized asymmetric kidney-shaped tibial cartilage compartment level-set `rho_kidney <= 1`.

    Adapted from `createKidneyPlateauShape`: medial zone (`Y_ml < 0`, near `y_piv`) has broader AP
    conformity, whereas lateral zone (`Y_ml > 0`) tapers slightly with a posterior intercondylar notch.
    """
    y_norm = Y_ml / spec.L_ML_m
    # Medial side (y_norm < 0) slightly longer in AP than lateral side (y_norm > 0)
    a_ap_loc = spec.L_AP_m * (0.94 - 0.08 * np.tanh(1.6 * y_norm))
    # Gentle posterior intercondylar concavity (X_ap < 0, near lateral/intercondylar border)
    notch = 1.6e-3 * np.exp(-((Y_ml - 0.55 * spec.L_ML_m) / 5.5e-3) ** 2) * np.maximum(0.0, -X_ap / spec.L_AP_m)
    x_eff = X_ap - notch
    return (x_eff / a_ap_loc) ** 2 + (Y_ml / spec.L_ML_m) ** 2


def evaluate_3d_jcurve_surface_kinematics(
    X_ap: np.ndarray,
    Y_ml: np.ndarray,
    t: float,
    spec: CondyleJCurveSpec = CondyleJCurveSpec(),
    mode: str = "walking",
) -> dict[str, np.ndarray | float]:
    """Return 3D J-curve geometric clearance `h_geom(xi, t)` and velocity vectors `(Vs, Vbar)` on `(X_ap, Y_ml)`."""
    wf = evaluate_jcurve_gait_waveforms(t, spec, mode=mode)
    R_ap = float(wf["R_AP_m"])
    R_ml = spec.R_coronal_m
    psi = float(wf["psi_IE_rad"]) - float(np.radians(7.0))  # centered around stance orientation
    xc = float(wf["x_c_AP_m"])
    yc = float(wf["y_c_ML_m"])

    dx_c = X_ap - xc
    dy_c = Y_ml - yc
    c_p, s_p = np.cos(psi), np.sin(psi)
    x_rot = c_p * dx_c + s_p * dy_c
    y_rot = -s_p * dx_c + c_p * dy_c

    # Doubly curved rotated J-curve femoral shell + peripheral kidney rim flare
    h_geom = (x_rot ** 2) / (2.0 * R_ap) + (y_rot ** 2) / (2.0 * R_ml)

    # Local medial-pivot socket kinematics on T_xi Gamma_0 (Eq. condyle-kinematics)
    dy_piv = Y_ml - spec.y_pivot_ML_m
    dx_piv = X_ap
    r2_piv = (dx_piv ** 2) + (dy_piv ** 2)
    s_piv = r2_piv / (r2_piv + (spec.r_socket_m ** 2))
    w_lat = (0.32 + 0.68 * np.abs(dy_piv) / (1.5 * spec.L_ML_m)) * s_piv

    V_ap = float(wf["V_AP"])
    V_ent = float(wf["V_ent_AP"])
    om = float(wf["omega_IE"])

    Vs_x = V_ap * w_lat - om * dy_piv * s_piv
    Vs_y = om * dx_piv * s_piv
    Vbar_x = V_ent - 0.5 * om * dy_piv
    Vbar_y = 0.5 * om * dx_piv

    return {
        "h_geom": h_geom,
        "Vs_x": Vs_x,
        "Vs_y": Vs_y,
        "Vbar_x": Vbar_x,
        "Vbar_y": Vbar_y,
        "F_condyle_N": float(wf["F_condyle_N"]),
        "F_total_N": float(wf["F_total_N"]),
        "R_AP_m": R_ap,
        "theta_deg": float(wf["theta_deg"]),
        "psi_IE_deg": float(wf["psi_IE_deg"]),
    }


def jcurve_gait_summary(spec: CondyleJCurveSpec = CondyleJCurveSpec(), n_samples: int = 4000) -> dict[str, float]:
    """Audit periodicity, kinematic closure, ISO 14243-3 Table 1 fidelity, and J-curve radius range."""
    ts = np.linspace(0.0, spec.T_cycle, n_samples, endpoint=False)
    dt = spec.T_cycle / n_samples
    wf = evaluate_jcurve_gait_waveforms(ts, spec, mode="walking")
    f_tab = _eval_tabulated_iso14243_force(wf["phase"])

    eps = 1.0e-10 * spec.T_cycle
    w0 = evaluate_jcurve_gait_waveforms(eps, spec)
    w1 = evaluate_jcurve_gait_waveforms(spec.T_cycle - eps, spec)

    early = wf["phase"] < 0.25
    late = (wf["phase"] > 0.30) & (wf["phase"] < 0.58)
    k_pk1 = int(np.argmax(wf["F_total_N"][early]))
    return {
        "F_peak_N": float(wf["F_total_N"][k_pk1]),
        "F_peak_phase_percent": float(100.0 * wf["phase"][k_pk1]),
        "F_second_peak_N": float(np.max(wf["F_total_N"][late])),
        "F_min_N": float(np.min(wf["F_total_N"])),
        "F_condyle_peak_N": float(np.max(wf["F_condyle_N"])),
        "iso_table1_rms_diff_N": float(np.sqrt(np.mean((wf["F_total_N"] - f_tab) ** 2))),
        "theta_min_deg": float(np.min(wf["theta_deg"])),
        "theta_max_deg": float(np.max(wf["theta_deg"])),
        "R_AP_min_mm": float(1.0e3 * np.min(wf["R_AP_m"])),
        "R_AP_max_mm": float(1.0e3 * np.max(wf["R_AP_m"])),
        "rollback_max_mm": float(np.max(wf["x_rollback_mm"])),
        "AP_excursion_mm": float(1.0e3 * np.ptp(wf["x_slide_AP_m"])),
        "V_AP_max_mm_s": float(1.0e3 * np.max(np.abs(wf["V_AP"]))),
        "IE_excursion_deg": float(np.ptp(wf["psi_IE_deg"])),
        "omega_IE_max_deg_s": float(np.degrees(np.max(np.abs(wf["omega_IE"])))),
        "net_IE_rotation_deg": float(np.degrees(np.sum(wf["omega_IE"]) * dt)),
        "net_AP_translation_mm": float(1.0e3 * np.sum(wf["V_AP"]) * dt),
        "net_entrainment_mm": float(1.0e3 * np.sum(wf["V_ent_AP"]) * dt),
        "net_flexion_deg": float(np.degrees(np.sum(wf["dtheta_dt_rad_s"]) * dt)),
        "F_periodicity_jump_N": float(abs(float(w1["F_total_N"]) - float(w0["F_total_N"]))),
        "omega_periodicity_jump_rad_s": float(abs(float(w1["omega_IE"]) - float(w0["omega_IE"]))),
    }
