"""Algebraic Weissenberg-Rabinowitsch syringe injectability gate with Bagley contraction
normal-stress entrance drop (Section 5.2, Proposition 5.1(i), Eqs. 38--40; Claim `CB-07`).

Evaluates clinical extrusion through a 21G x 40 mm intra-articular needle coupled to a 3 mL barrel
(`R_barrel / R_needle = 16.7 : 1` contraction) under the clinical injection-force constraint `F_piston <= F_max = 20 N` (Chen et al. 2017),
together with exact analytical Fréchet derivatives wrt `(eta_0, lambda_c, n, a)` and `lambda_ve`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss

from .carreau_yasuda import CarreauYasudaParams, scalar_fluidity, viscosity_and_deriv, viscosity_param_partials
from .ptt_viscoelastic import PTTParams, cardano_stretch_factor


@dataclass(frozen=True)
class SyringeSpec:
    """Clinical intra-articular viscosupplementation syringe geometry (21G x 40 mm, 3 mL barrel)."""
    R_needle: float = 0.257e-3    # 21G inner radius [m]
    L_needle: float = 40.0e-3     # Needle length [m]
    R_barrel: float = 4.30e-3     # 3 mL syringe barrel inner radius [m]
    Q_inj: float = 0.08e-6        # Target clinical injection flow rate (0.08 mL/s) [m^3/s]
    F_max: float = 20.0           # Clinically relevant injection-force ceiling (Chen et al. 2017: < 20 N) [N]
    F_glide: float = 3.0          # Plunger seal dry friction [N]
    C_bagley: float = 1.5         # Barrel-to-needle contraction Bagley normal-stress factor [-]
    kappa_ptt: float = 0.05       # PTT extensibility saturation parameter [-]
    beta_ve: float = 0.12         # Terminal crosslinked network zero-shear viscosity fraction eta_p / (eta0 - eta_inf) [-]

    @property
    def A_barrel(self) -> float:
        return float(np.pi * (self.R_barrel ** 2))

    @property
    def delta_p_max(self) -> float:
        return float((self.F_max - self.F_glide) / self.A_barrel)

    @property
    def tau_w_max_inelastic(self) -> float:
        return float((self.R_needle / (2.0 * self.L_needle)) * self.delta_p_max)


def wall_normal_stress_bagley(
    gdot_w: float,
    p: CarreauYasudaParams,
    lambda_ve: float,
    spec: SyringeSpec = SyringeSpec(),
) -> tuple[float, float, float, float]:
    """Return exact Cardano terminal-mode `(N1_w, dN1/dgdot_w, dN1/deta_p, dN1/dlambda_ve)` at wall shear rate `gdot_w`.

    Solves `f0^3 - f0^2 = 2 * kappa_ptt * (lambda_ve * gdot_w)^2` and evaluates
    `N1_w = (2 * eta_p * lambda_ve / f0^2) * gdot_w^2 = (2 * lambda_ve / eta_p) * tau_{p,w}^2`,
    preserving the asymptotic scaling `N1_w ~ gdot_w^{2/3}` as `gdot_w -> infinity`.
    """
    if lambda_ve <= 0.0 or spec.beta_ve <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    eta_p = max(spec.beta_ve * (p.eta0 - p.eta_inf), 1.0e-12)
    ptt_p = PTTParams(eta0=p.eta_inf + eta_p, eta_inf=p.eta_inf, lambda_ve=lambda_ve, kappa_ptt=spec.kappa_ptt)
    f0 = float(cardano_stretch_factor(gdot_w, ptt_p))
    n1_w = (2.0 * eta_p * lambda_ve * (gdot_w ** 2)) / (f0 ** 2)
    denom_f = f0 * (3.0 * f0 - 2.0)
    dn1_dgdot = (4.0 * eta_p * lambda_ve * gdot_w) / denom_f
    dn1_detap = (2.0 * lambda_ve * (gdot_w ** 2)) / (f0 ** 2)
    dn1_dlam = 2.0 * eta_p * (gdot_w ** 2) * (2.0 - f0) / (f0 * denom_f)
    return float(n1_w), float(dn1_dgdot), float(dn1_detap), float(dn1_dlam)


def max_admissible_wall_shear(
    p: CarreauYasudaParams,
    lambda_ve: float = 0.0,
    spec: SyringeSpec = SyringeSpec(),
) -> tuple[float, np.ndarray, float]:
    """Solve `(2 L / R) tau_w + C_bagley * N1(tau_w; p, lambda_ve) = DeltaP_max` for `tau_w_max > 0`
    and return `(tau_w_max, d_tw_dtheta4, d_tw_dlambda_ve)`.
    """
    geom = 2.0 * spec.L_needle / spec.R_needle
    if lambda_ve <= 0.0 or spec.C_bagley <= 0.0 or spec.beta_ve <= 0.0:
        return spec.tau_w_max_inelastic, np.zeros(4, dtype=float), 0.0

    tw = spec.tau_w_max_inelastic
    for _ in range(35):
        gdot_w = float(scalar_fluidity(tw, p))
        n1_w, dn1_dgdot, _, _ = wall_normal_stress_bagley(gdot_w, p, lambda_ve, spec)
        res = geom * tw + spec.C_bagley * n1_w - spec.delta_p_max
        if abs(res) <= 1e-13 * spec.delta_p_max:
            break
        eta_w, deta_dg = viscosity_and_deriv(gdot_w, p)
        psi_prime_w = float(eta_w + gdot_w * deta_dg)
        dres = geom + spec.C_bagley * (dn1_dgdot / psi_prime_w)
        tw = max(1.0, tw - res / dres)

    # Exact implicit derivatives of tau_w_max wrt (eta0, lambda_c, n, a) and lambda_ve
    gdot_w = float(scalar_fluidity(tw, p))
    _, dn1_dgdot, dn1_detap, dn1_dlam = wall_normal_stress_bagley(gdot_w, p, lambda_ve, spec)
    eta_w, deta_dg = viscosity_and_deriv(gdot_w, p)
    psi_prime_w = float(eta_w + gdot_w * deta_dg)

    dres_dtw = geom + spec.C_bagley * (dn1_dgdot / psi_prime_w)
    deta_w_dth = viscosity_param_partials(np.array([gdot_w]), p)[0]  # (4,)
    dgdot_w_dth = -(gdot_w / psi_prime_w) * deta_w_dth
    detap_dth = np.array([spec.beta_ve, 0.0, 0.0, 0.0], dtype=float)

    dtw_dth4 = -spec.C_bagley * (dn1_dgdot * dgdot_w_dth + dn1_detap * detap_dth) / dres_dtw
    dtw_dlam = -spec.C_bagley * dn1_dlam / dres_dtw
    return float(tw), dtw_dth4, float(dtw_dlam)


def compute_piston_force_at_target_flow(
    p: CarreauYasudaParams,
    lambda_ve: float = 0.0,
    spec: SyringeSpec = SyringeSpec(),
    n_quad: int = 24,
) -> dict[str, float]:
    """Invert Weissenberg-Rabinowitsch flow integral `Q(tau_w) = Q_inj` and return exact 21G piston force."""
    xq, wq = leggauss(n_quad)
    tw_lo, tw_hi = 1.0e-2, 1.0e5
    for _ in range(48):
        tw_mid = 0.5 * (tw_lo + tw_hi)
        tq = 0.5 * tw_mid * (xq + 1.0)
        wtq = 0.5 * tw_mid * wq
        gq = scalar_fluidity(tq, p)
        q_mid = float((np.pi * (spec.R_needle ** 3) / (tw_mid ** 3)) * np.sum(wtq * (tq ** 2) * gq))
        if q_mid < spec.Q_inj:
            tw_lo = tw_mid
        else:
            tw_hi = tw_mid
    tw_inj = 0.5 * (tw_lo + tw_hi)
    gdot_w_inj = float(scalar_fluidity(tw_inj, p))
    n1_w, _, _, _ = wall_normal_stress_bagley(gdot_w_inj, p, lambda_ve, spec)
    dp_inj = (2.0 * spec.L_needle / spec.R_needle) * tw_inj + spec.C_bagley * n1_w
    f_piston = float(spec.F_glide + spec.A_barrel * dp_inj)
    return {
        "tau_w_inj_Pa": float(tw_inj),
        "gdot_w_inj_s_inv": gdot_w_inj,
        "N1_w_inj_Pa": float(n1_w),
        "F_piston_21G_N": f_piston,
    }


def evaluate_injectability_constraint(
    p: CarreauYasudaParams,
    spec: SyringeSpec = SyringeSpec(),
    lambda_ve: float = 0.0,
    n_quad: int = 24,
) -> dict[str, float | np.ndarray]:
    """Evaluate `G_inj(theta) <= 0` and exact gradients wrt `(eta0, lambda_c, n, a)` and `lambda_ve`."""
    xi_q, w_q = leggauss(n_quad)
    tw, dtw_dth4, dtw_dlam = max_admissible_wall_shear(p, lambda_ve=lambda_ve, spec=spec)
    tau_q = 0.5 * tw * (xi_q + 1.0)
    wt_q = 0.5 * tw * w_q

    gdot_q = scalar_fluidity(tau_q, p)
    eta_q, deta_dgdot = viscosity_and_deriv(gdot_q, p)
    pref = np.pi * (spec.R_needle ** 3) / (tw ** 3)
    Q_at_tw = float(pref * np.sum(wt_q * (tau_q ** 2) * gdot_q))
    G_inj = spec.Q_inj - Q_at_tw

    deta_dth = viscosity_param_partials(gdot_q, p)  # (n_quad, 4)
    denom = eta_q + gdot_q * deta_dgdot
    grad_cy4_fixed_tw = np.array([
        pref * np.sum(wt_q * (tau_q ** 2) * gdot_q * deta_dth[:, k] / denom)
        for k in range(4)
    ], dtype=float)

    # Total derivative including d(tau_w_max) / d(theta) from Bagley normal-stress drop
    gdot_tw = float(scalar_fluidity(tw, p))
    dQ_dtw = (np.pi * (spec.R_needle ** 3) / tw) * gdot_tw - (3.0 / tw) * Q_at_tw
    grad_cy4 = grad_cy4_fixed_tw - dQ_dtw * dtw_dth4
    dG_dlam_ve = -dQ_dtw * dtw_dlam

    return {
        "G_inj": G_inj,
        "Q_at_tau_w_max": Q_at_tw,
        "tau_w_max": tw,
        "grad_theta4": grad_cy4,
        "dG_dlambda_ve": float(dG_dlam_ve),
    }
