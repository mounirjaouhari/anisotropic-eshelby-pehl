"""Phan-Thien-Tanner (PTT) network viscoelasticity (Phan-Thien & Tanner 1977, JNNFM 2, 353-365),
closed-form Cardano stretch root, and through-thickness normal-stress moment operators
(Section 3.2, Proposition 3.4 & Supplement Section SM3; Claims `CB-03`, `CB-06`).

Manuscript equations implemented:
  - Eq. (22): Multi-mode polymer split `eta_p = beta_ve * (eta_0 - eta_inf)` avoiding zero-shear
    viscosity double-counting, paired with the affine upper-convected PTT network law (`xi = 0`).
  - Eqs. (23)--(24): Closed-form Cardano stretch factor `f_0^3 - f_0^2 = 2 * kappa_ptt * (lambda_ve * gdot)^2`
    yielding sub-quadratic normal-stress growth `N_1 ~ gdot^{2/3}` and stretch-damped relaxation
    `lambda_eff = lambda_ve / f_0`.
  - Supplement Eq. (SM3.1): Non-affine Gordon-Schowalter strand-slip extension (`xi in (0, 0.2]`,
    `N_2 / N_1 = -xi / 2`).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .carreau_yasuda import CarreauYasudaParams, solve_film_flux_bjs


@dataclass(frozen=True)
class PTTParams:
    """Viscoelastic network parameters of a crosslinked hyaluronic acid PTT hydrogel."""
    eta0: float = 15.0        # Total zero-shear viscosity [Pa.s]
    eta_inf: float = 1.0e-3   # Newtonian solvent viscosity [Pa.s]
    lambda_ve: float = 0.015  # Terminal network relaxation time [s]
    kappa_ptt: float = 0.05   # Network destruction/extensibility parameter epsilon_PTT [-]
    xi_slip: float = 0.0      # Gordon-Schowalter non-affine slip parameter (0 = affine UCPTT) [-]

    @property
    def eta_p(self) -> float:
        return self.eta0 - self.eta_inf


def cardano_stretch_factor(gdot: np.ndarray | float, p: PTTParams) -> np.ndarray:
    """Solve `f0^3 - f0^2 = 2 * kappa_ptt * (lambda_ve * gdot)^2` (for `xi_slip = 0`) in closed form."""
    s = np.asarray(gdot, dtype=float)
    c = 2.0 * p.kappa_ptt * ((p.lambda_ve * s) ** 2)
    q_half = 1.0 / 27.0 + 0.5 * c
    disc = np.maximum(0.0, q_half ** 2 - (1.0 / 9.0) ** 3)
    sqrt_disc = np.sqrt(disc)
    u = np.cbrt(q_half + sqrt_disc)
    v = np.where(u > 1e-14, (1.0 / 9.0) / u, 0.0)
    f0 = (u + v) + (1.0 / 3.0)
    f0 = f0 - (f0 ** 3 - f0 ** 2 - c) / (3.0 * (f0 ** 2) - 2.0 * f0)
    return np.maximum(1.0, f0)


def ptt_shear_and_normal_stress(gdot_vec: np.ndarray, p: PTTParams) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(tau_total, N1_tensor, N2_scalar, lambda_eff)` for shear-rate vector `gdot_vec` `(..., 2)`."""
    gv = np.asarray(gdot_vec, dtype=float)
    gmag = np.linalg.norm(gv, axis=-1)
    f0 = cardano_stretch_factor(gmag, p)
    eta_poly = p.eta_p / f0
    tau_poly = eta_poly[..., None] * gv
    tau_tot = (p.eta_inf + eta_poly)[..., None] * gv
    n1_tensor = (2.0 * p.lambda_ve / p.eta_p) * (tau_poly[..., :, None] * tau_poly[..., None, :])
    n1_mag = (2.0 * p.lambda_ve / p.eta_p) * np.sum(tau_poly ** 2, axis=-1)
    n2_scalar = -0.5 * p.xi_slip * n1_mag
    lambda_eff = p.lambda_ve / f0
    return tau_tot, n1_tensor, n2_scalar, lambda_eff


def integrated_normal_stress_moments(
    h: float,
    G: np.ndarray,
    Vs: np.ndarray,
    cy_params: CarreauYasudaParams,
    lambda_ve: float,
    kappa_ptt: float = 0.05,
    L_slip_plus: float = 0.0,
    L_slip_minus: float = 0.0,
    beta_ve: float = 0.12,
) -> dict[str, np.ndarray | float]:
    """Compute depth-averaged normal-stress tensor `N1_bar(h, G, Vs)` and effective `lambda_eff`
    for the multi-mode Carreau-PTT constitutive hierarchy (`lambda_ve = 0` gives `N1_bar = 0`).

    To avoid double-counting zero-shear viscosity, total viscometric shear stress follows the
    Carreau-Yasuda flow curve `cy_params`, while `eta_p = beta_ve * (eta0 - eta_inf)` (`beta_ve in (0, 1]`)
    is the zero-shear viscosity of the slow crosslinked terminal network mode of relaxation time
    `lambda_ve`. At local shear rate `phi_q(z) = d_z v_tau(z)`, the terminal network stretch factor
    `f0_q >= 1` solves the exact Cardano cubic `f0^3 - f0^2 = 2 * kappa_ptt * (lambda_ve * |phi_q|)^2`,
    yielding `tau_p = (eta_p / f0_q) * phi_q` and `N1_q = (2 * lambda_ve / eta_p) * (tau_p (x) tau_p)
    = (2 * eta_p * lambda_ve / f0_q^2) * (phi_q (x) phi_q)`.
    """
    film = solve_film_flux_bjs(h, G, Vs, cy_params, L_slip_plus, L_slip_minus)
    if lambda_ve <= 0.0 or beta_ve <= 0.0:
        return {
            "N1_bar": np.zeros((2, 2)),
            "T_N1": np.zeros((2, 2)),
            "lambda_eff_mean": 0.0,
            "film": film,
        }
    eta_p = max(beta_ve * (cy_params.eta0 - cy_params.eta_inf), 1.0e-12)
    tau_q = film["tau_q"]      # (n_quad, 2)
    phi_q = film["phi_q"]      # (n_quad, 2) = d_z v_tau(z)
    wz_q = film["wz_q"]        # (n_quad,)
    z_q = film["z_q"]          # (n_quad,)

    ptt_mode = PTTParams(
        eta0=cy_params.eta_inf + eta_p,
        eta_inf=cy_params.eta_inf,
        lambda_ve=lambda_ve,
        kappa_ptt=kappa_ptt,
    )
    gmag_q = np.linalg.norm(phi_q, axis=-1)
    f0_q = cardano_stretch_factor(gmag_q, ptt_mode)
    tau_poly = (eta_p / f0_q)[:, None] * phi_q
    N1_q = (2.0 * lambda_ve / eta_p) * (tau_poly[:, :, None] * tau_poly[:, None, :])  # (n_quad, 2, 2)

    N1_bar = np.sum(wz_q[:, None, None] * N1_q, axis=0) / h
    eta_eff_q = np.maximum(np.linalg.norm(tau_q, axis=-1) / np.maximum(gmag_q, 1e-12), cy_params.eta_inf)
    mob_weight = (0.25 * (h ** 2) - z_q ** 2) / (2.0 * eta_eff_q)
    T_N1 = np.sum((wz_q * mob_weight)[:, None, None] * N1_q, axis=0)
    lam_eff_mean = float(np.sum(wz_q * (lambda_ve / f0_q)) / h)
    return {"N1_bar": N1_bar, "T_N1": T_N1, "lambda_eff_mean": lam_eff_mean, "film": film}
