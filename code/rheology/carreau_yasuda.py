"""Carreau-Yasuda shear-thinning constitutive law, Legendre-Fenchel fluidity inversion,
and exact through-thickness Poiseuille-Couette-slip reduction (Sections 2.2 & 3.1; Claims `CB-01`, `CB-02`, `CB-07`).

Manuscript equations implemented:
  - Eq. (4): Steric-depletion and Beavers-Joseph-Saffman lower-wall slip length
    `ell_minus(gdot_-) = (eta(gdot_-) / eta_int) * (delta_dep + L_BJS)` (`c_- = (delta_dep + L_BJS) / eta_int`).
  - Eqs. (11)--(13), Lemma 3.1: Unconditional strict monotonicity of `psi(s) = s * eta(s)` for all
    `n in (0, 1]` and spectral bounds on the inverse fluidity Jacobian `J_Phi(tau)`.
  - Eqs. (14)--(17), Proposition 3.2: Implicit mid-plane stress balance `R_tau(tau_0; h, G, V_s) = 0`,
    relative film flux `Q_tilde(h, G; V_s)`, and symmetric Schur-complement differential mobility
    `A(h, G; V_s) = D - C^T M^{-1} C`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss


@dataclass(frozen=True)
class CarreauYasudaParams:
    """Physical parameters of a Carreau-Yasuda synovial fluid or injectable hyaluronic acid hydrogel.

    Attributes
    ----------
    eta0 : float
        Zero-shear plateau viscosity `eta_0` [Pa s].
    eta_inf : float
        Infinite-shear solvent viscosity `eta_inf` [Pa s].
    lambda_c : float
        Characteristic polymer crossover relaxation time `lambda_c` [s].
    n : float
        Power-law shear-thinning index `n in (0, 1]` [-].
    a : float
        Yasuda transition curvature exponent `a > 0` [-].
    eta_int : float
        Interstitial pore-water viscosity `eta_int` in the steric-depletion sublayer [Pa s].
    """
    eta0: float = 15.0         # Zero-shear viscosity [Pa.s]
    eta_inf: float = 1.0e-3    # Solvent / infinite-shear viscosity [Pa.s]
    lambda_c: float = 0.08     # Polymer network crossover time [s]
    n: float = 0.35            # Shear-thinning exponent in (0, 1] [-]
    a: float = 2.0             # Yasuda transition exponent > 0 [-]
    eta_int: float = 1.0e-3    # Interstitial pore water viscosity [Pa.s]

    def validate(self) -> None:
        if not (0.0 < self.eta_inf < self.eta0):
            raise ValueError("Require 0 < eta_inf < eta0.")
        if not (self.lambda_c > 0.0 and self.a > 0.0 and 0.0 < self.n <= 1.0):
            raise ValueError("Require lambda_c > 0, a > 0, and n in (0, 1].")


def viscosity_and_deriv(gdot: np.ndarray | float, p: CarreauYasudaParams) -> tuple[np.ndarray, np.ndarray]:
    """Return `(eta(gdot), d_eta/d_gdot)` for non-negative shear rate `gdot`."""
    s = np.asarray(gdot, dtype=float)
    u = (p.lambda_c * np.maximum(s, 0.0)) ** p.a
    base = 1.0 + u
    factor = base ** ((p.n - 1.0) / p.a)
    eta = p.eta_inf + (p.eta0 - p.eta_inf) * factor
    d_eta = np.where(
        s > 0.0,
        (p.eta0 - p.eta_inf) * (p.n - 1.0) * (p.lambda_c ** p.a)
        * (np.maximum(s, 1e-300) ** (p.a - 1.0)) * (base ** ((p.n - 1.0) / p.a - 1.0)),
        0.0,
    )
    return eta, d_eta


def viscosity_param_partials(gdot: np.ndarray | float, p: CarreauYasudaParams) -> np.ndarray:
    """Return `[d_eta/d_eta0, d_eta/d_lambda_c, d_eta/d_n, d_eta/d_a]` at fixed `gdot`."""
    s = np.asarray(gdot, dtype=float)
    u = (p.lambda_c * np.maximum(s, 0.0)) ** p.a
    base = 1.0 + u
    fac = base ** ((p.n - 1.0) / p.a)
    d_eta0 = fac
    d_lam = np.where(
        s > 0.0,
        (p.eta0 - p.eta_inf) * (p.n - 1.0) * (u / p.lambda_c) * (base ** ((p.n - 1.0) / p.a - 1.0)),
        0.0,
    )
    d_n = (p.eta0 - p.eta_inf) * fac * (np.log(base) / p.a)
    ln_ls = np.where(s > 0.0, np.log(p.lambda_c * np.maximum(s, 1e-300)), 0.0)
    d_a = (p.eta0 - p.eta_inf) * fac * (p.n - 1.0) * (
        np.where(s > 0.0, (u * ln_ls) / (p.a * base), 0.0) - np.log(base) / (p.a ** 2)
    )
    return np.stack([d_eta0, d_lam, d_n, d_a], axis=-1)


def scalar_fluidity(tau_mag: np.ndarray | float, p: CarreauYasudaParams, tol: float = 1e-14) -> np.ndarray:
    """Invert `s * eta(s) = tau_mag` globally by Newton-Raphson (Lemma 3.1, [Claim: CB-02])."""
    t = np.asarray(tau_mag, dtype=float)
    s = np.where(t <= p.eta0 / p.lambda_c, t / p.eta0, t / np.sqrt(p.eta0 * p.eta_inf))
    for _ in range(35):
        eta, d_eta = viscosity_and_deriv(s, p)
        res = s * eta - t
        if np.max(np.abs(res)) <= tol * (1.0 + np.max(t)):
            break
        d_psi = eta + s * d_eta
        s = np.maximum(0.0, s - res / d_psi)
    return s


def vector_fluidity_and_jacobian(tau: np.ndarray, p: CarreauYasudaParams) -> tuple[np.ndarray, np.ndarray]:
    """Return `(Phi(tau), J_Phi(tau))` for `tau` of shape `(..., 2)` ([Claim: CB-02])."""
    tau = np.asarray(tau, dtype=float)
    tmag = np.linalg.norm(tau, axis=-1)
    gdot = scalar_fluidity(tmag, p)
    eta, d_eta = viscosity_and_deriv(gdot, p)
    inv_eta = 1.0 / eta
    phi = tau * inv_eta[..., None]

    denom = eta + gdot * d_eta
    alpha = np.where(tmag > 1e-15, (gdot * d_eta) / denom, 0.0)
    t_hat = np.where(tmag[..., None] > 1e-15, tau / np.maximum(tmag[..., None], 1e-30), 0.0)
    eye = np.broadcast_to(np.eye(2), tau.shape[:-1] + (2, 2))
    outer = t_hat[..., :, None] * t_hat[..., None, :]
    j_phi = inv_eta[..., None, None] * (eye - alpha[..., None, None] * outer)
    return phi, j_phi


def solve_film_flux_bjs(
    h: float,
    G: np.ndarray,
    Vs: np.ndarray,
    p: CarreauYasudaParams,
    L_slip_plus: float = 0.0,
    L_slip_minus: float = 0.0,
    n_quad: int = 16,
    with_sensitivities: bool = False,
) -> dict[str, np.ndarray]:
    """Solve through-thickness Couette-Poiseuille-slip balance at `(h, G, Vs)`.

    Here `L_slip_pm = delta_dep_pm + L_BJS_pm` denotes the physical nanometric slip/depletion
    sublayer thickness [m], giving linear wall slip `v_slip_pm = (L_slip_pm / eta_int) * tau_pm`.
    For an impermeable upper implant (`L_slip_plus = 0`) and Newtonian viscosity `eta0`,
    setting `ell_minus = (eta0 / eta_int) * L_slip_minus` recovers Jager & Mikelic (2000) Eq. (104):
        `Q_Poiseuille = -(h^3 / (12 * eta0)) * ((h + 4 * ell_minus) / (h + ell_minus)) * G`.
    """
    G = np.asarray(G, dtype=float).reshape(2)
    Vs = np.asarray(Vs, dtype=float).reshape(2)
    xi_q, w_q = leggauss(n_quad)
    z_q = 0.5 * h * xi_q
    wz_q = 0.5 * h * w_q
    c_p = L_slip_plus / p.eta_int
    c_m = L_slip_minus / p.eta_int

    tau0 = p.eta0 * Vs / (h + p.eta0 * (c_p + c_m))
    for _ in range(35):
        tau_q = tau0[None, :] + z_q[:, None] * G[None, :]
        phi_q, jphi_q = vector_fluidity_and_jacobian(tau_q, p)
        tau_p = tau0 + 0.5 * h * G
        tau_m = tau0 - 0.5 * h * G
        res = np.sum(wz_q[:, None] * phi_q, axis=0) + c_p * tau_p + c_m * tau_m - Vs
        if np.linalg.norm(res) <= 1e-13 * (1.0 + np.linalg.norm(Vs) + h * np.linalg.norm(G) / p.eta0):
            break
        M_mat = np.sum(wz_q[:, None, None] * jphi_q, axis=0) + (c_p + c_m) * np.eye(2)
        det_m = M_mat[0, 0] * M_mat[1, 1] - M_mat[0, 1] * M_mat[1, 0]
        tau0 = np.array([
            tau0[0] - (M_mat[1, 1] * res[0] - M_mat[0, 1] * res[1]) / det_m,
            tau0[1] - (-M_mat[1, 0] * res[0] + M_mat[0, 0] * res[1]) / det_m,
        ])

    tau_q = tau0[None, :] + z_q[:, None] * G[None, :]
    phi_q, jphi_q = vector_fluidity_and_jacobian(tau_q, p)
    tau_p = tau0 + 0.5 * h * G
    tau_m = tau0 - 0.5 * h * G
    M_mat = np.sum(wz_q[:, None, None] * jphi_q, axis=0) + (c_p + c_m) * np.eye(2)
    C_mat = np.sum((wz_q * z_q)[:, None, None] * jphi_q, axis=0) + 0.5 * h * (c_p - c_m) * np.eye(2)
    D_mat = np.sum((wz_q * (z_q ** 2))[:, None, None] * jphi_q, axis=0) + 0.25 * (h ** 2) * (c_p + c_m) * np.eye(2)

    det_m = M_mat[0, 0] * M_mat[1, 1] - M_mat[0, 1] * M_mat[1, 0]
    inv_M = np.array([[M_mat[1, 1], -M_mat[0, 1]], [-M_mat[1, 0], M_mat[0, 0]]]) / det_m

    Q_tilde = 0.5 * h * (c_m * tau_m - c_p * tau_p) - np.sum((wz_q * z_q)[:, None] * phi_q, axis=0)
    J_tau0_G = -(inv_M @ C_mat)
    J_Q_G = C_mat.T @ (inv_M @ C_mat) - D_mat

    out: dict[str, np.ndarray] = {
        "tau0": tau0,
        "tau_plus": tau_p,
        "tau_minus": tau_m,
        "Q_tilde": Q_tilde,
        "J_Q_G": J_Q_G,
        "A_mob": -J_Q_G,
        "J_tau0_G": J_tau0_G,
        "z_q": z_q,
        "wz_q": wz_q,
        "tau_q": tau_q,
        "phi_q": phi_q,
    }

    if with_sensitivities:
        # Exact Leibniz sensitivity wrt h
        phi_pm, _ = vector_fluidity_and_jacobian(np.stack([tau_p, tau_m], axis=0), p)
        phi_plus, phi_minus = phi_pm[0], phi_pm[1]
        dR_dh = 0.5 * (phi_plus + phi_minus) + 0.5 * (c_p - c_m) * G
        dtau0_dh = -(inv_M @ dR_dh)
        dQ_dh = (
            0.5 * (c_m * tau_m - c_p * tau_p)
            + 0.5 * h * (c_m * (dtau0_dh - 0.5 * G) - c_p * (dtau0_dh + 0.5 * G))
            - 0.25 * h * (phi_plus - phi_minus)
            - np.sum((wz_q * z_q)[:, None, None] * jphi_q, axis=0) @ dtau0_dh
        )
        # Exact parameter sensitivities wrt (eta0, lambda_c, n, a)
        gdot_q = np.linalg.norm(phi_q, axis=-1)
        eta_q, deta_dgdot = viscosity_and_deriv(gdot_q, p)
        deta_dth = viscosity_param_partials(gdot_q, p)  # (n_quad, 4)
        denom = (eta_q + gdot_q * deta_dgdot)[:, None]  # (n_quad, 1)
        # At fixed tau, dPhi / dtheta_k = -(d_eta / dtheta_k) / (eta + gdot * eta') * Phi
        dphi_dth = -(deta_dth / denom)[:, None, :] * phi_q[:, :, None]  # (n_quad, 2, 4)
        dR_dth = np.sum(wz_q[:, None, None] * dphi_dth, axis=0)         # (2, 4)
        dtau0_dth = -(inv_M @ dR_dth)                                   # (2, 4)
        C_int = np.sum((wz_q * z_q)[:, None, None] * jphi_q, axis=0)
        dQ_dth = (
            0.5 * h * (c_m - c_p) * dtau0_dth
            - C_int @ dtau0_dth
            - np.sum((wz_q * z_q)[:, None, None] * dphi_dth, axis=0)
        )
        out["dtau0_dh"] = dtau0_dh
        out["dQ_tilde_dh"] = dQ_dh
        out["dtau0_dtheta4"] = dtau0_dth
        out["dQ_tilde_dtheta4"] = dQ_dth

    return out
