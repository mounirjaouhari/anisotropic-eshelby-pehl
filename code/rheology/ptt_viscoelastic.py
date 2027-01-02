"""Phan-Thien-Tanner (PTT) network viscoelasticity (Phan-Thien & Tanner 1977, JNNFM 2, 353-365),
closed-form Cardano stretch root, and exact first-order (in the cell Deborah number) thin-film closure
(Section 3.2, Formal Results 3.4--3.5 & Supplement Sections SM1--SM3; Claim `CB-03`).

Manuscript equations implemented:
  - Multi-mode polymer split `eta_p = beta_ve * (eta_0 - eta_inf)` avoiding zero-shear viscosity
    double-counting, paired with the affine upper-convected PTT network law (`xi = 0`), together with
    the admissibility ratio `eta_p / f_0(gdot) <= eta_CY(gdot) - eta_inf` of the split.
  - Closed-form Cardano stretch factor `f_0^3 - f_0^2 = 2 * kappa_ptt * (lambda_ve * gdot)^2`
    yielding sub-quadratic normal-stress growth `N_1 ~ gdot^{2/3}` and stretch-damped relaxation
    `lambda_eff = lambda_ve / f_0`.
  - Exact first-order memory correction `a^(1,mem)` of the terminal-mode shear-stress vector and exact
    first-order film flux `Q_VE^(1)` (Green-kernel projection of the normal-stress divergence and of the
    shear-stress relaxation through the tangent fluidity of the base flow).
  - Supplement: non-affine Gordon-Schowalter strand-slip extension (`xi in (0, 0.2]`,
    `N_2 / N_1 = -xi / 2`).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .carreau_yasuda import CarreauYasudaParams, solve_film_flux_bjs, viscosity_and_deriv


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


def _stretch_factor(gmag: np.ndarray, lambda_ve: float, kappa_ptt: float) -> np.ndarray:
    return cardano_stretch_factor(gmag, PTTParams(eta0=1.0, eta_inf=0.0, lambda_ve=lambda_ve, kappa_ptt=kappa_ptt))


def multimode_split_ratio(
    p: CarreauYasudaParams,
    lambda_ve: float,
    kappa_ptt: float = 0.05,
    beta_ve: float = 0.12,
    gdot_max: float = 1.0e6,
    n_grid: int = 240,
) -> tuple[float, float]:
    """Admissibility of the multi-mode split: return `(max_ratio, gdot_at_max)` of
    `[eta_p / f_0(gdot)] / [eta_CY(gdot) - eta_inf]` over `gdot in [1e-2, gdot_max]`.

    The terminal network mode carries the viscometric shear stress `(eta_p / f_0) * gdot`, which must not
    exceed the polymeric part `(eta_CY - eta_inf) * gdot` of the total Carreau-Yasuda flow curve; otherwise
    the remaining fast modes would carry a negative viscosity. A ratio `<= 1` over the operating window
    (film, squeeze and needle shear rates) is therefore required of every admissible hydrogel.
    """
    if lambda_ve <= 0.0 or beta_ve <= 0.0:
        return 0.0, 0.0
    g = np.logspace(-2.0, np.log10(gdot_max), n_grid)
    eta_p = beta_ve * (p.eta0 - p.eta_inf)
    f0 = _stretch_factor(g, lambda_ve, kappa_ptt)
    eta_cy = viscosity_and_deriv(g, p)[0]
    ratio = (eta_p / f0) / np.maximum(eta_cy - p.eta_inf, 1.0e-300)
    k = int(np.argmax(ratio))
    return float(ratio[k]), float(g[k])


def ptt_first_order_memory_stress(
    gamma: np.ndarray,
    D_gamma: np.ndarray,
    L_tau: np.ndarray,
    eta_p: float,
    lambda_ve: float,
    kappa_ptt: float = 0.05,
) -> np.ndarray:
    """Exact first-order memory correction `a^(1,mem)` of the terminal-mode shear-stress vector at fixed
    shear rate (Formal Result 3.4(ii), Eq. (ptt-memory-stress)).

    Parameters
    ----------
    gamma : (..., 2)
        Base shear-rate vector `d_z v_tau`.
    D_gamma : (..., 2)
        Material derivative `(d_t + v . grad_tau + w d_z) gamma` along the base flow in the texture frame.
    L_tau : (..., 2, 2)
        Tangential velocity gradient `L[a, b] = d v_a / d x_b` of the base flow.

    With `e = gamma / |gamma|`, `f_0` the Cardano root at `|gamma|`, and `c = 2 (f_0 - 1) / (3 f_0 - 2)`:

        a^(1,mem) = -(lambda_ve * eta_p / f_0^2) * { D_gamma - L gamma + 3 tr(L) gamma
                      - c (5 - 3 c) / 2 * (e . D_gamma) e + (3 c / 2) |gamma| (e . L e - tr L) e }.

    The Oldroyd-B limit is `kappa_ptt = 0` (`f_0 = 1`, `c = 0`). The expression follows from the linearization
    of the affine PTT law around viscometric shear with `tau_zz^(0) = -(2 eta_p / f_0) tr(L)` and the
    first-order stretch-factor perturbation `f^(1) = (kappa lambda / eta_p) tr T^(1)`.
    """
    gamma = np.asarray(gamma, dtype=float)
    D_gamma = np.asarray(D_gamma, dtype=float)
    L_tau = np.asarray(L_tau, dtype=float)
    g = np.linalg.norm(gamma, axis=-1)
    e = gamma / np.maximum(g, 1.0e-300)[..., None]
    f0 = _stretch_factor(g, lambda_ve, kappa_ptt)
    c = 2.0 * (f0 - 1.0) / (3.0 * f0 - 2.0)
    tr_L = L_tau[..., 0, 0] + L_tau[..., 1, 1]
    L_g = np.einsum("...ab,...b->...a", L_tau, gamma)
    e_Dg = np.sum(e * D_gamma, axis=-1)
    e_L_e = np.einsum("...a,...ab,...b->...", e, L_tau, e)
    vec = (
        D_gamma - L_g + 3.0 * tr_L[..., None] * gamma
        - (0.5 * c * (5.0 - 3.0 * c) * e_Dg)[..., None] * e
        + (1.5 * c * g * (e_L_e - tr_L))[..., None] * e
    )
    return -(lambda_ve * eta_p / f0 ** 2)[..., None] * vec


def ptt_normal_stress_divergence(
    gamma: np.ndarray,
    grad_gamma: np.ndarray,
    eta_p: float,
    lambda_ve: float,
    kappa_ptt: float = 0.05,
) -> np.ndarray:
    """Tangential divergence (at fixed physical `z`) of the leading-order normal-stress tensor
    `T^(0) = (2 lambda_ve eta_p / f_0^2) gamma (x) gamma`:

        div_tau T^(0) = (2 lambda_ve eta_p / f_0^2) * [ (div_tau gamma) gamma + q - 2 c (e . q) e ],
        q := (gamma . grad_tau) gamma,

    with `grad_gamma[..., i, a] = d gamma_i / d x_a`.
    """
    gamma = np.asarray(gamma, dtype=float)
    grad_gamma = np.asarray(grad_gamma, dtype=float)
    g = np.linalg.norm(gamma, axis=-1)
    e = gamma / np.maximum(g, 1.0e-300)[..., None]
    f0 = _stretch_factor(g, lambda_ve, kappa_ptt)
    c = 2.0 * (f0 - 1.0) / (3.0 * f0 - 2.0)
    q = np.einsum("...a,...ia->...i", gamma, grad_gamma)
    div_gamma = grad_gamma[..., 0, 0] + grad_gamma[..., 1, 1]
    return (2.0 * lambda_ve * eta_p / f0 ** 2)[..., None] * (
        div_gamma[..., None] * gamma + q - (2.0 * c * np.sum(e * q, axis=-1))[..., None] * e
    )


def first_order_viscoelastic_flux(
    zeta: np.ndarray,
    wz: np.ndarray,
    J_phi: np.ndarray,
    Sigma: np.ndarray,
    S_plus: np.ndarray,
    S_minus: np.ndarray,
    h: float,
    c_plus: float = 0.0,
    c_minus: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact first-order film flux of Formal Result 3.4(ii), Eq. (qve-flux):

        Q_VE^(1) = int (zeta I - C M^{-1}) J_Phi(zeta) Sigma(zeta) dzeta
                   + c_+ ((h/2) I - C M^{-1}) S_+ - c_- ((h/2) I + C M^{-1}) S_-,

    where `zeta in [-h/2, h/2]` is measured from the mid-surface, `J_Phi` is the tangent fluidity of the base
    flow, `Sigma = S + a^(1,mem)` with `S(zeta) = int_0^zeta div_tau T^(0) dzeta'`, `S_pm = S(+-h/2)`, and
    `M`, `C`, `D` are the moment matrices of Proposition 3.2. Returns `(Q_VE, A)` with `A = D - C M^{-1} C`.

    Parameters
    ----------
    zeta, wz : (n,)
        Quadrature nodes and weights across the gap.
    J_phi : (n, 2, 2)
        Tangent fluidity of the base flow at the nodes.
    Sigma : (n, 2)
        First-order stress source at the nodes.
    """
    I2 = np.eye(2)
    M = np.einsum("q,qab->ab", wz, J_phi) + (c_plus + c_minus) * I2
    C = np.einsum("q,qab->ab", wz * zeta, J_phi) + 0.5 * h * (c_plus - c_minus) * I2
    D = np.einsum("q,qab->ab", wz * zeta ** 2, J_phi) + 0.25 * h ** 2 * (c_plus + c_minus) * I2
    C_Minv = C @ np.linalg.inv(M)
    A = D - C_Minv @ C
    kernel = zeta[:, None, None] * I2[None] - C_Minv[None]
    Q = np.einsum("q,qab,qbc,qc->a", wz, kernel, J_phi, Sigma)
    Q = Q + c_plus * ((0.5 * h * I2 - C_Minv) @ np.asarray(S_plus, dtype=float))
    Q = Q - c_minus * ((0.5 * h * I2 + C_Minv) @ np.asarray(S_minus, dtype=float))
    return Q, A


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
    """Compute the depth-averaged leading-order normal-stress tensor `N1_bar(h, G, Vs)` and the
    depth-averaged effective relaxation time `lambda_eff` for the multi-mode Carreau-PTT hierarchy
    (`lambda_ve = 0` gives `N1_bar = 0`).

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
        return {"N1_bar": np.zeros((2, 2)), "lambda_eff_mean": 0.0, "film": film}
    eta_p = max(beta_ve * (cy_params.eta0 - cy_params.eta_inf), 1.0e-12)
    phi_q = film["phi_q"]      # (n_quad, 2) = d_z v_tau(z)
    wz_q = film["wz_q"]        # (n_quad,)

    gmag_q = np.linalg.norm(phi_q, axis=-1)
    f0_q = _stretch_factor(gmag_q, lambda_ve, kappa_ptt)
    tau_poly = (eta_p / f0_q)[:, None] * phi_q
    N1_q = (2.0 * lambda_ve / eta_p) * (tau_poly[:, :, None] * tau_poly[:, None, :])  # (n_quad, 2, 2)

    N1_bar = np.sum(wz_q[:, None, None] * N1_q, axis=0) / h
    lam_eff_mean = float(np.sum(wz_q * (lambda_ve / f0_q)) / h)
    return {"N1_bar": N1_bar, "lambda_eff_mean": lam_eff_mean, "film": film}
