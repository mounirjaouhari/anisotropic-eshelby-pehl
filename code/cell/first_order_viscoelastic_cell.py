"""Reference configurations for the exact first-order (in the cell Deborah number) viscoelastic film flux
(Section 3.2, Formal Results 3.4--3.5; Claim `CB-03`).

  - `channel_first_order_pressure_gradient`: slowly varying one-dimensional channel (flat wall sliding at `U`,
    textured wall at rest, constant total viscosity), for which the first-order pressure-gradient shift is
    known in closed form (pressure-driven limit: Boyko & Stone 2022, Eq. 3.15).
  - `homogenized_first_order_flux`: pseudo-spectral periodic cell `Y = [0, 1)^2` with a Newtonian base flow,
    used to verify that the homogenized first-order flux vanishes for centrally symmetric textures and for
    every unidirectional groove profile, and does not vanish for a cell without central symmetry.

Frame convention: the cell frame is attached to the textured wall `z = h(y)`; the flat wall `z = 0` slides at
velocity `U`; all tangential derivatives are taken at fixed physical `z`.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import LinearOperator, cg

from rheology.ptt_viscoelastic import (
    first_order_viscoelastic_flux,
    ptt_first_order_memory_stress,
    ptt_normal_stress_divergence,
)


def _cumulative_matrix(s_nodes: np.ndarray, s_targets: np.ndarray, s_ref: float = 0.5) -> np.ndarray:
    """`C[i, j] = int_{s_ref}^{s_targets[i]} l_j(s) ds` for the Lagrange basis on `s_nodes` (exact below degree n)."""
    n = len(s_nodes)
    v_inv = np.linalg.inv(np.vander(s_nodes, n, increasing=True))
    k = np.arange(n)
    out = np.zeros((len(s_targets), n))
    for i, st in enumerate(s_targets):
        out[i] = ((st ** (k + 1) - s_ref ** (k + 1)) / (k + 1)) @ v_inv
    return out


def channel_first_order_pressure_gradient(
    h: float,
    dh_dx: float,
    U: float,
    flux: float,
    eta0: float,
    eta_p: float,
    lambda_ve: float,
    kappa_ptt: float = 0.0,
    n_quad: int = 12,
) -> dict[str, float]:
    """First-order pressure-gradient shift `dp^(1)/dx` at fixed flux in a slowly varying channel.

    Returns the value given by the exact projection (`formula`), the closed form
    `-2 lambda eta_p (U h - 6 q)(2 U h - 6 q) h' / h^5` valid for `kappa_ptt = 0` (`closed_form`), and the value
    given by the depth-averaged normal-stress divergence alone (`depth_averaged_divergence`), i.e. the closure
    used in earlier versions of this work.
    """
    s, w = leggauss(n_quad)
    s = 0.5 * (s + 1.0)
    w = 0.5 * w
    z = h * s

    G = 12.0 * eta0 * (0.5 * U * h - flux) / h ** 3
    dG_dh = 12.0 * eta0 * (0.5 * U / h ** 3 - 3.0 * (0.5 * U * h - flux) / h ** 4)
    u = U * (1.0 - z / h) + G * z * (z - h) / (2.0 * eta0)
    gam = -U / h + G * (2.0 * z - h) / (2.0 * eta0)
    # derivatives along x at fixed z (through h(x) and G(h(x)))
    du_dx = (U * z / h ** 2 - G * z / (2.0 * eta0) + dG_dh * z * (z - h) / (2.0 * eta0)) * dh_dx
    dgam_dx = (U / h ** 2 - G / (2.0 * eta0) + dG_dh * (2.0 * z - h) / (2.0 * eta0)) * dh_dx
    dgam_dz = G / eta0
    w_vel = -(
        (U / h ** 2 - G / (2.0 * eta0)) * z ** 2 / 2.0 + dG_dh * (z ** 3 / 3.0 - h * z ** 2 / 2.0) / (2.0 * eta0)
    ) * dh_dx

    zeros = np.zeros_like(z)
    gamma = np.stack([gam, zeros], axis=-1)
    grad_gamma = np.zeros((n_quad, 2, 2))
    grad_gamma[:, 0, 0] = dgam_dx
    L_tau = np.zeros((n_quad, 2, 2))
    L_tau[:, 0, 0] = du_dx
    D_gamma = np.stack([u * dgam_dx + w_vel * dgam_dz, zeros], axis=-1)

    div_T = ptt_normal_stress_divergence(gamma, grad_gamma, eta_p, lambda_ve, kappa_ptt)
    a_mem = ptt_first_order_memory_stress(gamma, D_gamma, L_tau, eta_p, lambda_ve, kappa_ptt)
    C_nodes = _cumulative_matrix(s, s, 0.5) * h
    C_walls = _cumulative_matrix(s, np.array([0.0, 1.0]), 0.5) * h
    S_nodes = C_nodes @ div_T
    S_minus, S_plus = C_walls @ div_T
    J_phi = np.tile(np.eye(2) / eta0, (n_quad, 1, 1))
    Q_ve, A = first_order_viscoelastic_flux(z - 0.5 * h, h * w, J_phi, S_nodes + a_mem, S_plus, S_minus, h)

    return {
        "formula": float(Q_ve[0] / A[0, 0]),
        "closed_form": float(-2.0 * lambda_ve * eta_p * (U * h - 6.0 * flux) * (2.0 * U * h - 6.0 * flux) * dh_dx / h ** 5),
        "depth_averaged_divergence": float(np.sum(h * w * div_T[:, 0]) / h),
    }


def periodic_elliptical_gap(
    n_grid: int,
    semi_major: float,
    semi_minor: float,
    phi: float,
    depth: float,
    asymmetry: float = 0.0,
) -> np.ndarray:
    """Smooth, exactly periodic elliptical dimple `h(y) = 1 + depth * exp(-rho(y)^4) * (1 + asymmetry * sin(2 pi y_1))`.

    For `asymmetry = 0` the gap is centrally symmetric, `h(-y) = h(y)`, for every orientation `phi`.
    """
    y = np.arange(n_grid) / n_grid
    y1, y2 = np.meshgrid(y, y, indexing="ij")
    t1, t2 = 2.0 * np.pi * y1, 2.0 * np.pi * y2
    e_a = np.array([np.cos(phi), np.sin(phi)])
    e_b = np.array([-np.sin(phi), np.cos(phi)])
    m = np.outer(e_a, e_a) / semi_major ** 2 + np.outer(e_b, e_b) / semi_minor ** 2
    u1, u2 = np.sin(0.5 * t1) / np.pi, np.sin(0.5 * t2) / np.pi
    rho2 = m[0, 0] * u1 ** 2 + m[1, 1] * u2 ** 2 + 2.0 * m[0, 1] * np.sin(t1) * np.sin(t2) / (4.0 * np.pi ** 2)
    return 1.0 + depth * np.exp(-(rho2 ** 2)) * (1.0 + asymmetry * np.sin(t1))


class _SpectralCell:
    def __init__(self, a: np.ndarray):
        n = a.shape[0]
        k = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0 / n)
        self.n = n
        self.a = a
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.kx_d = self.kx.copy()
        self.ky_d = self.ky.copy()
        self.kx_d[n // 2, :] = 0.0      # drop the Nyquist mode of odd derivatives (keeps the operator real)
        self.ky_d[:, n // 2] = 0.0
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k2[0, 0] = 1.0

    def grad(self, f: np.ndarray) -> np.ndarray:
        fh = np.fft.fft2(f)
        return np.stack([np.real(np.fft.ifft2(1j * self.kx_d * fh)), np.real(np.fft.ifft2(1j * self.ky_d * fh))], axis=-1)

    def div(self, F: np.ndarray) -> np.ndarray:
        return self.grad(F[..., 0])[..., 0] + self.grad(F[..., 1])[..., 1]

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve `-div(a grad w) = rhs` for the zero-mean periodic `w` by preconditioned conjugate gradients."""
        n = self.n
        a_bar = float(np.mean(self.a))

        def apply(wv: np.ndarray) -> np.ndarray:
            return (-self.div(self.a[..., None] * self.grad(wv.reshape(n, n)))).ravel()

        def precond(rv: np.ndarray) -> np.ndarray:
            r = np.fft.fft2(rv.reshape(n, n)) / (a_bar * self.k2)
            r[0, 0] = 0.0
            return np.real(np.fft.ifft2(r)).ravel()

        rhs = rhs - rhs.mean()
        sol, info = cg(
            LinearOperator((n * n, n * n), matvec=apply), rhs.ravel(),
            M=LinearOperator((n * n, n * n), matvec=precond), rtol=1.0e-13, atol=0.0, maxiter=5000,
        )
        if info != 0:
            raise RuntimeError(f"Periodic cell solver did not converge (info={info}).")
        w = sol.reshape(n, n)
        return w - w.mean()


def homogenized_first_order_flux(
    h: np.ndarray,
    U: np.ndarray,
    G0: np.ndarray,
    eta0: float = 1.0,
    eta_p: float = 0.4,
    lambda_ve: float = 0.01,
    kappa_ptt: float = 0.0,
    n_quad: int = 10,
) -> dict[str, np.ndarray | float]:
    """Homogenized first-order flux `<Q_VE^(1) - A grad_y w^(1)>` on a periodic cell with gap `h(y)`.

    The Newtonian base cell problem `div_y(U h / 2 - (h^3 / (12 eta0)) (G0 + grad_y w0)) = 0` and the first-order
    cell problem `div_y(-A grad_y w1 + Q_VE^(1)) = 0` are solved pseudo-spectrally. Returns the mean first-order
    flux, the mean magnitude of `Q_VE^(1)` (normalization), and the two relative divergence residuals.
    """
    n = h.shape[0]
    a = h ** 3 / (12.0 * eta0)
    cell = _SpectralCell(a)
    U = np.asarray(U, dtype=float)
    G0 = np.asarray(G0, dtype=float)
    Ug = np.broadcast_to(U, (n, n, 2))

    w0 = cell.solve(-cell.div(0.5 * h[..., None] * Ug - a[..., None] * G0))
    G = G0 + cell.grad(w0)
    Q0 = 0.5 * h[..., None] * Ug - a[..., None] * G
    res0 = float(np.max(np.abs(cell.div(Q0))) / (2.0 * np.pi * np.max(np.abs(Q0))))

    gh = cell.grad(h)
    gG = np.stack([cell.grad(G[..., 0]), cell.grad(G[..., 1])], axis=-2)   # gG[..., i, a] = d_a G_i
    div_G = gG[..., 0, 0] + gG[..., 1, 1]
    s, wq = leggauss(n_quad)
    s = 0.5 * (s + 1.0)
    wq = 0.5 * wq
    C_nodes = _cumulative_matrix(s, s, 0.5)
    U_dh = np.sum(Ug * gh, axis=-1)
    G_dh = np.sum(G * gh, axis=-1)

    div_T_all, a_mem_all = [], []
    for q in range(n_quad):
        z = h * s[q]
        v = Ug * (1.0 - s[q]) + G * (z * (z - h) / (2.0 * eta0))[..., None]
        gam = -Ug / h[..., None] + G * ((2.0 * z - h) / (2.0 * eta0))[..., None]
        coef_v = Ug * (z / h ** 2)[..., None] - G * (z / (2.0 * eta0))[..., None]
        L_tau = coef_v[..., :, None] * gh[..., None, :] + (z * (z - h) / (2.0 * eta0))[..., None, None] * gG
        coef_g = Ug / (h ** 2)[..., None] - G / (2.0 * eta0)
        grad_gam = coef_g[..., :, None] * gh[..., None, :] + ((2.0 * z - h) / (2.0 * eta0))[..., None, None] * gG
        w_vel = -(
            (U_dh / h ** 2 - G_dh / (2.0 * eta0)) * z ** 2 / 2.0 + (div_G / (2.0 * eta0)) * (z ** 3 / 3.0 - h * z ** 2 / 2.0)
        )
        D_gam = np.einsum("...a,...ia->...i", v, grad_gam) + w_vel[..., None] * (G / eta0)
        div_T_all.append(ptt_normal_stress_divergence(gam, grad_gam, eta_p, lambda_ve, kappa_ptt))
        a_mem_all.append(ptt_first_order_memory_stress(gam, D_gam, L_tau, eta_p, lambda_ve, kappa_ptt))
    div_T_all = np.stack(div_T_all, axis=0)
    Sigma = np.einsum("ij,jxyc->ixyc", C_nodes, div_T_all) * h[None, ..., None] + np.stack(a_mem_all, axis=0)
    zeta = (s[:, None, None] - 0.5) * h[None]
    # no slip, constant viscosity: C = 0 and Q_VE = (1 / eta0) int zeta Sigma dzeta
    Q_ve = np.einsum("q,qxy,qxyc->xyc", wq, zeta, Sigma) * h[..., None] / eta0

    w1 = cell.solve(-cell.div(Q_ve))
    F1 = -a[..., None] * cell.grad(w1) + Q_ve
    scale = float(np.mean(np.linalg.norm(Q_ve, axis=-1)))
    res1 = float(np.max(np.abs(cell.div(F1))) / (2.0 * np.pi * np.max(np.abs(Q_ve)) + 1.0e-300))
    return {"mean_flux": F1.mean(axis=(0, 1)), "scale": scale, "residual_base": res0, "residual_first_order": res1}
