"""Spectral periodic Helmholtz-Sobolev `H^1_per(Y)` shape-gradient projection (Section 5.1; Claim `CB-07`).

Maps raw `L^2(Y)` sensitivity densities wrt the periodic micro-texture profile `chi(y)` onto smooth,
slope-bounded, zero-mean ascent/descent directions on the two-dimensional unit torus `Y = [0, 1)^2`
using exact 2D Fast Fourier Transform diagonalization.
"""
from __future__ import annotations

import numpy as np


def project_sobolev_gradient_fft(
    g_L2: np.ndarray,
    chi_current: np.ndarray,
    gamma0: float = 1.0e-3,
    gamma1: float = 1.0e-4,
) -> np.ndarray:
    """Compute the zero-mean `H^1_per(Y)` Riesz gradient `G_chi` of the regularized cell functional.

    Solves the periodic Helmholtz elliptic problem on `Y = [0, 1)^2`:
        `(-gamma1 * Lap_y + gamma0) G_chi = (-gamma1 * Lap_y + gamma0) chi_current + (g_L2 - <g_L2>_Y)`,
    subject to the zero-mean gauge `<G_chi>_Y = 0`.

    Parameters
    ----------
    g_L2 : np.ndarray
        Discrete `L^2(Y)` shape derivative array of shape `(ny, nx)`.
    chi_current : np.ndarray
        Current dimensionless periodic micro-texture profile `chi(y)` of shape `(ny, nx)` [-].
    gamma0 : float, default=1.0e-3
        Zero-order Tikhonov regularization weight `gamma_0 > 0` [-].
    gamma1 : float, default=1.0e-4
        First-order `H^1_per` slope-regularization weight `gamma_1 > 0` [-].

    Returns
    -------
    np.ndarray
        Smooth zero-mean periodic `H^1_per(Y)` gradient `G_chi` of shape `(ny, nx)` [-].
    """
    g = np.asarray(g_L2, dtype=float)
    chi = np.asarray(chi_current, dtype=float)
    ny, nx = g.shape
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=1.0 / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=1.0 / ny)
    KX, KY = np.meshgrid(kx, ky)
    k2 = KX ** 2 + KY ** 2

    g_zero_mean = g - np.mean(g)
    rhs_hat = (gamma0 + gamma1 * k2) * np.fft.fft2(chi) + np.fft.fft2(g_zero_mean)
    denom = np.where(k2 == 0.0, 1.0, gamma0 + gamma1 * k2)
    G_hat = rhs_hat / denom
    G_hat[0, 0] = 0.0  # Enforce exact zero-mean gauge <G_chi>_Y = 0
    return np.real(np.fft.ifft2(G_hat))
