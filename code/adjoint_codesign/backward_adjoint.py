"""Discrete-consistent backward-Euler transpose adjoint solver (Section 5.2, Eq. 41; Claim `CB-07`).

Differentiates the implicit backward-Euler forward residual
    `R^n(Y^n, Y^{n-1}) = M_evol (Y^n - Y^{n-1}) / dt_n + F_stat^n(Y^n) = 0`
directly at the discrete level to eliminate differentiate-then-discretize commutator errors in
quasi-Newton PDE-constrained optimization.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_discrete_backward_adjoint(
    jacobians_fwd: Sequence[sp.spmatrix | np.ndarray],
    M_evol: sp.spmatrix | np.ndarray,
    dJ_dY_steps: Sequence[np.ndarray],
    dt_steps: Sequence[float],
) -> list[np.ndarray]:
    """Solve the backward-in-time transpose adjoint recurrence for `n = N_t, ..., 1`.

    Solves at each discrete step `n` (with terminal condition `Lambda^{N_t + 1} = 0`):
        `(J_fwd^n)^T Lambda^n = -(dJ / dY^n)^T + (1 / dt_{n+1}) M_evol^T Lambda^{n+1}`.

    Parameters
    ----------
    jacobians_fwd : Sequence[sp.spmatrix | np.ndarray]
        Converged forward Newton Jacobians `J_fwd^n = M_evol / dt_n + dF_stat^n / dY^n` of shape
        `(N_dof, N_dof)` for `n = 0, ..., N_t - 1`.
    M_evol : sp.spmatrix | np.ndarray
        Constant evolution operator `M_evol` of shape `(N_dof, N_dof)` multiplying `(Y^n - Y^{n-1}) / dt_n`.
    dJ_dY_steps : Sequence[np.ndarray]
        Partial state derivatives `(dJ / dY^n)^T` of shape `(N_dof,)` weighted by quadrature step `dt_n`.
    dt_steps : Sequence[float]
        Positive time-step sizes `dt_n` [s] for `n = 0, ..., N_t - 1`.

    Returns
    -------
    list[np.ndarray]
        Discrete adjoint multiplier vectors `[Lambda^1, ..., Lambda^{N_t}]`, each of shape `(N_dof,)`.
    """
    N = len(jacobians_fwd)
    lambdas: list[np.ndarray] = [np.zeros_like(dJ_dY_steps[0]) for _ in range(N)]
    M_T = M_evol.T
    for n in range(N - 1, -1, -1):
        rhs = -np.asarray(dJ_dY_steps[n], dtype=float).copy()
        if n < N - 1:
            rhs = rhs + (1.0 / dt_steps[n + 1]) * (M_T @ lambdas[n + 1])
        J_T = jacobians_fwd[n].T
        if sp.issparse(J_T):
            lambdas[n] = spla.spsolve(J_T.tocsc(), rhs)
        else:
            lambdas[n] = np.linalg.solve(J_T, rhs)
    return lambdas
