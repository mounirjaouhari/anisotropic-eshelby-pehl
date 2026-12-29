"""Discrete-consistent backward-Euler transpose adjoint and periodic Helmholtz-Sobolev filtering.

Implements the time-discrete adjoint recurrence (Section 5.2, Eq. 41) and spectral `H^1_per(Y)`
zero-mean shape-gradient projection on `Y = [0, 1)^2`.
"""
from __future__ import annotations

from .backward_adjoint import solve_discrete_backward_adjoint
from .sobolev_helmholtz import project_sobolev_gradient_fft

__all__ = [
    "project_sobolev_gradient_fft",
    "solve_discrete_backward_adjoint",
]
