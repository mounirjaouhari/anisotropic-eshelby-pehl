"""Two-dimensional periodic unit-cell Reynolds homogenization and 4-mode single-Cholesky adjoint.

Implements Theorem 3.3 (periodic two-scale Reynolds-Carreau-BJS cell problem on `Y = [0, 1)^2`) and
Proposition 5.1(ii) (four universal cellular adjoint modes on a single factorized SPD cell stiffness).
"""
from __future__ import annotations

from .cell_reynolds_solver import (
    build_periodic_torus_mesh,
    elliptical_gaussian_laser_profile,
    smooth_lower_bounded_gap,
    solve_periodic_cell_problem,
)

__all__ = [
    "build_periodic_torus_mesh",
    "elliptical_gaussian_laser_profile",
    "smooth_lower_bounded_gap",
    "solve_periodic_cell_problem",
]
