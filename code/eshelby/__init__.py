"""Anisotropic non-Newtonian Eshelby theory, 2D quasilinear exterior FEM, and structure tensors.

Implements Section 4 of the article:
  - Theorem 4.1: Matrix-square-root-free exterior DtN reaction `D_ext = sqrt(det A_out) S_{r,phi}^2`
    and uniform nonlinear interior pressure-gradient jump `g_in(r, phi)`.
  - Proposition 4.2: Body-fitted 2D P1 finite-element solver for the quasilinear Carreau-Yasuda
    exterior transmission problem on `B_{R_inf}(0)`.
  - Theorem 4.3 & Corollary 4.4: Non-commutative resolvent viscoelastic structure tensor `M_cost^VE`,
    closed-form rational dimple aspect-ratio law `r*`, and `N1` herringbone angular shift.
"""
from __future__ import annotations

from .anisotropic_eshelby import (
    assemble_viscoelastic_structure_tensor,
    build_conformal_ellipse_fem_mesh,
    exterior_reaction_tensor_Dext,
    optimal_groove_from_structure_tensor,
    shape_tensor_S,
    solve_eshelby_interior_gradient,
    solve_exterior_transmission_fem_2d,
)

__all__ = [
    "assemble_viscoelastic_structure_tensor",
    "build_conformal_ellipse_fem_mesh",
    "exterior_reaction_tensor_Dext",
    "optimal_groove_from_structure_tensor",
    "shape_tensor_S",
    "solve_eshelby_interior_gradient",
    "solve_exterior_transmission_fem_2d",
]
