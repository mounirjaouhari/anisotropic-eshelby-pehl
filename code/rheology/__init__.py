"""Non-Newtonian Carreau-Yasuda fluidity, Cardano Phan-Thien-Tanner viscoelasticity, and 21G syringe laws.

Implements the constitutive and rheological operators of Sections 2.2, 3.1, 3.2, and 5.2:
  - `carreau_yasuda`: Carreau-Yasuda viscosity, Legendre-Fenchel fluidity inversion, and asymmetric
    steric-depletion/Beavers-Joseph-Saffman through-thickness Poiseuille-Couette-slip solver.
  - `ptt_viscoelastic`: Affine and Gordon-Schowalter Phan-Thien-Tanner normal-stress moments via
    Cardano's closed-form stretch root.
  - `injectability_wr`: Algebraic Weissenberg-Rabinowitsch-Bagley 21G syringe extrusion constraint.
"""
from __future__ import annotations

from .carreau_yasuda import (
    CarreauYasudaParams,
    scalar_fluidity,
    solve_film_flux_bjs,
    vector_fluidity_and_jacobian,
    viscosity_and_deriv,
    viscosity_param_partials,
)
from .injectability_wr import (
    SyringeSpec,
    compute_piston_force_at_target_flow,
    evaluate_injectability_constraint,
    max_admissible_wall_shear,
    wall_normal_stress_bagley,
)
from .ptt_viscoelastic import (
    PTTParams,
    cardano_stretch_factor,
    integrated_normal_stress_moments,
    ptt_shear_and_normal_stress,
)

__all__ = [
    "CarreauYasudaParams",
    "PTTParams",
    "SyringeSpec",
    "cardano_stretch_factor",
    "compute_piston_force_at_target_flow",
    "evaluate_injectability_constraint",
    "integrated_normal_stress_moments",
    "max_admissible_wall_shear",
    "ptt_shear_and_normal_stress",
    "scalar_fluidity",
    "solve_film_flux_bjs",
    "vector_fluidity_and_jacobian",
    "viscosity_and_deriv",
    "viscosity_param_partials",
    "wall_normal_stress_bagley",
]
