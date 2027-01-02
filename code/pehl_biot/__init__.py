"""Stratified osmotic Holmes-Mow Biot poroelasticity and monolithic Biot-Reynolds PEHL solver.

Implements Section 2 (Theorem 2.1) and Section 5.2 (Eq. 41):
  - `mixed_biot_reynolds`: Three-zone (SZ/MZ/DZ) Wan-Guo-Mow conewise collagen-reinforced osmotic
    cartilage constitutive laws, Holmes-Mow hydraulic vs. Darcy permeability, smooth mixed-lubrication
    contact indicator `chi_mix(h_bar)`, Ateshian load-sharing friction, and Moreau-Yosida cavitation.
  - `coupled_pehl_solver`: Monolithic backward-Euler coupled Biot-Reynolds solver with complex-step
    exact Newton Jacobians, Helmholtz free-energy passivity audit, and discrete transpose adjoint.
"""
from __future__ import annotations

from .condyle_3d_pehl_solver import Condyle3DPEHLSolver
from .coupled_pehl_solver import CoupledStripPEHLSolver
from .mixed_biot_reynolds import (
    StratifiedCartilageParams,
    ateshian_load_sharing_friction,
    conewise_fibril_tension_stress,
    donnan_osmotic_pressure,
    holmes_mow_hydraulic_permeability,
    migrating_contact_peclet,
    mixed_contact_indicator,
    moreau_yosida_cavitation,
    zone_profiles,
)

__all__ = [
    "Condyle3DPEHLSolver",
    "CoupledStripPEHLSolver",
    "StratifiedCartilageParams",
    "ateshian_load_sharing_friction",
    "conewise_fibril_tension_stress",
    "donnan_osmotic_pressure",
    "holmes_mow_hydraulic_permeability",
    "migrating_contact_peclet",
    "mixed_contact_indicator",
    "moreau_yosida_cavitation",
    "zone_profiles",
]
