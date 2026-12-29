"""Three-dimensional curved tibiofemoral condyle kinematics and ISO 14243-3 periodic limit-cycle co-design.

Implements Section 7 and Appendix B (Eqs. B.1--B.6):
  - ISO 14243-3 human walking stance load, sagittal roll-glide, and screw-home axial rotation waveforms;
  - Stage-I viscoelastic Eshelby three-zone condylar laser orientation and eccentricity atlas;
  - Stage-II multi-cycle periodic limit-cycle PEHL consolidation and 4-regime L-BFGS-B co-optimization.
"""
from __future__ import annotations

from .iso14243_knee_kinematics import (
    ISO14243KneeCycle,
    compute_condyle_3zone_laser_atlas,
    evaluate_condyle_gait_regime,
    evaluate_gait_waveforms,
    local_sliding_and_entrainment,
    run_four_regime_clinical_codesign,
)

__all__ = [
    "ISO14243KneeCycle",
    "compute_condyle_3zone_laser_atlas",
    "evaluate_condyle_gait_regime",
    "evaluate_gait_waveforms",
    "local_sliding_and_entrainment",
    "run_four_regime_clinical_codesign",
]
