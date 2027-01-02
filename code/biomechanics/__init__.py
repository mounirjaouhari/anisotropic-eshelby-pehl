"""Three-dimensional curved tibiofemoral condyle kinematics and periodic limit-cycle co-design.

Implements Section 7 and Appendix B:
  - periodic, kinematically closed gait surrogate of ISO 14243-3 type (axial load, sagittal roll-glide,
    internal-external rotation);
  - Stage-I Eshelby condylar laser orientation and aspect-ratio atlas;
  - Stage-II reduced-order multi-cycle limit-cycle model and constrained multi-start co-optimization.
"""
from __future__ import annotations

from .condyle_jcurve_geometry import (
    CondyleJCurveSpec,
    condyle_jcurve_radius,
    evaluate_3d_jcurve_surface_kinematics,
    evaluate_jcurve_gait_waveforms,
    jcurve_gait_summary,
    kidney_plateau_levelset,
)
from .iso14243_knee_kinematics import (
    ISO14243KneeCycle,
    atlas_zone_statistics,
    compute_condyle_3zone_laser_atlas,
    evaluate_condyle_gait_regime,
    evaluate_gait_waveforms,
    gait_waveform_summary,
    local_sliding_and_entrainment,
    run_four_regime_clinical_codesign,
)

__all__ = [
    "CondyleJCurveSpec",
    "ISO14243KneeCycle",
    "atlas_zone_statistics",
    "compute_condyle_3zone_laser_atlas",
    "condyle_jcurve_radius",
    "evaluate_3d_jcurve_surface_kinematics",
    "evaluate_condyle_gait_regime",
    "evaluate_gait_waveforms",
    "evaluate_jcurve_gait_waveforms",
    "gait_waveform_summary",
    "jcurve_gait_summary",
    "kidney_plateau_levelset",
    "local_sliding_and_entrainment",
    "run_four_regime_clinical_codesign",
]
