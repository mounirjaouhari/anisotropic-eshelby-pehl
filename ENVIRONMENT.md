# Execution Environment Specification

- **Language:** Python $`\ge 3.10`$ (100% open-source scientific stack under the [MIT License](LICENSE); zero proprietary software required for core verification and 3D ISO 14243-3 condyle co-design).
- **Core dependencies (`requirements.txt` / `pyproject.toml`):**
  - `numpy >= 1.26`
  - `scipy >= 1.12`
  - `matplotlib >= 3.8`
- **Optional high-performance PDE / CAD extensions:** FEniCSx (`dolfinx >= 0.8`, `petsc4py`) or MATLAB R2026a / COMSOL Multiphysics 6.4 for cross-platform 3D validation.
- **Determinism:** Single-thread BLAS/OpenMP pinning (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), fixed random seeds (`numpy.random.default_rng(20261224)`), strict IEEE-754 double precision, and complex-step (`1e-30j`) / second-order Taylor derivative verification gates.
