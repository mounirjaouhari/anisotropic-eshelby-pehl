# Execution Environment Specification

- **Language:** Python $`\ge 3.10`$ (100% open-source scientific stack under the [MIT License](LICENSE); zero proprietary software required for the 2D/3D verification suites, the monolithic 3D coupled Biot–Donnan–Reynolds–Eshelby condylar co-design study, and the standalone WebGL 3D digital twin).
- **Core dependencies (`requirements.txt` / `pyproject.toml`):**
  - `numpy >= 1.26`
  - `scipy >= 1.12`
  - `matplotlib >= 3.8`
- **Interactive 3D Digital Twin (`viewer_3d/condyle_pehl_digital_twin.html`):** Modern HTML5 / WebGL2 browser (Three.js r162 PBR viewport with built-in offline Canvas2D fallback; zero build step or server required).
- **Determinism:** Single-thread BLAS/OpenMP pinning (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), fixed random seeds (`numpy.random.default_rng(20261230)`), strict IEEE-754 double precision, and complex-step (`1e-30j`) / second-order Taylor derivative verification gates.
- **Reference run (2026-12-31, numbers of the article):** Python `3.15.2`, NumPy `2.5.5`, SciPy `1.18.1`, Matplotlib `3.11.2`, Windows 11, single thread. The complete run `python reproduce_all.py` takes about 43 minutes on this machine (`CB-05` about 2.3 min, `CB-06` about 3.9 min, `CB-07` about 1.1 min, `CB-08` about 35.4 min); repeated runs return bit-identical JSON data, tables and PNG figures. The Stage-II 3D PDE-adjoint optimizer of `CB-08` uses SciPy's SLSQP: with another SciPy release its iterates, and therefore the last printed digits of the `CB-08` results, may differ, whereas the assertion gates of the suites do not depend on those digits.
