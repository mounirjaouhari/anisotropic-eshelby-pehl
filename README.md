# `anisotropic-eshelby-pehl`

[![Reproducibility CI](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl/actions/workflows/reproducibility-ci.yml/badge.svg)](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl/actions/workflows/reproducibility-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0072B2.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](ENVIRONMENT.md)
[![Verified Claims](https://img.shields.io/badge/Verified_Claims-8%2F8_(CB--01..CB--08)-009E73.svg)](#4-claim-to-script-and-output-traceability-matrix)
[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-56B4E9.svg)](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl/releases/tag/v1.0.0)
[![Manuscript: IJNLM](https://img.shields.io/badge/Manuscript-Int._J._Non--Linear_Mech.-D55E00.svg)](#6-citation)
[![DOI: 10.5281/zenodo.25737378](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25737378-1682D4.svg?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25737378)

**Anisotropic Non-Newtonian Eshelby Theory and Adjoint Bi-Scale Co-Design of Viscoelastic Hydrogels and Laser-Textured Articular Implants on Curved Porous Surfaces**

**Authors:**  
- **Mounir Jaouhari** *(Corresponding author)* — ENS, Hassan II University, Casablanca, Morocco · [ORCID: 0000-0002-2616-9889](https://orcid.org/0000-0002-2616-9889) · `mounir.jaouhari-etu@etu.univh2c.ma`  
- **Anas Rachid** — ENS, Hassan II University, Casablanca, Morocco · [ORCID: 0000-0002-7579-7005](https://orcid.org/0000-0002-7579-7005)

**Repository:** [https://github.com/mounirjaouhari/anisotropic-eshelby-pehl](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl)  
**Archive (Zenodo DOI):** [https://doi.org/10.5281/zenodo.25737378](https://doi.org/10.5281/zenodo.25737378)  
**License:** [MIT License](LICENSE)

<p align="center">
  <img src="assets/clinical_codesign_application.jpg" alt="Multiscale clinical and engineering application: 21G viscoelastic hyaluronic acid hydrogel injection paired with 3-zone femtosecond-laser-textured curved femoral condyle hemi-arthroplasty articulating against porous collagen-reinforced tibial cartilage" width="96%">
</p>
<p align="center">
  <em><strong>Multiscale clinical and tribological application.</strong> <strong>Left:</strong> Unicompartmental / focal femoral condyle hemi-arthroplasty paired with intra-articular hyaluronic acid (HA) hydrogel viscosupplementation delivered through a clinical 21G hypodermic needle. <strong>Top right:</strong> Femtosecond-laser-sculpted curved prosthetic bearing surface partitioned into inward-pumping herringbone chevrons, medial-pivot circular micro-dimple reservoirs, and peripheral sealing grooves. <strong>Bottom right:</strong> Micron-scale viscoelastic polymer-network fluid film sustained over depth-stratified, collagen-reinforced porous articular cartilage.</em>
</p>

---

## 1. Overview and Summary of the Work

This repository contains the standalone open-source Python computational framework, finite-element solvers, discrete-adjoint optimization drivers, datasets, and reproduction scripts accompanying the research article *"Anisotropic Non-Newtonian Eshelby Theory and Adjoint Bi-Scale Co-Design of Viscoelastic Hydrogels and Laser-Textured Articular Implants on Curved Porous Surfaces"*.

### Scientific Problem and Motivation

Low friction and wear resistance in diarthrodial joints rely on interstitial fluid pressurization within collagen-reinforced poroelastic cartilage rather than on a stationary hydrodynamic film, which drains by ultrafiltration into the porous tissue unless continuously replenished by migrating contact or surface micro-cavities. In focal osteoarthritis (OA) treated by unicompartmental or focal hemi-arthroplasty paired with intra-articular hyaluronic acid (HA) viscosupplementation, degradation acts on both sides of the interface:

1. **Cartilage matrix degradation** ($`\Omega_p`$): Superficial-zone (SZ) collagen fibrillation weakens tangential tensile confinement, glycosaminoglycan loss lowers the fixed charge density $`c_{\mathrm{FCD}}`$ and Donnan osmotic swelling pressure $`\pi_{\mathrm{osm}}`$, and elevated hydraulic permeability $`k_{\mathrm{hyd}}`$ accelerates interstitial pore-pressure relaxation.
2. **Synovial fluid depolymerization:** Inflammatory cleavage of HA chains reduces the zero-shear viscosity $`\eta_0`$ by two orders of magnitude and suppresses polymeric elasticity ($`N_1 \approx 0`$).

Designing a laser-textured prosthetic surface or an injectable hydrogel independently overlooks their micro-elastohydrodynamic interaction: micro-pockets machined for native osteoarthritic synovial fluid drain rapidly during stance reversals, whereas a highly shear-thinning hydrogel injected against a polished implant undergoes cumulative multi-cycle Darcy ultrafiltration into the opposing cartilage.

### Main Results

We establish a thermodynamically passive multiscale poroelastohydrodynamic lubrication (PEHL) formulation on curved Riemannian articular surfaces together with a closed-form anisotropic non-Newtonian Eshelby topological derivative and a discrete-consistent bi-scale adjoint co-design algorithm. Across 13 consecutive cycles of three-dimensional ISO 14243-3 human knee walking gait integrated to periodic limit-cycle equilibrium ($`\lvert\bar{h}^{(m)}(T_{\mathrm{cycle}}) - \bar{h}^{(m)}(0)\rvert < 10^{-5}\,\mu\mathrm{m}`$), simultaneous rheo-topographical co-design achieves **super-additive periodic film retention** while satisfying clinical 21G syringe extrudability ($`F_{\mathrm{piston}} = 24.8\,\mathrm{N} \le 25.0\,\mathrm{N}`$):

| Clinical Regime (ISO 14243-3 Periodic Limit Cycle) | $`\bar{h}_{\min}`$ ($`\mu\mathrm{m}`$) | Mean Friction $`\mu_{\mathrm{eff}}`$ | Fluid Support $`W^p / W`$ (%) | Peak Chondrocyte $`\sigma_{\mathrm{VM}}^{\mathrm{eff}}`$ (kPa) | 21G Piston Force $`F_{\mathrm{piston}}`$ (N) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Untreated OA** *(degraded fluid + polished implant)* | `0.275` | `0.1348` (`0.0739` at $`\mu_{\mathrm{eq}} = 0.12`$) | `41.6` | `857.3` | `4.4` |
| **2. Laser Texture Alone** *(textured implant + OA fluid)* | `0.275` | `0.1212` | `43.2` | `773.4` | `4.4` |
| **3. Hydrogel Alone** *(optimized HA gel + polished implant)* | `0.872` | `0.0029` | `78.7` | `258.8` | `24.8` |
| **4. Bi-Scale Co-Design** *(joint HA gel + 3-zone laser atlas)* | **`1.047`** (`3.80x`) | **`0.0024`** (`-98.2%` / `-96.8%`) | **`81.7`** | **`244.9`** (`-71.4%`) | **`24.8`** ($`\le 25.0`$) |

> **Super-additive synergy:** Separate interventions yield $`+0.000\,\mu\mathrm{m}`$ (laser alone) and $`+0.596\,\mu\mathrm{m}`$ (hydrogel alone, unrounded sum $`+0.596\,\mu\mathrm{m}`$), whereas simultaneous bi-scale co-design delivers $`+0.772\,\mu\mathrm{m}`$ (+29.4% above the sum of individual levers), maintaining full fluid-film separation above the $`3\sigma_{\mathrm{rms}} = 0.68\,\mu\mathrm{m}`$ asperity threshold throughout the walking cycle.

---

## 2. Mathematical and Physical Model of the Article

The theoretical formulation couples four mathematical building blocks, each verified deterministically by an independent numerical suite in `code/checks/`.

### 2.1 Multiscale Curved Biot–Reynolds PEHL and Steric-Depletion Slip (Section 2, Theorem 2.1)

On a curved $`\mathcal{C}^3`$ Riemannian articular mid-surface $`(\Gamma_0, g)`$ separating an upper impermeable femtosecond-laser-textured implant $`\Omega_{\mathrm{imp}}^+`$ from a lower three-zone depth-stratified (superficial SZ, middle MZ, deep DZ) cartilage layer $`\Omega_p`$ under triple scale separation $`\varepsilon_p = \ell_{\mathrm{pore}}/L \ll \delta = H_f/L \ll \varepsilon = \ell/L \ll 1`$:

**Conewise collagen-reinforced osmotic Biot poroelasticity** (in $`\Omega_p`$): Total Cauchy stress reads

$$
\boldsymbol{\sigma}_{\mathrm{tot}}(\mathbf{u}_s, p_p) = \boldsymbol{\sigma}_s^{\mathrm{cone}}\bigl(\boldsymbol{\varepsilon}(\mathbf{u}_s)\bigr) - \bigl(p_p + \pi_{\mathrm{osm}}(e_v)\bigr)\mathbf{I}_3, \qquad \mathbf{q}_p = -k_{\mathrm{hyd}}(e_v)\nabla p_p,
$$

combining Wan–Guo–Mow conewise tension-only superficial type-II collagen fibril stiffening ($`E_{\mathrm{tens,AP}}^{\mathrm{SZ}} \gg H_A`$), Donnan osmotic swelling pressure $`\pi_{\mathrm{osm}}(e_v)`$ ($`\pi_{\mathrm{osm}}'(e_v) \le 0`$), and Holmes–Mow strain-dependent hydraulic permeability $`k_{\mathrm{hyd}}(e_v) = k_0 \exp(M_k e_v)`$.

**Macromolecular steric-depletion wall slip:** Distinguishing Mow's hydraulic permeability $`k_0 \sim 2.2\times 10^{-15}\,\mathrm{m^4\,N^{-1}\,s^{-1}}`$ from geometric Darcy permeability $`K_0 = \eta_{\mathrm{int}} k_0 \sim 2.2\times 10^{-18}\,\mathrm{m^2}`$ ($`\sqrt{K_0} \approx 1.5\,\mathrm{nm}`$) shows that macroscopic slip at the lower cartilage wall ($`\mathbf{v}_{\tau}(-h/2) = \mathbf{V}^- + c_- \boldsymbol{\tau}_-`$) arises from viscosity amplification across the nanometric HA steric-exclusion sublayer $`\delta_{\mathrm{dep}}`$ plus Beavers–Joseph–Saffman pore penetration $`L_{\mathrm{BJS}}`$:

$$
\ell_-(\dot{\gamma}_-) = \frac{\eta(\dot{\gamma}_-)}{\eta_{\mathrm{int}}}\bigl(\delta_{\mathrm{dep}} + L_{\mathrm{BJS}}\bigr), \qquad c_- = \frac{\delta_{\mathrm{dep}} + L_{\mathrm{BJS}}}{\eta_{\mathrm{int}}}, \qquad \ell_+ = 0.
$$

**Mixed load-sharing friction and unilateral cavitation passivity:** Tangential cartilage traction combines homogenized viscous shear with Ateshian solid load-sharing weighted by a smooth Stribeck/Greenwood–Williamson mixed-contact indicator $`\chi_{\mathrm{mix}}(\bar{h}) \in (0, 1]`$ that vanishes under full fluid-film separation ($`\bar{h} \gg 3\sigma_{\mathrm{rms}}`$). Pairing trans-interface Darcy exudation $`\mathbf{q}_p\cdot\mathbf{n}_p`$ variationally with the unilateral cavitation cone $`\mathcal{K}_{\mathrm{cav}} = \lbrace q_0 \in H_0^1(\Gamma_0) : q_0 \ge 0 \rbrace`$ cancels interfacial pressure-flux power identically and guarantees unconditional continuous and backward-Euler Clausius–Duhem free-energy dissipation (**Theorem 2.1**, `CB-01`).

### 2.2 Two-Scale Non-Newtonian Homogenization and Cardano–PTT Viscoelasticity (Section 3, Lemma 3.1, Proposition 3.2, Theorem 3.3, Proposition 3.4)

**Carreau–Yasuda fluidity and Schur-complement mobility symmetry:** For shear-thinning viscosity

$$
\eta(\dot{\gamma}) = \eta_\infty + (\eta_0 - \eta_\infty)\bigl(1 + (\lambda_c \dot{\gamma})^a\bigr)^{(n-1)/a}, \qquad n \in (0, 1], \quad a > 0, \quad 0 < \eta_\infty < \eta_0,
$$

the scalar shear stress $`\psi(\dot{\gamma}) = \dot{\gamma}\eta(\dot{\gamma})`$ satisfies $`\psi'(\dot{\gamma}) \ge (1-n)\eta_\infty + n\eta(\dot{\gamma}) > \eta_\infty > 0`$ unconditionally without heuristic shear-banding bounds (**Lemma 3.1**). Eliminating the implicit mid-plane stress $`\boldsymbol{\tau}_0(h,\mathbf{G};\mathbf{V}_s)`$ across $`z \in [-h/2, +h/2]`$ yields the exact symmetric positive-definite Schur-complement differential mobility (**Proposition 3.2**, `CB-02`):

$$
\mathbf{A}(h,\mathbf{G};\mathbf{V}_s) := -\frac{\partial \widetilde{\mathbf{Q}}}{\partial \mathbf{G}} = \mathbf{D} - \mathbf{C}^\top \mathbf{M}^{-1}\mathbf{C} \in \mathcal{S}_{++}^2, \qquad \lim_{\mathrm{Wi}_{\mathrm{local}}\to\infty}\frac{A_\parallel}{A_\perp} = \frac{1}{n}.
$$

**Periodic two-scale cell homogenization:** Transforming the oscillating Reynolds equation into the upper-implant frame yields rigorous two-scale convergence as $`\varepsilon \to 0`$ (**Theorem 3.3**) to the periodic cell problem on $`\mathcal{Y} = [0,1)^2`$ for the gradient-scale corrector $`w \in H_{\mathrm{per}}^1(\mathcal{Y})/\mathbb{R}`$ (`[Pa m^-1]`):

$$
\int_{\mathcal{Y}}\Bigl[\widetilde{\mathbf{Q}}\bigl(h_{\mathcal{Y}}(\mathbf{y}), \mathbf{G}_0 + \nabla_{\mathbf{y}} w(\mathbf{y}); \mathbf{V}_s\bigr) - \frac{1}{2}h_{\mathcal{Y}}(\mathbf{y})\mathbf{V}_s\Bigr]\cdot\nabla_{\mathbf{y}}\psi(\mathbf{y})\,\mathrm{d}\mathbf{y} = 0.
$$

**Cardano Phan–Thien–Tanner (PTT) normal-stress reduction:** Using a multi-mode polymer decomposition $`\eta_p = \beta_{\mathrm{ve}}(\eta_0 - \eta_\infty)`$ ($`\beta_{\mathrm{ve}} = 0.12`$) to avoid zero-shear viscosity double-counting, the affine upper-convected PTT network destruction factor $`f_0 \ge 1`$ solves Cardano's depressed cubic (**Proposition 3.4**, `CB-03`):

$$
f_0^3 - f_0^2 = 2\kappa_{\mathrm{PTT}}(\lambda_{\mathrm{ve}}\dot{\gamma})^2 \Longrightarrow N_1 = \frac{2\eta_p\lambda_{\mathrm{ve}}}{f_0(\dot{\gamma})^2}\dot{\gamma}^2 = \frac{2\lambda_{\mathrm{ve}}}{\eta_p}\bigl\lVert\boldsymbol{\tau}_{p,\tau z}^{(0)}\bigr\rVert_g^2 \propto \dot{\gamma}^{2/3},
$$

damping the cellular Deborah number $`\widetilde{\mathrm{De}}_{\mathrm{cell}} = (\lambda_{\mathrm{ve}}/f_0)V_s/\ell \ll 1`$ and producing a dimensionally exact normal-stress flux perturbation $`\mathbf{Q}_{\mathrm{PTT}}^{(1)}(\mathbf{y})`$ that vanishes identically on smooth parallel channels ($`\chi \equiv 0`$).

### 2.3 Anisotropic Non-Newtonian Eshelby Theory and Viscoelastic Structure Tensor (Section 4, Theorem 4.1, Proposition 4.2, Theorem 4.3, Corollary 4.4)

**Matrix-square-root-free exterior Dirichlet-to-Neumann (DtN) identity:** For an isolated unit-area elliptical cavity $`\mathcal{E}_{r,\varphi} = \mathbf{S}_{r,\varphi}(B_1)`$ ($`\mathbf{S}_{r,\varphi} = \mathbf{R}_\varphi \mathrm{diag}(\sqrt{r}, 1/\sqrt{r})\mathbf{R}_\varphi^\top`$, $`\det\mathbf{S}_{r,\varphi} = 1`$) of arbitrary orientation $`\varphi \in [0, \pi)`$ and aspect ratio $`r \in (0, \infty)`$ enclosing the full nonlinear Carreau–Yasuda–BJS interior inside an exterior SPD tangent mobility $`\mathbf{A}_{\mathrm{out}} \in \mathcal{S}_{++}^2`$, the interior pressure-gradient jump $`\nabla_{\mathbf{z}}W\rvert_{\mathcal{E}_{r,\varphi}} \equiv \mathbf{g}_{\mathrm{in}}(r,\varphi)`$ is spatially uniform and the exterior DtN reaction collapses to (**Theorem 4.1**, `CB-04`)

$$
\mathbf{D}_{\mathrm{ext}}(\mathbf{A}_{\mathrm{out}}, r, \varphi) = \sqrt{\det\mathbf{A}_{\mathrm{out}}}\,\mathbf{S}_{r,\varphi}^2,
$$

continuously bridging circular dimple nucleation ($`r = 1`$) to one-dimensional rank-one Rayleigh-step lamination ($`r \to \infty`$) without locking cavity axes to the eigenvectors of $`\mathbf{A}_{\mathrm{out}}`$.

**Second-order quasilinear exterior consistency:** Against the two-dimensional quasilinear Carreau–Yasuda exterior transmission PDE on $`\mathbb{R}^2 \setminus \overline{\mathcal{E}_{r,\varphi}}`$, the closed-form Eshelby law is exact at arbitrary depth contrast when $`n = 1`$ or $`r \to \infty`$, and second-order consistent $`\mathcal{O}\bigl((\Delta h / h_{\mathrm{out}})^2\bigr)`$ for all $`n \in (0, 1)`$ (optimal groove angle discrepancy $`\le 0.78^\circ`$ up to 125% ablation depth, **Proposition 4.2**, `CB-05`).

**Non-commutative resolvent structure tensor and herringbone symmetry breaking:** Differentiating the exact matrix resolvent $`\mathbf{R}_0 = (\mathbf{A}_{\mathrm{in}} + \kappa_{\mathrm{out}}\mathbf{I}_2)^{-1}`$ ($`\kappa_{\mathrm{out}} = \sqrt{\det\mathbf{A}_{\mathrm{out}}}`$) over the gait cycle assembles the symmetric viscoelastic tribological structure tensor $`\boldsymbol{\mathcal{M}}_{\mathrm{cost}}^{\mathrm{VE}}(\boldsymbol{\xi}) = \boldsymbol{\mathcal{M}}_{\mathrm{cost}}^{(0)}(\boldsymbol{\xi}) + \boldsymbol{\mathcal{M}}_{N_1}(\boldsymbol{\xi})`$. Spectral minimization yields closed-form optimal groove orientations $`\varphi_{\mathrm{VE}}^{\ast}(\boldsymbol{\xi})`$ and the exact rational closed-dimple aspect-ratio law (**Theorem 4.3 & Corollary 4.4**, `CB-06`):

$$
r^{\ast}(\boldsymbol{\xi}) = \min\left(r_{\max},\ \frac{\rho\,\bar{a}_{\mathrm{in}} - \bar{\kappa}_{\mathrm{out}}}{\bar{a}_{\mathrm{in}} - \rho\,\bar{\kappa}_{\mathrm{out}}}\right), \qquad \rho := \sqrt{\frac{\mu_{\max}}{\mu_{\min}}},
$$

while polymeric first normal stresses ($`N_1 > 0`$) break medio-lateral reflection symmetry under transverse squeeze gradients ($`\lvert\Delta\varphi_{\mathrm{VE}}^{\ast}\rvert \le 19.65^\circ`$), partitioning the curved femoral condyle into three functional zones:

- **Zone 1 (Lateral/central sliding track):** Centripetal herringbone chevrons pumping fluid inward against sagittal squeeze leakage;
- **Zone 2 (Medial screw-home pivot socket):** Near-circular closed micro-dimples ($`r^{\ast} = 1.38`$) acting as isotropic hydrostatic squeeze-film reservoirs;
- **Zone 3 (Peripheral contact rim):** Tangentially aligned barometric sealing grooves retarding outward Darcy/Stefan boundary drainage.

### 2.4 Bi-Scale Discrete-Consistent Adjoint and 21G Syringe Co-Design (Sections 5 & 7, Appendix B, Proposition 5.1)

**Algebraic Weissenberg–Rabinowitsch–Bagley 21G syringe gate:** Clinical thumb-force extrudability ($`F_{\mathrm{piston}} \le 25\,\mathrm{N}`$ at $`Q_{\mathrm{inj}} = 0.08\,\mathrm{mL\,s^{-1}}`$ through a $`21\mathrm{G} \times 40\,\mathrm{mm}`$ needle from a $`3\,\mathrm{mL}`$ barrel, $`16.7:1`$ contraction) reduces to a strictly monotone one-dimensional algebraic root problem incorporating the Cardano Bagley entrance normal-stress drop $`C_{\mathrm{Bag}} N_1(\tau_w)`$ (**Proposition 5.1(i)**).

**Single-Cholesky four-mode cellular adjoint and backward-Euler discrete transpose recurrence:** Self-adjointness of the symmetric cell tangent $`\mathbf{K}_{\mathrm{cell}} = \mathbf{L}_c\mathbf{L}_c^\top`$ collapses all macroscopic flux and wall-shear sensitivities onto four universal triangular back-substitutions without solving parameter-derivative cell PDEs (**Proposition 5.1(ii)**), coupled to the discrete-consistent backward-Euler transpose recurrence (`CB-07`):

$$
(\mathbf{J}_{\mathrm{fwd}}^n)^\top \boldsymbol{\Lambda}^n = -(\partial_{\mathbf{Y}^n}\mathcal{J})^\top + \Delta t_{n+1}^{-1}\mathbf{M}_{\mathrm{evol}}^\top \boldsymbol{\Lambda}^{n+1}.
$$

**Two-stage 3D ISO 14243-3 curved condyle periodic limit-cycle co-design:** Stage I freezes the parameter-free PDE/Eshelby orientation atlas $`\varphi_{\mathrm{VE}}^{\ast}(\boldsymbol{\xi})`$ across the doubly curved condyle ($`R_{\mathrm{AP}} = 26\,\mathrm{mm}`$, $`R_{\mathrm{ML}} = 20\,\mathrm{mm}`$); Stage II co-optimizes $`\boldsymbol{\theta} = (\eta_0, \lambda_c, n, \lambda_{\mathrm{ve}}) \in \Theta_{\mathrm{adm}}`$ jointly with $`(\Delta h, f_{\mathrm{tex}}, r_{\mathrm{lat}}) \in \mathcal{B}_{\mathrm{tex}}`$ via L-BFGS-B over the reduced-order multi-cycle condylar PEHL limit-cycle system (`Appendix B`, Eqs. B.1–B.6; `CB-08`).

---

## 3. Software Architecture and Directory Layout

```text
anisotropic-eshelby-pehl/
├── README.md                  # Model documentation, architecture guide, and BibTeX citation
├── LICENSE                    # OSI-approved MIT License
├── CITATION.cff               # Citation File Format 1.2.0 metadata (GitHub / Zenodo)
├── .zenodo.json               # Zenodo archive metadata descriptor
├── ENVIRONMENT.md             # Python & numerical determinism specification
├── pyproject.toml             # PEP 621 package configuration (`pip install -e .`)
├── requirements.txt           # Core open-source dependencies (numpy, scipy, matplotlib)
├── reproduce_all.py           # Master CLI runner for all verification suites CB-01..CB-08
├── assets/                    # Multiscale clinical and engineering overview illustration
├── .github/workflows/         # Automated GitHub Actions verification (CB-01..CB-08)
├── code/
│   ├── common/                # Repository-relative paths (`paths.py`) & print styling (`pubstyle.py`)
│   ├── rheology/              # Carreau-Yasuda-BJS fluidity, Cardano PTT N1, 21G WR-Bagley syringe gate
│   ├── cell/                  # 2D periodic P1 Reynolds FEM solver & 4-mode single-Cholesky adjoint
│   ├── eshelby/               # Matrix-root-free Eshelby DtN law, 2D quasilinear FEM, structure tensor
│   ├── pehl_biot/             # 3-zone stratified osmotic Biot laws & monolithic Biot-Reynolds solver
│   ├── adjoint_codesign/      # Backward-Euler discrete transpose adjoint & FFT Helmholtz filter
│   ├── biomechanics/          # 3D curved condyle ISO 14243-3 kinematics & 4-regime limit-cycle co-design
│   └── checks/                # One deterministic verification & plotting suite per claim (CB-01..CB-08)
├── data/                      # Script-generated JSON verification metrics & datasets
└── results/
    ├── figures/               # Vector PDF (`pdf.fonttype=42`) & 600 dpi PNG figures (Figs. 4-11, SM1)
    └── tables/                # Machine-readable CSV & Markdown benchmark tables (Tables 3-5)
```

```mermaid
flowchart TD
    Common["code/common/ (paths.py, pubstyle.py)"] --> Rheo["code/rheology/ (Carreau-Yasuda-BJS, Cardano PTT, 21G WR-Bagley)"]
    Rheo --> Cell["code/cell/ (2D Periodic P1 Cell FEM & 4-Mode Cholesky Adjoint)"]
    Rheo --> Esh["code/eshelby/ (D_ext = sqrt(det A_out) S^2, 2D Quasilinear FEM & M_cost^VE)"]
    Cell --> PEHL["code/pehl_biot/ (3-Zone Stratified Osmotic Biot + Unilateral Cavitation Reynolds)"]
    PEHL --> Adj["code/adjoint_codesign/ (Discrete Transpose Adjoint & FFT Helmholtz Filter)"]
    Esh --> Bio["code/biomechanics/ (3D Curved Condyle & ISO 14243-3 Periodic Limit-Cycle Co-Design)"]
    Adj --> Bio
    Bio --> Checks["code/checks/check_cb01..cb08_*.py (Automated Claim Verification Suites)"]
    Checks --> Data["data/*.json"]
    Checks --> Out["results/tables/*.{csv,md} & results/figures/*.{pdf,png}"]
```

### Subpackage Reference

| Subpackage | Key Modules | Primary Mathematical & Numerical Responsibilities |
| :--- | :--- | :--- |
| `code/common` | `paths.py`, `pubstyle.py` | Location-independent relative paths (`REPRO_ROOT`, `DATA_DIR`, `RESULTS_DIR`) and journal-width Matplotlib styling (`Okabe-Ito` palette, $`\ge 1.0\,\mathrm{pt}`$ strokes, Type-42 vector PDF + 600 dpi PNG). |
| `code/rheology` | `carreau_yasuda.py`, `ptt_viscoelastic.py`, `injectability_wr.py` | Newton–Legendre–Fenchel Carreau–Yasuda fluidity inversion, 16-point Gauss–Legendre Couette–Poiseuille–slip solver, exact Cardano PTT cubic root $`f_0`$, and algebraic Weissenberg–Rabinowitsch–Bagley 21G syringe constraint + analytical gradients. |
| `code/cell` | `cell_reynolds_solver.py` | Smooth lower-bounded periodic gap $`\mathcal{M}_{\underline{h}}`$, 2D periodic $`\mathbb{P}_1`$ Newton–FEM solver on $`\mathcal{Y} = [0,1)^2`$, homogenized SPD mobility $`\mathbf{A}_{\mathrm{hom}}`$, and 4-mode single-LU/Cholesky cellular sensitivities. |
| `code/eshelby` | `anisotropic_eshelby.py` | Unimodular shape tensor $`\mathbf{S}_{r,\varphi}`$, exact reaction $`\mathbf{D}_{\mathrm{ext}} = \sqrt{\det\mathbf{A}_{\mathrm{out}}}\,\mathbf{S}_{r,\varphi}^2`$, $`2\times 2`$ interior gradient solver, body-fitted conformal 2D $`\mathbb{P}_1`$ quasilinear exterior FEM on $`B_{R_\infty}(\mathbf{0})`$, and gait-averaged viscoelastic structure tensor $`\boldsymbol{\mathcal{M}}_{\mathrm{cost}}^{\mathrm{VE}}`$. |
| `code/pehl_biot` | `mixed_biot_reynolds.py`, `coupled_pehl_solver.py` | Three-zone (SZ/MZ/DZ) Wan–Guo–Mow conewise collagen-reinforced osmotic Biot constitutive laws, mixed-lubrication indicator $`\chi_{\mathrm{mix}}(\bar{h})`$, Moreau–Yosida cavitation, monolithic backward-Euler Biot–Reynolds solver with complex-step (`1e-30j`) exact Jacobians, Helmholtz free-energy audit, and discrete transpose adjoint. |
| `code/adjoint_codesign` | `backward_adjoint.py`, `sobolev_helmholtz.py` | Standalone backward-Euler transpose recurrence solver and 2D FFT periodic Helmholtz–Sobolev $`H_{\mathrm{per}}^1(\mathcal{Y})`$ zero-mean shape-gradient projector. |
| `code/biomechanics` | `iso14243_knee_kinematics.py` | ISO 14243-3 human walking waveforms, rotary screw-home medial-pivot kinematics, Stage-I three-zone condylar laser atlas, and Stage-II 13-cycle periodic limit-cycle L-BFGS-B co-optimization across the four clinical regimes. |

---

## 4. Claim-to-Script and Output Traceability Matrix

| Claim ID | Manuscript Statement | Verification Script (`code/checks/`) | Exported Dataset (`data/`) | Generated Figures & Tables (`results/`) |
| :---: | :--- | :--- | :--- | :--- |
| **`CB-01`** | **Theorem 2.1** (`PROVED`): Steric-depletion/BJS slip limits, Clausius–Duhem passivity & SZ collagen confinement | `check_cb01_passivity_and_bjs.py` | `cb01_passivity_and_bjs.json` | `table3_passivity_and_bjs.{csv,md}`, `fig04_passivity_and_sz_pressurization.{pdf,png}` |
| **`CB-02`** | **Lemma 3.1, Prop. 3.2, Thm. 3.3** (`PROVED`): Carreau–Yasuda monotonicity, Schur BJS symmetry & $`1/n`$ anisotropy | `check_cb02_carreau_cell_monotonicity.py` | `cb02_carreau_cell_monotonicity.json` | Curves rendered jointly in `fig05` & `fig_sm01` |
| **`CB-03`** | **Proposition 3.4** (`FORMAL`): Cardano PTT stretch root $`f_0`$, $`N_2/N_1 = -\xi/2`$ & $`N_1 \propto \dot{\gamma}^{2/3}`$ scaling | `check_cb03_ptt_cardano_reduction.py` | `cb03_ptt_cardano_reduction.json` | `fig05_carreau_ptt_anisotropy.{pdf,png}` |
| **`CB-04`** | **Theorem 4.1** (`PROVED`): $`\mathbf{D}_{\mathrm{ext}} = \sqrt{\det\mathbf{A}_{\mathrm{out}}}\,\mathbf{S}_{r,\varphi}^2`$, uniform interior field & Rayleigh limit | `check_cb04_anisotropic_eshelby_exact.py` | `cb04_anisotropic_eshelby_exact.json` | Verified in `table4` & `fig06b` |
| **`CB-05`** | **Proposition 4.2** (`PROVED`): 2D quasilinear Carreau exterior FEM & $`\mathcal{O}\bigl((\Delta h/h_{\mathrm{out}})^2\bigr)`$ consistency | `check_cb05_quasilinear_exterior_fem.py` | `cb05_quasilinear_exterior_fem.json` | `table4_eshelby_quasilinear_audit.{csv,md}`, `fig06_eshelby_vs_quasilinear_fem.{pdf,png}` |
| **`CB-06`** | **Theorem 4.3 & Cor. 4.4** (`PROVED`): Non-commutative resolvent structure tensor & 3-zone condyle atlas | `check_cb06_structure_tensor_and_ve_shift.py` | `cb06_structure_tensor_and_ve_shift.json` | `fig09_condyle_3zone_laser_atlas.{pdf,png}` |
| **`CB-07`** | **Proposition 5.1 & Eq. (41)** (`PROVED`): Discrete transpose adjoint $`\mathcal{O}(s^2)`$ Taylor & 21G WR–Bagley gate | `check_cb07_adjoint_taylor_and_wr.py` | `cb07_adjoint_taylor_and_wr.json` | `fig07_adjoint_taylor_and_syringe.{pdf,png}`, `fig_sm01_unit_and_taylor_tests.{pdf,png}` |
| **`CB-08`** | **Numerical Finding 7.1** (`NUMERICAL`): 3D ISO 14243-3 periodic limit-cycle 4-regime clinical co-design | `check_cb08_iso14243_knee_codesign.py` | `cb08_iso14243_knee_codesign.json` | `table5_iso14243_clinical_codesign.{csv,md}`, `fig08_condyle_3d_and_iso14243_inputs.{pdf,png}`, `fig10_multicycle_and_pocket_mechanism.{pdf,png}`, `fig11_iso14243_clinical_codesign.{pdf,png}` |

---

## 5. Installation and Reproducibility Quickstart

### Requirements

- **Python** $`\ge 3.10`$ (100% open-source scientific Python stack; no proprietary software required)
- `numpy >= 1.26`, `scipy >= 1.12`, `matplotlib >= 3.8`

### Setup and Execution

```bash
# 1. Install dependencies (or install as an editable package via `pip install -e .`)
pip install -r requirements.txt

# 2. List all eight theoretical/numerical claims and their manuscript mappings
python reproduce_all.py --list

# 3. Run an individual claim verification suite (e.g., Theorem 4.1 Eshelby identity)
python reproduce_all.py --claim CB-04

# 4. Run the complete verification & reproduction pipeline (writes data/*.json and results/*)
python reproduce_all.py
```

All calculations run in strict IEEE-754 double precision with single-thread BLAS/OpenMP pinning (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) enforced automatically inside `reproduce_all.py` for cross-platform numerical determinism.

---

## 6. Citation

If you use this theoretical model, numerical methodology, or software package in your research, please cite both the accompanying article and the archived software repository:

### Article Citation (BibTeX)

```bibtex
@article{JaouhariRachid2026EshelbyPEHL,
  author  = {Jaouhari, Mounir and Rachid, Anas},
  title   = {Anisotropic Non-{N}ewtonian {E}shelby Theory and Adjoint Bi-Scale Co-Design of Viscoelastic Hydrogels and Laser-Textured Articular Implants on Curved Porous Surfaces},
  journal = {International Journal of Non-Linear Mechanics},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

### Software & Data Archive Citation (BibTeX)

```bibtex
@software{JaouhariRachid2026Code,
  author    = {Jaouhari, Mounir and Rachid, Anas},
  title     = {{anisotropic-eshelby-pehl}: Reproducibility and Bi-Scale Co-Design Package for Curved Synovial Poroelastohydrodynamic Lubrication},
  year      = {2026},
  version   = {1.0.0},
  license   = {MIT},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25737378},
  url       = {https://doi.org/10.5281/zenodo.25737378}
}
```

---

## 7. License

This software package, its verification scripts, and its generated datasets and figures are distributed under the terms of the [MIT License](LICENSE) (`Copyright (c) 2026 Mounir Jaouhari and Anas Rachid`).
