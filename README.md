# `anisotropic-eshelby-pehl`

[![Reproducibility CI](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl/actions/workflows/reproducibility-ci.yml/badge.svg)](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl/actions/workflows/reproducibility-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0072B2.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](ENVIRONMENT.md)
[![Verified Claims](https://img.shields.io/badge/Verified_Claims-8%2F8_(CB--01..CB--08)-009E73.svg)](#4-claim-to-script-and-output-traceability-matrix)
[![Release: v2.0.0](https://img.shields.io/badge/Release-v2.0.0-56B4E9.svg)](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl/releases/tag/v2.0.0)
[![Manuscript: JNNFM](https://img.shields.io/badge/Manuscript-J._Non--Newton._Fluid_Mech.-D55E00.svg)](#6-citation)
[![DOI: 10.5281/zenodo.25889695](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25889695-1682D4.svg?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25889695)

**Anisotropic Non-Newtonian Eshelby Theory and Adjoint Bi-Scale Co-Design of Viscoelastic Hydrogels and Laser-Textured Articular Implants on Curved Porous Surfaces**

**Authors:**  
- **Mounir Jaouhari** *(Corresponding author)* — Laboratory of Mathematics, Artificial Intelligence and Digital Learning, ENS, Hassan II University of Casablanca, Morocco · [ORCID: 0000-0002-2616-9889](https://orcid.org/0000-0002-2616-9889) · `mounir.jaouhari-etu@etu.univh2c.ma`  
- **Anas Rachid** — Laboratory of Mathematics, Artificial Intelligence and Digital Learning, ENS, Hassan II University of Casablanca, Morocco · [ORCID: 0000-0002-7579-7005](https://orcid.org/0000-0002-7579-7005)

**Repository:** [https://github.com/mounirjaouhari/anisotropic-eshelby-pehl](https://github.com/mounirjaouhari/anisotropic-eshelby-pehl)  
**Archive (Zenodo DOI):** [https://doi.org/10.5281/zenodo.25889695](https://doi.org/10.5281/zenodo.25889695)  
**License:** [MIT License](LICENSE)

<p align="center">
  <img src="assets/clinical_codesign_application.jpg" alt="Multiscale clinical and engineering application: 21G viscoelastic hyaluronic acid hydrogel injection paired with a zoned femtosecond-laser-textured curved femoral condyle hemi-arthroplasty articulating against porous collagen-reinforced tibial cartilage" width="96%">
</p>
<p align="center">
  <em><strong>Multiscale clinical and tribological application (concept illustration).</strong> <strong>Left:</strong> Unicompartmental / focal femoral condyle hemi-arthroplasty paired with intra-articular hyaluronic acid (HA) hydrogel viscosupplementation delivered through a clinical 21G hypodermic needle. <strong>Top right:</strong> Femtosecond-laser-sculpted curved prosthetic bearing surface with zoned micro-textures (elongated grooves on the sliding track, near-circular dimples around the medial pivot); the computed orientation and aspect-ratio fields are those of Figure 9 of the article. <strong>Bottom right:</strong> Micron-scale viscoelastic polymer-network fluid film over depth-stratified, collagen-reinforced porous articular cartilage.</em>
</p>

---

## 1. Overview and Summary of the Work

This repository contains the standalone open-source Python computational framework, two-dimensional periodic and quasilinear finite-element solvers, monolithic two- and three-dimensional coupled Biot–Donnan–Reynolds–Eshelby time integrators, discrete-adjoint optimization drivers, standalone 3D WebGL digital-twin viewer, datasets, and reproduction scripts accompanying the research article *"Anisotropic Non-Newtonian Eshelby Theory and Adjoint Bi-Scale Co-Design of Viscoelastic Hydrogels and Laser-Textured Articular Implants on Curved Porous Surfaces"*.

### Scientific Problem and Motivation

Low friction and wear resistance in diarthrodial joints rely on interstitial fluid pressurization within collagen-reinforced poroelastic cartilage rather than on a stationary hydrodynamic film, which drains by ultrafiltration into the porous tissue unless continuously replenished by migrating contact or surface micro-cavities. In focal osteoarthritis (OA) treated by unicompartmental or focal hemi-arthroplasty paired with intra-articular hyaluronic acid (HA) viscosupplementation, degradation acts on both sides of the interface:

1. **Cartilage matrix degradation** ($`\Omega_p`$): Superficial-zone (SZ) collagen fibrillation weakens tangential tensile confinement, glycosaminoglycan loss lowers the fixed charge density $`c_{\mathrm{FCD}}`$ and Donnan osmotic swelling pressure $`\pi_{\mathrm{osm}}`$, and elevated hydraulic permeability $`k_{\mathrm{hyd}}`$ accelerates interstitial pore-pressure relaxation.
2. **Synovial fluid depolymerization:** Inflammatory cleavage of HA chains reduces the zero-shear viscosity $`\eta_0`$ by two orders of magnitude and suppresses polymeric elasticity ($`N_1 \approx 0`$).

Designing a laser-textured prosthetic surface or an injectable hydrogel independently overlooks their micro-elastohydrodynamic interaction: micro-pockets machined for native osteoarthritic synovial fluid drain rapidly during stance reversals, whereas a highly shear-thinning hydrogel injected against a polished implant undergoes cumulative multi-cycle Darcy ultrafiltration into the opposing cartilage.

### Main Results

We establish a thermodynamically passive multiscale poroelastohydrodynamic lubrication (PEHL) formulation on curved Riemannian articular surfaces, a closed-form anisotropic non-Newtonian Eshelby law with a quantified quasilinear error, a first-order Reynolds–PTT closure with its neutrality property, and a discrete-consistent bi-scale adjoint co-design algorithm. The three-dimensional knee study solves a monolithic co-moving stratified Biot–Donnan–Reynolds–Eshelby discretization ($`7\times 9\times 3`$, $`N_{\mathrm{dof}} = 505`$; refined to $`9\times 11\times 3`$, $`N_{\mathrm{dof}} = 856`$ in the spatial convergence audit, Appendix B of the article) on a multi-radius sagittal J-curve human femoral condyle ($`R_d = 32\,\mathrm{mm} \to R_p = 18\,\mathrm{mm}`$, $`R_{\mathrm{ML}} = 20\,\mathrm{mm}`$) driven by a $`\mathcal{C}^\infty`$-periodic walking cycle fitted to the tabulated ISO 14243-3 axial load, under the hard constraints $`F_{\mathrm{piston}} \le 20\,\mathrm{N}`$ through a 21G needle and $`R_{\mathrm{split}} \le 1`$. Deterministic multi-start SQP driven by exact 3D backward-Euler discrete-transpose-adjoint gradients, benchmarked against commercial linear (Hyalgan) and crosslinked (Synvisc) hyaluronic acid viscosupplements on the periodic limit cycle, gives:

| Regime (periodic limit cycle of the 3D J-curve PEHL model) | $`\bar{h}_{\min}`$ ($`\mu\mathrm{m}`$) | Mean Friction $`\mu_{\mathrm{eff}}`$ | Fluid Support $`W^p / W`$ (%) | Peak SZ Stress $`\sigma_{\mathrm{VM}}^{\mathrm{SZ}}`$ (kPa) | 21G Piston Force $`F_{\mathrm{piston}}`$ (N) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Untreated OA** *(degraded fluid + polished implant)* | `0.430` | `0.0595` | `62.8` | `517.5` | n/a |
| **2. Laser Texture Alone** *(textured implant + OA fluid)* | `0.394` | `0.0559` | `62.8` | `565.0` | n/a |
| **Ref. A. Commercial Linear HA** *(Hyalgan, polished)* | `0.488` | `0.0253` | `68.0` | `277.3` | `12.0` |
| **Ref. B. Commercial Crosslinked HA** *(Synvisc, polished)* | `0.619` | `0.0087` | `81.8` | `101.1` | `76.2` ($`> 20.0`$) |
| **3. Hydrogel Alone** *(21G-optimal HA gel + polished implant)* | `0.561` | `0.0115` | `81.1` | `128.1` | `19.1` |
| **4. Sequential Design** *(hydrogel first, then 3D texture)* | `0.598` | `0.0036` | `81.1` | `104.5` | `19.1` |
| **5. Simultaneous 3D Bi-Scale Co-Design** | **`1.026`** (`2.38x`) | **`0.0026`** (`-95.6%`) | **`81.0`** | **`103.8`** (`-79.9%`) | **`20.0`** ($`\le 20.0`$) |

> **Three-dimensional synergy, commercial benchmarks, and disclosures:** Laser texturing alone in watery osteoarthritic fluid provides no hydrodynamic lift ($`-0.036\,\mu\mathrm{m}`$), commercial linear HA remains in mixed contact (`0.488` $`\mu\mathrm{m}`$), commercial crosslinked Synvisc violates the 20 N 21G clinical thumb-force limit by nearly fourfold (`76.2 N`), and the 21G-injectable hydrogel alone lifts the film only partially (`0.561` $`\mu\mathrm{m}`$, $`+0.130\,\mu\mathrm{m}`$). Simultaneous 3D PDE-adjoint co-design of rheology and Eshelby-aligned micro-texture crosses the $`3\sigma_{\mathrm{rms}} = 0.68\,\mu\mathrm{m}`$ roughness threshold into full fluid-film separation (`1.026` $`\mu\mathrm{m}`$, $`+0.596\,\mu\mathrm{m}`$), outperforming sequential design (`0.598` $`\mu\mathrm{m}`$). All spatial/temporal refinement, orientation-alignment, asymmetric micro-ramp, deep-flexion (`95°`), regularization-floor, force-ceiling, and prior sensitivity runs are stored in `data/cb08_iso14243_knee_codesign.json` and rendered interactively in `viewer_3d/condyle_pehl_digital_twin.html`.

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

**Macromolecular steric-depletion wall slip:** Distinguishing Mow's hydraulic permeability $`k_0 \approx 2.5\times 10^{-15}\,\mathrm{m^4\,N^{-1}\,s^{-1}}`$ from geometric Darcy permeability $`K_0 = \eta_{\mathrm{int}} k_0 \approx 2.5\times 10^{-18}\,\mathrm{m^2}`$ ($`\sqrt{K_0} \approx 1.6\,\mathrm{nm}`$) shows that macroscopic slip at the lower cartilage wall ($`\mathbf{v}_{\tau}(-h/2) = \mathbf{V}^- + c_- \boldsymbol{\tau}_-`$) arises from viscosity amplification across the nanometric HA steric-exclusion sublayer $`\delta_{\mathrm{dep}}`$ plus Beavers–Joseph–Saffman pore penetration $`L_{\mathrm{BJS}}`$:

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

**First-order Reynolds–PTT closure and viscoelastic neutrality:** In a multi-mode split, the total viscometric shear stress follows the Carreau–Yasuda curve while the terminal network mode carries $`\eta_p = \beta_{\mathrm{ve}}(\eta_0 - \eta_\infty)`$ ($`\beta_{\mathrm{ve}} = 0.12`$; the split is admissible when $`R_{\mathrm{split}}(\boldsymbol{\theta}) \le 1`$). The affine upper-convected PTT network destruction factor $`f_0 \ge 1`$ solves Cardano's cubic (**Proposition 3.4**, `CB-03`, formal):

$$
f_0^3 - f_0^2 = 2\kappa_{\mathrm{PTT}}(\lambda_{\mathrm{ve}}\dot{\gamma})^2 \Longrightarrow N_1 = \frac{2\eta_p\lambda_{\mathrm{ve}}}{f_0(\dot{\gamma})^2}\dot{\gamma}^2 \propto \dot{\gamma}^{2/3}.
$$

Expanding to first order in the cellular Deborah number $`\widetilde{\mathrm{De}}_{\mathrm{cell}} = (\lambda_{\mathrm{ve}}/f_0)V_s/\ell`$ gives the first-order memory stress and the film flux $`\mathbf{Q}^{(1)} = -\mathbf{A}\mathbf{G}^{(1)} + \mathbf{Q}_{\mathrm{VE}}`$ without any fitting constant. For a one-dimensional gap $`h(x)`$ whose flat wall slides at speed $`U`$ and which carries the flux $`q`$,

$$
\frac{\mathrm{d}p^{(1)}}{\mathrm{d}x} = -2\lambda_{\mathrm{ve}}\eta_p\,\frac{(Uh - 6q)(2Uh - 6q)}{h^5}\,\frac{\mathrm{d}h}{\mathrm{d}x},
$$

which reduces to the pressure-driven Oldroyd-B thin-film result of Boyko & Stone (2022) for $`U = 0`$. The net first-order flux vanishes for centrally symmetric cells and for constant-viscosity unidirectional grooves (**Proposition 3.5**, first-order viscoelastic neutrality): to this order, normal stresses do not change the optimal orientation or aspect ratio of symmetric textures. Since $`\widetilde{\mathrm{De}}_{\mathrm{cell}} \approx 0.32`$ at the reference operating point, these are the leading terms of a formal expansion, not a convergence theorem.

### 2.3 Anisotropic Non-Newtonian Eshelby Theory and Gait-Averaged Structure Tensor (Section 4, Theorem 4.1, Proposition 4.2, Theorem 4.3, Corollary 4.4)

**Matrix-square-root-free exterior Dirichlet-to-Neumann (DtN) identity:** For an isolated unit-area elliptical cavity $`\mathcal{E}_{r,\varphi} = \mathbf{S}_{r,\varphi}(B_1)`$ ($`\mathbf{S}_{r,\varphi} = \mathbf{R}_\varphi \mathrm{diag}(\sqrt{r}, 1/\sqrt{r})\mathbf{R}_\varphi^\top`$, $`\det\mathbf{S}_{r,\varphi} = 1`$) of arbitrary orientation $`\varphi \in [0, \pi)`$ and aspect ratio $`r \in (0, \infty)`$ enclosing the full nonlinear Carreau–Yasuda–BJS interior inside an exterior SPD tangent mobility $`\mathbf{A}_{\mathrm{out}} \in \mathcal{S}_{++}^2`$, the interior pressure-gradient jump $`\nabla_{\mathbf{z}}W\rvert_{\mathcal{E}_{r,\varphi}} \equiv \mathbf{g}_{\mathrm{in}}(r,\varphi)`$ is spatially uniform and the exterior DtN reaction collapses to (**Theorem 4.1**, `CB-04`)

$$
\mathbf{D}_{\mathrm{ext}}(\mathbf{A}_{\mathrm{out}}, r, \varphi) = \sqrt{\det\mathbf{A}_{\mathrm{out}}}\,\mathbf{S}_{r,\varphi}^2,
$$

continuously bridging circular dimple nucleation ($`r = 1`$) to one-dimensional rank-one Rayleigh-step lamination ($`r \to \infty`$) without locking cavity axes to the eigenvectors of $`\mathbf{A}_{\mathrm{out}}`$.

**Second-order quasilinear exterior consistency:** Against the two-dimensional quasilinear Carreau–Yasuda exterior transmission PDE on $`\mathbb{R}^2 \setminus \overline{\mathcal{E}_{r,\varphi}}`$, the closed-form Eshelby law is exact at arbitrary depth contrast when $`n = 1`$ or $`r \to \infty`$, and second-order consistent $`\mathcal{O}\bigl((\Delta h / h_{\mathrm{out}})^2\bigr)`$ for all $`n \in (0, 1)`$ (optimal groove angle discrepancy $`\le 0.78^\circ`$ up to 125% ablation depth, **Proposition 4.2**, `CB-05`).

**Gait-averaged structure tensor, rational aspect-ratio law and equivariance:** Differentiating the exact matrix resolvent $`\mathbf{R}_0 = (\mathbf{A}_{\mathrm{in}} + \kappa_{\mathrm{out}}\mathbf{I}_2)^{-1}`$ ($`\kappa_{\mathrm{out}} = \sqrt{\det\mathbf{A}_{\mathrm{out}}}`$) over the gait cycle assembles the symmetric tribological structure tensor $`\boldsymbol{\mathcal{M}}_{\mathrm{cost}}^{(0)}(\boldsymbol{\xi})`$. Its spectral decomposition yields the optimal groove orientation $`\varphi^{\ast}(\boldsymbol{\xi})`$ and the rational closed-dimple aspect-ratio law (**Theorem 4.3**, `CB-06`):

$$
r^{\ast}(\boldsymbol{\xi}) = \min\left(r_{\max},\ \frac{\rho\,\bar{a}_{\mathrm{in}} - \bar{\kappa}_{\mathrm{out}}}{\bar{a}_{\mathrm{in}} - \rho\,\bar{\kappa}_{\mathrm{out}}}\right), \qquad \rho := \sqrt{\frac{\mu_{\max}}{\mu_{\min}}},
$$

with $`r^{\ast} = 1.00`$ for a Newtonian film and $`r^{\ast} = 1.25,\ 1.37,\ 1.37`$ for $`n = 0.6,\ 0.4,\ 0.28`$ in the benchmark of the article (shear-thinning amplification). The tensor is equivariant under orthogonal changes of the loading frame (**Corollary 4.4**), so mirrored loadings give mirror-image inclined grooves ($`\mp 24.68^\circ`$ in the benchmark) without any normal-stress effect.

**Stage-I 3D PDE-adjoint condylar atlas:** Assembling $`\boldsymbol{\mathcal{M}}_{\mathrm{cost}}^{(0)}(\boldsymbol{\xi})`$ directly from the converged 3D Biot–Donnan–Reynolds pressure gradient $`\nabla_{\Gamma_0} p_0`$ and backward-Euler discrete-transpose Reynolds adjoint field $`\nabla_{\Gamma_0}\lambda_0`$ on the multi-radius J-curve condyle ($`R_d = 32\,\mathrm{mm} \to R_p = 18\,\mathrm{mm}`$, $`R_{\mathrm{ML}} = 20\,\mathrm{mm}`$) yields elongated inclined grooves on the central sliding track and peripheral ring (zone means $`r^{\ast} = 5.90`$ and $`6.14`$ at cap $`r_{\max} = 6.5`$) and lower-eccentricity cavities around the medial pivot disc ($`r^{\ast} = 4.97`$, down to $`r^{\ast} \approx 1.13`$ near the pivot). The three zones are diagnostic reporting regions, not imposed on the solver, and comparing the 3D PDE-adjoint atlas against a collinear-adjoint ansatz ($`\nabla_{\Gamma_0}\lambda_0 \parallel \nabla_{\Gamma_0} p_0`$) reveals a median orientation discrepancy of `48.9°`.

### 2.4 Bi-Scale Discrete-Consistent Adjoint and 3D J-Curve Co-Design (Sections 5 & 7, Appendix B, Proposition 5.1)

**Algebraic Weissenberg–Rabinowitsch–Bagley 21G syringe gate:** Clinical thumb-force extrudability ($`F_{\mathrm{piston}} \le F_{\max} = 20\,\mathrm{N}`$ at $`Q_{\mathrm{inj}} = 0.08\,\mathrm{mL\,s^{-1}}`$ through a $`21\mathrm{G} \times 40\,\mathrm{mm}`$ needle from a $`3\,\mathrm{mL}`$ barrel, $`16.7:1`$ contraction) reduces to a strictly monotone one-dimensional algebraic root problem incorporating the Cardano Bagley entrance normal-stress drop $`C_{\mathrm{Bag}} N_1(\tau_w)`$ (**Proposition 5.1(i)**).

**Single-Cholesky four-mode cellular adjoint and backward-Euler discrete transpose recurrence:** Self-adjointness of the symmetric cell tangent $`\mathbf{K}_{\mathrm{cell}} = \mathbf{L}_c\mathbf{L}_c^\top`$ collapses all macroscopic flux and wall-shear sensitivities onto four universal triangular back-substitutions without solving parameter-derivative cell PDEs (**Proposition 5.1(ii)**), coupled to the discrete-consistent backward-Euler transpose recurrence (`CB-07`, 2D strip slopes `1.99 / 2.00`, 3D J-curve condyle slopes `2.00 / 2.00`):

$$
(\mathbf{J}_{\mathrm{fwd}}^n)^\top \boldsymbol{\Lambda}^n = -(\partial_{\mathbf{Y}^n}\mathcal{J})^\top + \Delta t_{n+1}^{-1}\mathbf{M}_{\mathrm{evol}}^\top \boldsymbol{\Lambda}^{n+1}.
$$

**Monolithic 3D J-curve condylar limit-cycle co-design:** Stage I assembles the orientation and aspect-ratio atlas $`(\varphi^{\ast}(\boldsymbol{\xi}), r^{\ast}(\boldsymbol{\xi}))`$ from the 3D PDE forward and discrete-transpose adjoint fields on the multi-radius J-curve condyle; Stage II optimizes $`\boldsymbol{\theta} = (\eta_0, \lambda_c, n, \lambda_{\mathrm{ve}}) \in \Theta_{\mathrm{adm}}`$ jointly with $`(\Delta h, f_{\mathrm{tex}}, r_{\mathrm{lat}}) \in \mathcal{B}_{\mathrm{tex}}`$ by deterministic multi-start SQP driven by exact 3D discrete-transpose-adjoint gradients (`Appendix B`; `CB-08`), with $`F_{\mathrm{piston}} \le F_{\max}`$ and $`R_{\mathrm{split}} \le 1`$ as hard constraints. Five core optimization regimes plus two commercial clinical HA benchmarks (Hyalgan and Synvisc) are evaluated on the identical 3D osteoarthritic cartilage mesh alongside spatial/temporal refinement, orientation, asymmetric micro-ramp, deep-flexion, floor, syringe-ceiling, and prior sensitivity audits.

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
├── viewer_3d/                 # Standalone solver-fed 3D WebGL PBR digital twin (`condyle_pehl_digital_twin.html`)
├── .github/workflows/         # Automated GitHub Actions verification (CB-01..CB-08)
├── code/
│   ├── common/                # Repository-relative paths (`paths.py`) & print styling (`pubstyle.py`)
│   ├── rheology/              # Carreau-Yasuda-BJS fluidity, Cardano PTT, split admissibility, 21G WR-Bagley gate
│   ├── cell/                  # 2D periodic P1 Reynolds FEM, 4-mode Cholesky adjoint, first-order PTT cell closure
│   ├── eshelby/               # Matrix-root-free Eshelby DtN law, 2D quasilinear FEM, structure tensor
│   ├── pehl_biot/             # 3-zone stratified osmotic Biot laws, 2D strip & 3D co-moving J-curve PDE solvers
│   ├── adjoint_codesign/      # Backward-Euler discrete transpose adjoint & FFT Helmholtz filter
│   ├── biomechanics/          # J-curve condyle, periodic ISO 14243-3 gait, 3D Stage-I atlas & 7-regime co-design
│   └── checks/                # One deterministic verification & plotting suite per claim (CB-01..CB-08)
├── data/                      # Script-generated JSON verification metrics & 3D digital-twin spatiotemporal dataset
└── results/
    ├── figures/               # Vector PDF (`pdf.fonttype=42`) & 600 dpi PNG figures (Figs. 4-11, SM1)
    └── tables/                # Machine-readable CSV & Markdown benchmark tables (Tables 3-5)
```

```mermaid
flowchart TD
    Common["code/common/ (paths.py, pubstyle.py)"] --> Rheo["code/rheology/ (Carreau-Yasuda-BJS, Cardano PTT, 21G WR-Bagley)"]
    Rheo --> Cell["code/cell/ (2D Periodic P1 Cell FEM & 4-Mode Cholesky Adjoint)"]
    Rheo --> Esh["code/eshelby/ (D_ext = sqrt(det A_out) S^2, 2D Quasilinear FEM & M_cost^(0))"]
    Cell --> PEHL["code/pehl_biot/ (2D Strip & 3D J-Curve Stratified Osmotic Biot-Reynolds Solvers)"]
    PEHL --> Adj["code/adjoint_codesign/ (Discrete Transpose Adjoint & FFT Helmholtz Filter)"]
    Esh --> Bio["code/biomechanics/ (J-Curve Condyle, Periodic ISO 14243-3 Gait & 3D PDE Co-Design)"]
    Adj --> Bio
    Bio --> Checks["code/checks/check_cb01..cb08_*.py (Automated Claim Verification Suites)"]
    Checks --> Data["data/*.json (incl. condyle_3d_digital_twin.json)"]
    Checks --> Out["results/tables/*.{csv,md}, results/figures/*.{pdf,png} & viewer_3d/"]
```

### Subpackage Reference

| Subpackage | Key Modules | Primary Mathematical & Numerical Responsibilities |
| :--- | :--- | :--- |
| `code/common` | `paths.py`, `pubstyle.py` | Location-independent relative paths (`REPRO_ROOT`, `DATA_DIR`, `RESULTS_DIR`) and journal-width Matplotlib styling (`Okabe-Ito` palette, $`\ge 1.0\,\mathrm{pt}`$ strokes, Type-42 vector PDF + 600 dpi PNG). |
| `code/rheology` | `carreau_yasuda.py`, `ptt_viscoelastic.py`, `injectability_wr.py` | Newton–Legendre–Fenchel Carreau–Yasuda fluidity inversion, 16-point Gauss–Legendre Couette–Poiseuille–slip solver, exact Cardano PTT cubic root $`f_0`$, zero- and first-order PTT stresses, split-admissibility ratio $`R_{\mathrm{split}}`$, and algebraic Weissenberg–Rabinowitsch–Bagley 21G syringe constraint + analytical gradients. |
| `code/cell` | `cell_reynolds_solver.py`, `first_order_viscoelastic_cell.py` | Smooth lower-bounded periodic gap $`\mathcal{M}_{\underline{h}}`$, 2D periodic $`\mathbb{P}_1`$ Newton–FEM solver on $`\mathcal{Y} = [0,1)^2`$, homogenized SPD mobility $`\mathbf{A}_{\mathrm{hom}}`$, 4-mode single-LU/Cholesky cellular sensitivities, and the first-order Reynolds–PTT closure (flux $`\mathbf{Q}_{\mathrm{VE}}`$, closed form for a 1D gap, Fourier-spectral cell solver for the neutrality check). |
| `code/eshelby` | `anisotropic_eshelby.py` | Unimodular shape tensor $`\mathbf{S}_{r,\varphi}`$, exact reaction $`\mathbf{D}_{\mathrm{ext}} = \sqrt{\det\mathbf{A}_{\mathrm{out}}}\,\mathbf{S}_{r,\varphi}^2`$, $`2\times 2`$ interior gradient solver, body-fitted conformal 2D $`\mathbb{P}_1`$ quasilinear exterior FEM on $`B_{R_\infty}(\mathbf{0})`$, and gait-averaged structure tensor $`\boldsymbol{\mathcal{M}}_{\mathrm{cost}}^{(0)}`$ with the rational aspect-ratio law. |
| `code/pehl_biot` | `mixed_biot_reynolds.py`, `coupled_pehl_solver.py`, `condyle_3d_pehl_solver.py` | Three-zone (SZ/MZ/DZ) Wan–Guo–Mow conewise collagen-reinforced osmotic Biot constitutive laws, mixed-lubrication indicator $`\chi_{\mathrm{mix}}(\bar{h})`$, Moreau–Yosida cavitation, monolithic 2D strip and 3D co-moving J-curve Biot–Donnan–Reynolds–Eshelby solvers with graph-colored complex-step/forward-mode exact Jacobians, Helmholtz free-energy audit, and discrete transpose adjoints. |
| `code/adjoint_codesign` | `backward_adjoint.py`, `sobolev_helmholtz.py` | Standalone backward-Euler transpose recurrence solver and 2D FFT periodic Helmholtz–Sobolev $`H_{\mathrm{per}}^1(\mathcal{Y})`$ zero-mean shape-gradient projector. |
| `code/biomechanics` | `condyle_jcurve_geometry.py`, `iso14243_knee_kinematics.py` | Multi-radius sagittal J-curve femoral condyle geometry, $`\mathcal{C}^\infty`$-periodic Fourier fit to tabulated ISO 14243-3 axial loads with medial-pivot kinematics, Stage-I 3D PDE-adjoint atlas, and Stage-II monolithic 3D PDE-adjoint multi-start SQP co-design across 5 optimization regimes, 2 commercial HA benchmarks, and 7 sensitivity families. |
| `viewer_3d` | `condyle_pehl_digital_twin.html` | Standalone zero-dependency Three.js WebGL2 PBR 3D digital twin driven directly by `data/condyle_3d_digital_twin.json` (both live HTTP `fetch` and offline embedded `file://`), visualizing the multi-radius J-curve condyle, non-overlapping Eshelby micro-cavity relief, stratified SZ/MZ/DZ cartilage fields ($`\bar{h}, p_0, p_{p,\mathrm{SZ}}, \sigma_{\mathrm{VM}}^{\mathrm{SZ}}`$), and 21G syringe telemetry across all 7 regimes. |

---

## 4. Claim-to-Script and Output Traceability Matrix

| Claim ID | Manuscript Statement | Verification Script (`code/checks/`) | Exported Dataset (`data/`) | Generated Figures & Tables (`results/`) |
| :---: | :--- | :--- | :--- | :--- |
| **`CB-01`** | **Theorem 2.1** (`PROVED`): Steric-depletion/BJS slip limits, Clausius–Duhem passivity & SZ collagen confinement | `check_cb01_passivity_and_bjs.py` | `cb01_passivity_and_bjs.json` | `table3_passivity_and_bjs.{csv,md}`, `fig04_passivity_and_sz_pressurization.{pdf,png}` |
| **`CB-02`** | **Lemma 3.1, Prop. 3.2, Thm. 3.3** (`PROVED`): Carreau–Yasuda monotonicity, Schur BJS symmetry & $`1/n`$ anisotropy | `check_cb02_carreau_cell_monotonicity.py` | `cb02_carreau_cell_monotonicity.json` | Curves rendered jointly in `fig05` & `fig_sm01` |
| **`CB-03`** | **Propositions 3.4 & 3.5** (`FORMAL`): Cardano PTT stretch root $`f_0`$, $`N_1 \propto \dot{\gamma}^{2/3}`$, first-order Reynolds–PTT closure & first-order neutrality of symmetric textures | `check_cb03_ptt_cardano_reduction.py` | `cb03_ptt_cardano_reduction.json` | `fig05_carreau_ptt_anisotropy.{pdf,png}` |
| **`CB-04`** | **Theorem 4.1** (`PROVED`): $`\mathbf{D}_{\mathrm{ext}} = \sqrt{\det\mathbf{A}_{\mathrm{out}}}\,\mathbf{S}_{r,\varphi}^2`$, uniform interior field & Rayleigh limit | `check_cb04_anisotropic_eshelby_exact.py` | `cb04_anisotropic_eshelby_exact.json` | Verified in `table4` & `fig06b` |
| **`CB-05`** | **Proposition 4.2** (`PROVED`): 2D quasilinear Carreau exterior FEM & $`\mathcal{O}\bigl((\Delta h/h_{\mathrm{out}})^2\bigr)`$ consistency | `check_cb05_quasilinear_exterior_fem.py` | `cb05_quasilinear_exterior_fem.json` | `table4_eshelby_quasilinear_audit.{csv,md}`, `fig06_eshelby_vs_quasilinear_fem.{pdf,png}` |
| **`CB-06`** | **Theorem 4.3 & Cor. 4.4** (`PROVED`): Gait-averaged structure tensor, rational aspect-ratio law, orthogonal equivariance & 3D PDE-adjoint J-curve condylar atlas | `check_cb06_structure_tensor_and_ve_shift.py` | `cb06_structure_tensor_and_ve_shift.json` | `fig08_condyle_3d_and_iso14243_inputs.{pdf,png}`, `fig09_condyle_3zone_laser_atlas.{pdf,png}` |
| **`CB-07`** | **Proposition 5.1 & Eq. (44)** (`PROVED`): 2D & 3D discrete transpose adjoint $`\mathcal{O}(s^2)`$ Taylor & 21G WR–Bagley gate | `check_cb07_adjoint_taylor_and_wr.py` | `cb07_adjoint_taylor_and_wr.json` | `fig07_adjoint_taylor_and_syringe.{pdf,png}`, `fig_sm01_unit_and_taylor_tests.{pdf,png}` |
| **`CB-08`** | **Numerical Finding 7.1** (`NUMERICAL`): Synergy of hydrogel rheology and Eshelby micro-texture in the monolithic 3D J-curve Biot–Donnan–Reynolds–Eshelby PDE (7 regimes + sensitivities + 3D digital twin) | `check_cb08_iso14243_knee_codesign.py` | `cb08_iso14243_knee_codesign.json`, `condyle_3d_digital_twin.json` | `table5_iso14243_clinical_codesign.{csv,md}`, `fig10_multicycle_and_pocket_mechanism.{pdf,png}`, `fig11_iso14243_clinical_codesign.{pdf,png}`, `viewer_3d/condyle_pehl_digital_twin.html` |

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
  journal = {Journal of Non-Newtonian Fluid Mechanics},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

### Software & Data Archive Citation (BibTeX)

```bibtex
@software{JaouhariRachid2026Code,
  author    = {Jaouhari, Mounir and Rachid, Anas},
  title     = {{anisotropic-eshelby-pehl}: Reproducibility and Bi-Scale Co-Design Package for Curved Synovial Poroelastohydrodynamic Lubrication},
  year      = {2027},
  version   = {2.0.0},
  license   = {MIT},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25889695},
  url       = {https://doi.org/10.5281/zenodo.25889695}
}
```

---

## 7. License

This software package, its verification scripts, and its generated datasets and figures are distributed under the terms of the [MIT License](LICENSE) (`Copyright (c) 2026-2027 Mounir Jaouhari and Anas Rachid`).
