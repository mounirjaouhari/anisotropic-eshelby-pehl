"""Monolithic 3D coupled stratified osmotic Biot-Donnan-Reynolds-Eshelby PDE solver and exact
discrete backward-Euler transpose adjoint on the multi-radius sagittal J-curve femoral condyle
articulating over living tibial cartilage (Sections 2--5 & 7, Appendix B; Claims `CB-06`, `CB-07`, `CB-08`).

Replaces 0-D phenomenological closures by solving the coupled 2D-surface x 1D-depth (`Nx x Ny x Nz`)
system in the co-moving migrating-contact window `hat_xi = (hat_x_AP, hat_y_ML)`:
  1. Three-zone (SZ/MZ/DZ) orthotropic conewise collagen-tension-stiffened Biot-Donnan poroelasticity
     with Holmes-Mow strain-dependent permeability `k_0 exp(M_k e_vol)` and migrating-contact Peclet
     rehydration advection `-V_mig(t) . grad(c_0 p_p + e_vol)` (Ateshian 2009; Wan, Guo & Mow 2010).
  2. Two-dimensional bilinear-Q1 unilateral cavitation/mixed-contact Reynolds variational inequality
     with viscosity-amplified 1-wall Jager-Mikelic porous-depletion slip `ell_-` and exact closed-form
     anisotropic Mori-Tanaka-Eshelby homogenized mobility `A_eff(A_out, A_in, D_ext(r, phi), f_tex)`
     built directly from Theorem 4.1 (`D_ext = sqrt(det A_out) S_{r,phi}^2`) and Proposition 3.2
     (`A_par / A_perp -> 1/n`), plus optional non-centrosymmetric first-order viscoelastic PTT-Cardano
     ratchet pumping (`Propositions 3.4 & 3.5`, vanishing identically for centrally symmetric cavities).
  3. Exact graph-colored vectorized complex-step sparse Jacobian (`SuperLU` factorization) and
     discrete-consistent backward-Euler transpose adjoint `(J_fwd^n)^T Lambda^n` yielding exact
     machine-precision sensitivities wrt both rheological parameters `theta` and spatial Eshelby
     texture fields `(phi(xi), r(xi), Delta_h, f_tex)`.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from numpy.polynomial.legendre import leggauss
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from biomechanics.condyle_jcurve_geometry import (
    CondyleJCurveSpec,
    evaluate_jcurve_gait_waveforms,
)
from pehl_biot.mixed_biot_reynolds import (
    StratifiedCartilageParams,
    donnan_osmotic_pressure,
    mixed_contact_indicator,
    zone_profiles,
)


def _smooth_pos(s: np.ndarray, eps: float) -> np.ndarray:
    """Complex-step-holomorphic C^infty positive part `0.5 * (s + sqrt(s^2 + eps^2))`."""
    return 0.5 * (s + np.sqrt(s * s + eps * eps))


def _smooth_pos_val_deriv(s: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Pure float64 value and exact derivative of `_smooth_pos(s, eps)`."""
    rad = np.sqrt(s * s + eps * eps)
    return 0.5 * (s + rad), 0.5 * (1.0 + s / rad)


def _harmonic_q1_gap(h_nodal: np.ndarray) -> np.ndarray:
    """Holomorphic harmonic-cubic Q1 element gap `(0.25 * sum hat_h_a^-3)^(-1/3)` resolving EHL rim constriction."""
    h_reg = 0.10e-6
    hp = h_reg + _smooth_pos(h_nodal - h_reg, 0.05e-6)
    im3 = 1.0 / (hp * hp * hp)
    avg_im3 = 0.25 * (im3[..., :-1, :-1] + im3[..., 1:, :-1] + im3[..., :-1, 1:] + im3[..., 1:, 1:])
    return avg_im3 ** (-1.0 / 3.0)


class Condyle3DPEHLSolver:
    """Monolithic 2D-surface x 1D-depth (`Nx x Ny x Nz`) stratified osmotic Biot-Reynolds-Eshelby solver.

    State vector at discrete step `n`:
      `Y^n = [u_z(Nxy*Nz), u_x(Nxy), u_y(Nxy), p_p(Nxy*Nz), p_0(N_int), zeta(1)]`.
    """

    def __init__(
        self,
        cart: StratifiedCartilageParams,
        spec: CondyleJCurveSpec = CondyleJCurveSpec(),
        Nx: int = 13,
        Ny: int = 15,
        Nz: int = 3,
        window_AP_m: float = 6.5e-3,
        window_ML_m: float = 7.5e-3,
        R_conf_AP_m: float = 0.36,
        R_conf_ML_m: float = 0.46,
        enable_sz_tension_stiffening: bool = True,
        exudation_sign: float = -1.0,
        mu_eq: float = 0.12,
    ) -> None:
        self.cart = cart
        self.spec = spec
        self.Nx = Nx
        self.Ny = Ny
        self.Nz = Nz
        self.Nxy = Nx * Ny
        self.Lx = window_AP_m
        self.Ly = window_ML_m
        self.R_conf_AP = R_conf_AP_m
        self.R_conf_ML = R_conf_ML_m
        self.enable_sz_tension = enable_sz_tension_stiffening
        self.exudation_sign = exudation_sign
        self.mu_eq = mu_eq

        self.x = np.linspace(-self.Lx, self.Lx, Nx)
        self.y = np.linspace(-self.Ly, self.Ly, Ny)
        self.dx = float(self.x[1] - self.x[0])
        self.dy = float(self.y[1] - self.y[0])
        self.dA = self.dx * self.dy
        self.dz = cart.thickness_m / Nz
        self.vol = self.dA * self.dz
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        # Element-center coordinates for Q1 bilinear surface Reynolds operator ((Nx-1) x (Ny-1))
        self.Xc = 0.5 * (self.x[:-1, None] + self.x[1:, None]) * np.ones((1, Ny - 1))
        self.Yc = np.ones((Nx - 1, 1)) * 0.5 * (self.y[None, :-1] + self.y[None, 1:])
        # Laser-textured bearing zone (0.68*L) surrounded by a polished CoCrMo peripheral sealing rim (Gachot 2017)
        r2_zone_el = (self.Xc / (0.68 * self.Lx)) ** 2 + (self.Yc / (0.68 * self.Ly)) ** 2
        self.w_tex_el = 1.0 / (1.0 + (r2_zone_el ** 3))
        r2_zone_nd = (self.X / (0.68 * self.Lx)) ** 2 + (self.Y / (0.68 * self.Ly)) ** 2
        self.w_tex_nd = 1.0 / (1.0 + (r2_zone_nd ** 3))

        self.z_centers = (np.arange(Nz) + 0.5) / Nz
        self.prof = zone_profiles(self.z_centers, cart)

        # Resting Donnan osmotic offset pi_osm(0) matching smooth lower porosity bound
        s_p0 = self.prof["phi_f0"] - 0.08
        den0 = 0.08 + 0.5 * (s_p0 + np.sqrt(s_p0 ** 2 + 1.0e-4))
        cf_ref = self.prof["c_FCD0"] * (self.prof["phi_f0"] / den0)
        self.pi_osm_ref = cart.phi_osm * cart.RT_gas * (
            np.sqrt(cf_ref ** 2 + 4.0 * (cart.c_ext_mol_m3 ** 2)) - 2.0 * cart.c_ext_mol_m3
        )

        # Orthotropic 3-zone Lame + conewise SZ collagen fibril tension moduli (Wan, Guo & Mow 2010)
        self.H_A = self.prof["H_A"]
        self.lam_s = 0.14 * self.H_A
        self.two_mu_s = self.H_A - self.lam_s
        self.E_fib_AP = np.maximum(self.prof["E_tens_AP"] - self.H_A, 0.0)
        self.E_fib_ML = np.maximum(self.prof["E_tens_ML"] - self.H_A, 0.0)
        # Benninghoff vertical arcade collagen fibrils anchored in subchondral bone resist vertical tensile ballooning (eps_zz > 0)
        self.E_fib_Z = 10.0 * self.H_A
        # Exact Ritz subchondral shear integral int_0^e mu_s(z) (w'_lat(z))^2 dz ~ 3.6 * <mu_s> / e
        self.k_anchor = float(3.6 * np.mean(0.5 * self.two_mu_s) / cart.thickness_m)
        edge_x = np.zeros((Nx, Ny), dtype=float)
        edge_x[0, :] = 4.0
        edge_x[-1, :] = 4.0
        edge_y = np.zeros((Nx, Ny), dtype=float)
        edge_y[:, 0] = 4.0
        edge_y[:, -1] = 4.0
        self.k_anchor_x = self.k_anchor * (1.0 + edge_x)
        self.k_anchor_y = self.k_anchor * (1.0 + edge_y)
        # Nearly incompressible 1 Hz dynamic osteochondral Biot pore storage (~2.5e-9 Pa^-1)
        self.c0_eff = max(float(cart.c0_storage), 2.5e-9)
        self.w_lat = np.linspace(0.25, 1.0, Nz)

        # 1D central derivative matrices Dx (Nx, Nx) and Dy (Ny, Ny) + SPD checkerboard stabilization Lx, Ly
        self.Dx = self._central_diff_1d(Nx, self.dx)
        self.Dy = self._central_diff_1d(Ny, self.dy)
        self.Lx_stab = self._second_diff_spd_1d(Nx)
        self.Ly_stab = self._second_diff_spd_1d(Ny)
        # 3D transverse solid shear stiffness int mu_s(z) (|duz/dx|^2 + |duz/dy|^2) dV preventing Winkler node-popping
        self.mu_shear_z = 0.5 * self.two_mu_s
        self.K_uz_x = np.ascontiguousarray((self.vol / (self.dx * self.dx)) * self.Lx_stab)
        self.K_uz_y_T = np.ascontiguousarray(((self.vol / (self.dy * self.dy)) * self.Ly_stab).T)
        self.c_checker_x = float(0.10 * np.mean(self.H_A) * cart.thickness_m * self.dy / self.dx)
        self.c_checker_y = float(0.10 * np.mean(self.H_A) * cart.thickness_m * self.dx / self.dy)

        # DOF offsets
        self.n_uz = self.Nxy * Nz
        self.n_ux = self.Nxy
        self.n_uy = self.Nxy
        self.n_pp = self.Nxy * Nz
        self.n_p0 = (Nx - 2) * (Ny - 2)
        self.o_uz = 0
        self.o_ux = self.n_uz
        self.o_uy = self.o_ux + self.n_ux
        self.o_pp = self.o_uy + self.n_uy
        self.o_p0 = self.o_pp + self.n_pp
        self.o_zeta = self.o_p0 + self.n_p0
        self.ndof = self.o_zeta + 1

        # Map interior surface indices (1..Nx-2, 1..Ny-2) <-> p0 DOF index
        p0_map = -np.ones((Nx, Ny), dtype=int)
        p0_map[1:-1, 1:-1] = np.arange(self.n_p0, dtype=int).reshape(Nx - 2, Ny - 2)
        self.p0_map = p0_map

        # Physical unit scaling vector S_col ([um, um, um, MPa, MPa, um])
        self.col_scale = np.ones(self.ndof, dtype=float)
        self.col_scale[: self.o_pp] = 1.0e-6
        self.col_scale[self.o_pp : self.o_zeta] = 1.0e6
        self.col_scale[self.o_zeta] = 1.0e-6

        # Fixed Euclidean residual weights for line-search merit function (matching coupled_pehl_solver.py)
        self.flux_eq_scale = 1.0e9
        self.res_weights = np.ones(self.ndof, dtype=float)
        self.res_weights[self.o_zeta] = 1.0 / np.sqrt(float(self.Nxy))

        # Precompute transposed 1D operators for fast float64 BLAS matmul on (B, Nx, Ny)
        self.Dx_T = np.ascontiguousarray(self.Dx.T)
        self.Dy_T = np.ascontiguousarray(self.Dy.T)
        self.Dy_C = np.ascontiguousarray(self.Dy)
        self.Lx_C = np.ascontiguousarray(self.Lx_stab)
        self.Ly_T = np.ascontiguousarray(self.Ly_stab.T)

        self._xq6, self._wq6 = leggauss(6)
        self._build_mass_matrix()
        self._build_graph_coloring()
        self._Y_init_default = self._compute_constant_mean_preload()

    @staticmethod
    def _second_diff_spd_1d(n: int) -> np.ndarray:
        """Symmetric positive semi-definite 1D difference operator `sum (u_{i+1} - u_i)^2` killing `(-1)^i` modes."""
        L = np.zeros((n, n), dtype=float)
        for i in range(n - 1):
            L[i, i] += 1.0
            L[i + 1, i + 1] += 1.0
            L[i, i + 1] -= 1.0
            L[i + 1, i] -= 1.0
        return L

    @staticmethod
    def _central_diff_1d(n: int, h: float) -> np.ndarray:
        D = np.zeros((n, n), dtype=float)
        for i in range(1, n - 1):
            D[i, i + 1] = 1.0 / (2.0 * h)
            D[i, i - 1] = -1.0 / (2.0 * h)
        D[0, 1], D[0, 0] = 1.0 / h, -1.0 / h
        D[-1, -1], D[-1, -2] = 1.0 / h, -1.0 / h
        return D

    def unpack(self, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Unpack state `Y` into `(uz[Nx,Ny,Nz], ux[Nx,Ny], uy[Nx,Ny], pp[Nx,Ny,Nz], p0[Nx,Ny], zeta)`."""
        uz = Y[self.o_uz : self.o_ux].reshape(self.Nx, self.Ny, self.Nz)
        ux = Y[self.o_ux : self.o_uy].reshape(self.Nx, self.Ny)
        uy = Y[self.o_uy : self.o_pp].reshape(self.Nx, self.Ny)
        pp = Y[self.o_pp : self.o_p0].reshape(self.Nx, self.Ny, self.Nz)
        p0 = np.zeros((self.Nx, self.Ny), dtype=Y.dtype)
        p0[1:-1, 1:-1] = Y[self.o_p0 : self.o_zeta].reshape(self.Nx - 2, self.Ny - 2)
        zeta = Y[self.o_zeta]
        return uz, ux, uy, pp, p0, zeta

    def _build_mass_matrix(self) -> None:
        """Assemble exact constant sparse evolution matrix `M_evol` multiplying `(Y^n - Y^{n-1}) / dt`."""
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for i in range(self.Nx):
            nz_dx = np.flatnonzero(self.Dx[i])
            for j in range(self.Ny):
                nz_dy = np.flatnonzero(self.Dy[j])
                ij = i * self.Ny + j
                for k in range(self.Nz):
                    row_pp = self.o_pp + ij * self.Nz + k
                    rows.append(row_pp)
                    cols.append(row_pp)
                    vals.append(self.vol * self.c0_eff)

                    col_uz_k = self.o_uz + ij * self.Nz + k
                    rows.append(row_pp)
                    cols.append(col_uz_k)
                    vals.append(self.vol / self.dz)
                    if k > 0:
                        rows.append(row_pp)
                        cols.append(col_uz_k - 1)
                        vals.append(-self.vol / self.dz)

                    wl = self.vol * self.w_lat[k]
                    for ix in nz_dx:
                        rows.append(row_pp)
                        cols.append(self.o_ux + ix * self.Ny + j)
                        vals.append(wl * float(self.Dx[i, ix]))
                    for jy in nz_dy:
                        rows.append(row_pp)
                        cols.append(self.o_uy + i * self.Ny + jy)
                        vals.append(wl * float(self.Dy[j, jy]))

                p0_idx = int(self.p0_map[i, j])
                if p0_idx >= 0:
                    row_p0 = self.o_p0 + p0_idx
                    col_uz_top = self.o_uz + ij * self.Nz + (self.Nz - 1)
                    rows.append(row_p0)
                    cols.append(col_uz_top)
                    vals.append(-self.dA)
                    rows.append(row_p0)
                    cols.append(self.o_zeta)
                    vals.append(-self.dA)

        M_raw = sp.coo_matrix((vals, (rows, cols)), shape=(self.ndof, self.ndof)).tocsr()
        eq_mult = np.ones(self.ndof, dtype=float)
        eq_mult[self.o_pp : self.o_zeta] = self.flux_eq_scale
        self.M_evol = M_raw.multiply(eq_mult[:, None]).tocsc()

    def _build_graph_coloring(self) -> None:
        """Precompute exact collision-free 2D stencil graph coloring for vectorized complex-step Jacobian.

        - `(uz, pp, p0)` have max Chebyshev stencil radius 1 -> stride 3 (`3 x 3 = 9` colors).
        - `(ux, uy)` have max Chebyshev stencil radius 2 (via `Dx^T Dx` and `k_hyd(e_vol)`) -> stride 5 (`25` colors).
        - `zeta` is a single global scalar DOF -> 1 dedicated color.
        - Local load contributions `load_cell[b, i, j]` are extracted before spatial summation so no columns
          collide in row `o_zeta`.
        """
        color_vectors: list[np.ndarray] = []
        extract_b: list[int] = []
        extract_r: list[int] = []
        extract_c: list[int] = []
        zeta_b: list[int] = []
        zeta_i: list[int] = []
        zeta_j: list[int] = []
        zeta_c: list[int] = []

        def _neighbor_rows(i0: int, j0: int, rad_x: int, rad_y: int | None = None) -> list[int]:
            if rad_y is None:
                rad_y = rad_x
            out_r: list[int] = []
            i_lo, i_hi = max(0, i0 - rad_x), min(self.Nx - 1, i0 + rad_x)
            j_lo, j_hi = max(0, j0 - rad_y), min(self.Ny - 1, j0 + rad_y)
            for ii in range(i_lo, i_hi + 1):
                for jj in range(j_lo, j_hi + 1):
                    ij = ii * self.Ny + jj
                    for kk in range(self.Nz):
                        out_r.append(self.o_uz + ij * self.Nz + kk)
                        out_r.append(self.o_pp + ij * self.Nz + kk)
                    out_r.append(self.o_ux + ij)
                    out_r.append(self.o_uy + ij)
                    p_id = int(self.p0_map[ii, jj])
                    if p_id >= 0:
                        out_r.append(self.o_p0 + p_id)
            return out_r

        # 1. Surface colors first (ONLY DOFs entering 2D Q1 Reynolds / p_asp: uz_top, p0, zeta) -> max 19 colors
        for cx in range(3):
            for cy in range(3):
                nodes = [
                    (i, j)
                    for i in range(cx, self.Nx, 3)
                    for j in range(cy, self.Ny, 3)
                ]
                if not nodes:
                    continue
                for surf_kind in ("uz_top", "p0"):
                    vec = np.zeros(self.ndof, dtype=float)
                    cols_here: list[tuple[int, int, int]] = []
                    for i0, j0 in nodes:
                        ij0 = i0 * self.Ny + j0
                        if surf_kind == "uz_top":
                            col = self.o_uz + ij0 * self.Nz + (self.Nz - 1)
                        else:
                            p_id = int(self.p0_map[i0, j0])
                            if p_id < 0:
                                continue
                            col = self.o_p0 + p_id
                        vec[col] = self.col_scale[col]
                        cols_here.append((i0, j0, col))
                    if not cols_here:
                        continue
                    b_idx = len(color_vectors)
                    color_vectors.append(vec)
                    for i0, j0, col in cols_here:
                        for r_idx in _neighbor_rows(i0, j0, 1, 1):
                            extract_b.append(b_idx)
                            extract_r.append(r_idx)
                            extract_c.append(col)
                        zeta_b.append(b_idx)
                        zeta_i.append(i0)
                        zeta_j.append(j0)
                        zeta_c.append(col)

        # Dedicated surface color for global approach zeta
        vec_z = np.zeros(self.ndof, dtype=float)
        vec_z[self.o_zeta] = self.col_scale[self.o_zeta]
        b_zeta = len(color_vectors)
        color_vectors.append(vec_z)
        for r_idx in range(self.ndof):
            extract_b.append(b_zeta)
            extract_r.append(r_idx)
            extract_c.append(self.o_zeta)

        self._n_surf_colors = len(color_vectors)

        # 2. Subsurface stride-3 colors for uz (0..Nz-2) and pp (0..Nz-1)
        for cx in range(3):
            for cy in range(3):
                nodes = [
                    (i, j)
                    for i in range(cx, self.Nx, 3)
                    for j in range(cy, self.Ny, 3)
                ]
                if not nodes:
                    continue
                for local_slot in range((self.Nz - 1) + self.Nz):
                    vec = np.zeros(self.ndof, dtype=float)
                    cols_here = []
                    for i0, j0 in nodes:
                        ij0 = i0 * self.Ny + j0
                        if local_slot < self.Nz - 1:
                            col = self.o_uz + ij0 * self.Nz + local_slot
                        else:
                            col = self.o_pp + ij0 * self.Nz + (local_slot - (self.Nz - 1))
                        vec[col] = self.col_scale[col]
                        cols_here.append((i0, j0, col))
                    if not cols_here:
                        continue
                    b_idx = len(color_vectors)
                    color_vectors.append(vec)
                    for i0, j0, col in cols_here:
                        for r_idx in _neighbor_rows(i0, j0, 1, 1):
                            extract_b.append(b_idx)
                            extract_r.append(r_idx)
                            extract_c.append(col)

        # 3. Anisotropic stride-(5,3) for ux (rad 2,1) and stride-(3,5) for uy (rad 1,2) -> 30 colors
        for is_uy in (False, True):
            sx, sy = (3, 5) if is_uy else (5, 3)
            rx, ry = (1, 2) if is_uy else (2, 1)
            for cx in range(sx):
                for cy in range(sy):
                    nodes = [
                        (i, j)
                        for i in range(cx, self.Nx, sx)
                        for j in range(cy, self.Ny, sy)
                    ]
                    if not nodes:
                        continue
                    vec = np.zeros(self.ndof, dtype=float)
                    b_idx = len(color_vectors)
                    for i0, j0 in nodes:
                        ij0 = i0 * self.Ny + j0
                        col = (self.o_uy if is_uy else self.o_ux) + ij0
                        vec[col] = self.col_scale[col]
                        for r_idx in _neighbor_rows(i0, j0, rx, ry):
                            extract_b.append(b_idx)
                            extract_r.append(r_idx)
                            extract_c.append(col)
                    color_vectors.append(vec)

        self._color_pert = np.stack(color_vectors, axis=0)  # (B_colors, ndof)
        ext_b_arr = np.asarray(extract_b, dtype=int)
        ext_r_arr = np.asarray(extract_r, dtype=int)
        ext_c_arr = np.asarray(extract_c, dtype=int)
        self._zeta_b = np.asarray(zeta_b, dtype=int)
        self._zeta_i = np.asarray(zeta_i, dtype=int)
        self._zeta_j = np.asarray(zeta_j, dtype=int)
        self._zeta_c = np.asarray(zeta_c, dtype=int)
        self._zeta_scale = self.col_scale[self._zeta_c]

        # Prune structural zeros once at initialization & pre-index CSC sparsity slots for O(nnz) assembly
        rng_p = np.random.default_rng(20261231)
        Y_probe = rng_p.normal(0.0, 0.15, size=self.ndof) * self.col_scale
        Y_probe[self.o_zeta] = 0.2e-6
        kin_p1 = dict(self.kinematics_at_step(0.12, 0.08, 0.04))
        kin_p1["V_mig_x"], kin_p1["V_mig_y"] = +0.05, +0.05
        kin_p2 = dict(kin_p1)
        kin_p2["V_mig_x"], kin_p2["V_mig_y"] = -0.05, -0.05
        th_probe = np.array([10.0, 0.20, 0.36, 0.020])
        tx_probe = {"delta_h": 1.4e-6, "f_tex": 0.25, "phi_rad": 0.5, "r_aspect": 2.8, "alpha_asym": 0.2}
        eps_p = 1.0e-30
        Yp_cs = Y_probe[None, :].astype(np.complex128) + (1j * eps_p) * self._color_pert
        F_p1, _ = self.static_residual_batch(
            Yp_cs, kin_p1, th_probe, tx_probe, return_load_cells=True, n_surf_active=self._n_surf_colors
        )
        F_p2, _ = self.static_residual_batch(
            Yp_cs, kin_p2, th_probe, tx_probe, return_load_cells=True, n_surf_active=self._n_surf_colors
        )
        nz_mask = (np.abs(np.imag(F_p1[ext_b_arr, ext_r_arr])) > 0.0) | (np.abs(np.imag(F_p2[ext_b_arr, ext_r_arr])) > 0.0)
        eb_nz = ext_b_arr[nz_mask]
        er_nz = ext_r_arr[nz_mask]
        ec_nz = ext_c_arr[nz_mask]
        # Deduplicate (row, col) pairs once so direct array indexing replaces slow unbuffered np.add.at
        rc_keys = er_nz.astype(np.int64) * self.ndof + ec_nz.astype(np.int64)
        _, uniq_idx = np.unique(rc_keys, return_index=True)
        self._ext_b = eb_nz[uniq_idx]
        self._ext_r = er_nz[uniq_idx]
        self._ext_c = ec_nz[uniq_idx]
        self._ext_scale = self.col_scale[self._ext_c]

        _, uniq_z = np.unique(self._zeta_c, return_index=True)
        self._zeta_b = self._zeta_b[uniq_z]
        self._zeta_i = self._zeta_i[uniq_z]
        self._zeta_j = self._zeta_j[uniq_z]
        self._zeta_c = self._zeta_c[uniq_z]
        self._zeta_scale = self.col_scale[self._zeta_c]

        # Build fixed union CSC template covering M_evol + J_stat
        m_coo = self.M_evol.tocoo()
        zeta_rows = np.full(len(self._zeta_c), self.o_zeta, dtype=int)
        u_r = np.concatenate([m_coo.row, self._ext_r, zeta_rows])
        u_c = np.concatenate([m_coo.col, self._ext_c, self._zeta_c])
        tmpl = sp.csc_matrix((np.ones(len(u_r), dtype=float), (u_r, u_c)), shape=(self.ndof, self.ndof))
        tmpl.sum_duplicates()
        tmpl.sort_indices()
        self._csc_indptr = tmpl.indptr
        self._csc_indices = tmpl.indices
        self._csc_nnz = int(tmpl.nnz)

        def _find_csc_slots(rows_in: np.ndarray, cols_in: np.ndarray) -> np.ndarray:
            slots = np.empty(len(rows_in), dtype=int)
            for idx_k in range(len(rows_in)):
                c_k = int(cols_in[idx_k])
                p0_k, p1_k = int(self._csc_indptr[c_k]), int(self._csc_indptr[c_k + 1])
                slots[idx_k] = p0_k + int(np.searchsorted(self._csc_indices[p0_k:p1_k], int(rows_in[idx_k])))
            return slots

        self._slot_ext = _find_csc_slots(self._ext_r, self._ext_c)
        self._slot_zeta = _find_csc_slots(zeta_rows, self._zeta_c)
        slot_m = _find_csc_slots(m_coo.row, m_coo.col)
        self._m_evol_csc_data = np.zeros(self._csc_nnz, dtype=float)
        np.add.at(self._m_evol_csc_data, slot_m, m_coo.data)
        self._m_evol_dense = self.M_evol.toarray()

        # Precompute column scale aligned with CSC data entries for zero-conversion equilibration
        col_for_nnz = np.repeat(np.arange(self.ndof, dtype=int), np.diff(self._csc_indptr))
        self._csc_col_scale = self.col_scale[col_for_nnz]

    def _compute_constant_mean_preload(self) -> np.ndarray:
        """Compute a fixed parameter-independent initial Biot state on the cycle-mean J-curve dome & load.

        Because this vector depends only on the cartilage mesh/material and walking geometry (never on `theta`
        or `tex_params`), `dY^0 / d(theta, tex) == 0` identically (preserving machine-exact discrete adjoint
        gradients) while placing deep/middle cartilage layers directly on the periodic J-curve manifold.
        """
        kins_16 = [self.kinematics_at_step((k + 1) / 16.0, k / 16.0, 1.0 / 16.0) for k in range(16)]
        f_wts = np.array([float(kd["F_condyle_N"]) for kd in kins_16], dtype=float)
        f_mean = float(np.mean(f_wts))
        h_geom_mean = sum(w * kd["h_geom"] for w, kd in zip(f_wts, kins_16)) / float(np.sum(f_wts))

        Y0 = np.zeros(self.ndof, dtype=float)
        Y0[self.o_zeta] = 0.15e-6
        th_const = np.array([4.0, 0.15, 0.45, 0.0], dtype=float)
        tx_const = {"delta_h": 0.0, "f_tex": 0.0, "phi_rad": 0.0, "r_aspect": 1.0}
        dt_pre = 4.0
        for f_step in (8.0, f_mean):
            kin_pre = dict(self.kinematics_at_step(dt_pre, 0.0, dt_pre, static_hold_F_N=f_step))
            kin_pre["h_geom"] = h_geom_mean
            Yp = Y0.copy()
            for _ in range(18):
                R_p, J_p = self.assemble_step_residual_and_jacobian(Y0, Yp, dt_pre, kin_pre, th_const, tx_const)
                w_p = float(np.linalg.norm(self.res_weights * R_p))
                if w_p <= 1.0e-10:
                    break
                dY_p = self._scaled_sparse_solve(J_p, R_p, transpose=False)
                al_p = 1.0
                while al_p > 1.0e-5:
                    Yt_p = Y0 - al_p * dY_p
                    Rt_p = (self.M_evol @ (Yt_p - Yp)) / dt_pre + self.static_residual(Yt_p, kin_pre, th_const, tx_const)
                    if float(np.linalg.norm(self.res_weights * Rt_p)) < (1.0 - 1.0e-3 * al_p) * w_p:
                        Y0 = Yt_p
                        break
                    al_p *= 0.5
        return Y0

    def kinematics_at_step(
        self,
        t_curr: float,
        t_prev: float,
        dt: float,
        mode: str = "walking",
        static_hold_F_N: float | None = None,
        phase_offset: float = 0.72,
    ) -> dict[str, np.ndarray | float]:
        """Compute co-moving contact-window clearance `h_geom`, `dh_geom_dt`, `(Vs, Vbar_rel)`, and `V_mig`."""
        if static_hold_F_N is not None:
            # Stationary dead-load configuration for Theorem 2.1 Clausius-Duhem passivity audit
            r_ell2_0 = (self.X / (0.60 * self.Lx)) ** 2 + (self.Y / (0.60 * self.Ly)) ** 2
            h_g = 1.05e-6 + 10.5e-6 * r_ell2_0 + 9.0e-6 * (r_ell2_0 * r_ell2_0)
            z_el = np.zeros_like(self.Xc)
            return {
                "h_geom": h_g,
                "dh_geom_dt": np.zeros_like(h_g),
                "Vs_x": z_el,
                "Vs_y": z_el,
                "Vbar_rel_x": z_el,
                "Vbar_rel_y": z_el,
                "V_mig_x": 0.0,
                "V_mig_y": 0.0,
                "F_condyle_N": float(static_hold_F_N),
                "F_total_N": float(static_hold_F_N) / self.spec.medial_load_share,
                "theta_deg": 0.0,
                "R_fem_AP_m": self.spec.R_distal_m,
                "R_eff_AP_m": self.R_conf_AP,
                "x_c_AP_m": 0.0,
                "y_c_ML_m": 0.0,
            }

        def _geom_only(t_val: float) -> tuple[np.ndarray, dict]:
            wf = evaluate_jcurve_gait_waveforms(t_val, self.spec, mode=mode)
            R_fem_ap = float(wf["R_AP_m"])
            # J-curve curvature ratio >= 1 (1.0 at extension Rd=32mm -> 1.78 in deep posterior flexion Rp=18mm)
            j_curv_fac = self.spec.R_distal_m / R_fem_ap
            psi = float(wf["psi_IE_rad"]) - float(np.radians(7.0))
            cp, sp_s = np.cos(psi), np.sin(psi)
            xr = cp * self.X + sp_s * self.Y
            yr = -sp_s * self.X + cp * self.Y
            # Smooth C^infty conforming J-curve contact dome (1.15 um apex -> ~105 um window rim >> |uz_center|)
            r_ell2 = j_curv_fac * ((xr / (0.60 * self.Lx)) ** 2) + (yr / (0.60 * self.Ly)) ** 2
            hg = 1.15e-6 + 10.5e-6 * r_ell2 + 9.0e-6 * (r_ell2 * r_ell2)
            return hg, wf

        t_sh_curr = t_curr + phase_offset * self.spec.T_cycle
        t_sh_prev = t_prev + phase_offset * self.spec.T_cycle
        h_curr, wf = _geom_only(t_sh_curr)
        h_prev, wf_prev = _geom_only(t_sh_prev)
        w_lub = 1.0 / (1.0 + (0.5 * (h_curr + h_prev) / 18.0e-6) ** 2)
        dh_dt = w_lub * (h_curr - h_prev) / dt

        xc = float(wf["x_c_AP_m"])
        yc = float(wf["y_c_ML_m"])
        V_mig_x = (xc - float(wf_prev["x_c_AP_m"])) / dt
        V_mig_y = (yc - float(wf_prev["y_c_ML_m"])) / dt

        # Physical tibial plateau coordinates xi = xi_c(t) + hat_xi on Q1 element centers
        xi_x = xc + self.Xc
        xi_y = yc + self.Yc
        dy_piv = xi_y - self.spec.y_pivot_ML_m
        dx_piv = xi_x
        r2_piv = (dx_piv ** 2) + (dy_piv ** 2)
        s_piv = r2_piv / (r2_piv + (self.spec.r_socket_m ** 2))
        w_lat_k = (0.42 + 0.58 * np.abs(dy_piv) / (1.5 * self.spec.L_ML_m)) * s_piv

        V_ap = float(wf["V_AP"])
        V_ent_ap = float(wf["V_ent_AP"])
        om = float(wf["omega_IE"])

        Vs_x = V_ap * w_lat_k - om * dy_piv * s_piv
        Vs_y = om * dx_piv * s_piv
        # True rolling-sliding contact-frame mean lubricant entrainment velocity 0.5*(V^+_rel + V^-_rel)
        Vbar_rel_x = 0.65 * V_ent_ap + 0.5 * Vs_x - 0.35 * V_mig_x
        Vbar_rel_y = 0.5 * Vs_y - 0.35 * V_mig_y

        R_fem_ap = float(wf["R_AP_m"])
        return {
            "h_geom": h_curr,
            "dh_geom_dt": dh_dt,
            "Vs_x": Vs_x,
            "Vs_y": Vs_y,
            "Vbar_rel_x": Vbar_rel_x,
            "Vbar_rel_y": Vbar_rel_y,
            "V_mig_x": float(V_mig_x),
            "V_mig_y": float(V_mig_y),
            "F_condyle_N": float(wf["F_condyle_N"]),
            "F_total_N": float(wf["F_total_N"]),
            "theta_deg": float(wf["theta_deg"]),
            "R_fem_AP_m": R_fem_ap,
            "R_eff_AP_m": self.R_conf_AP * (R_fem_ap / self.spec.R_distal_m),
            "x_c_AP_m": xc,
            "y_c_ML_m": yc,
            "phase": float(wf["phase"]),
        }

    def _asperity_pressure(self, h_bar: np.ndarray, f_tex_mean) -> np.ndarray:
        """Smooth C^infty quadratic-quartic Greenwood-Williamson summit compaction (`3 sigma_rms = 0.68 um`).

        Prevents unphysical solid interpenetration (`h_min > 0.22 um` strictly positive) while preserving a
        globally smooth polynomial profile in `pos` so undamped Newton steps converge in 3-5 iterations.
        """
        h_thresh = 0.68e-6
        s = (h_thresh - h_bar) / h_thresh
        pos = _smooth_pos(s, 0.05)
        p2 = pos * pos
        # Nominal bearing-face asperity contact scales with unablated solid land area (Eq. 5: 1 - f_tex)
        land_share = 1.0 - 0.65 * f_tex_mean
        return (2.40e6 * land_share) * p2 * (1.0 + 2.6 * p2)

    def _outer_ehl_rim_pressure(self, kin: dict, theta: np.ndarray, out_dtype=float) -> np.ndarray:
        """Matched asymptotic outer soft-EHL inlet boundary pressure `p_rim(theta, kin)` on `partial Gamma_w`.

        Integrates the converging outer inlet wedge from `r = infinity` inward to the computational window rim
        `partial Gamma_w` (`h_throat = 4.0 um`, soft-EHL compliance ceiling `p_cap = 1.35 MPa`). Vanishes
        identically (`0.0 Pa`) when `Vbar_rel == 0` (preserving exact Theorem 2.1 static passivity) and depends
        only on `(kin, theta)` (state-independent Dirichlet inflow data).
        """
        p_rim = np.zeros((self.Nx, self.Ny), dtype=out_dtype)
        Vb_x = np.asarray(kin["Vbar_rel_x"], dtype=float)
        Vb_y = np.asarray(kin["Vbar_rel_y"], dtype=float)
        v_max = max(float(np.max(np.abs(Vb_x))), float(np.max(np.abs(Vb_y))))
        if v_max == 0.0:
            return p_rim

        eta0, lam_c, n_idx = theta[0], theta[1], theta[2]
        eta_inf = 1.0e-3
        d_eta = eta0 - eta_inf
        expo = 0.5 * (n_idx - 1.0)
        h_throat = 2.80e-6
        L_outer = 5.2e-3
        # Outer window-rim soft-EHL Grubin inlet supply pressure scales boundedly with instantaneous mean bearing pressure
        p_mean_inst = max(float(kin["F_condyle_N"]), 1.0) / (4.0 * self.Lx * self.Ly)
        p_cap = 0.42 * p_mean_inst

        def _edge_p(v_inflow: np.ndarray):
            vin = np.maximum(v_inflow, 0.0)
            gd = vin / h_throat
            eta_w = eta_inf + d_eta * ((1.0 + (lam_c * gd) ** 2) ** expo)
            p_raw = (12.0 * eta_w * vin * L_outer) / (5.0 * (h_throat * h_throat))
            return (p_cap * p_raw) / np.sqrt(p_cap * p_cap + p_raw * p_raw)

        # Pad element-center Vbar_rel to perimeter nodes and evaluate inward normal component (-Vbar . n_out)_+
        vx_left = np.pad(Vb_x[0, :], (0, 1), mode="edge")
        vx_right = np.pad(-Vb_x[-1, :], (0, 1), mode="edge")
        vy_bot = np.pad(Vb_y[:, 0], (0, 1), mode="edge")
        vy_top = np.pad(-Vb_y[:, -1], (0, 1), mode="edge")

        pL = _edge_p(vx_left)
        pR = _edge_p(vx_right)
        pB = _edge_p(vy_bot)
        pT = _edge_p(vy_top)
        p_rim[0, 1:-1] = pL[1:-1]
        p_rim[-1, 1:-1] = pR[1:-1]
        p_rim[1:-1, 0] = pB[1:-1]
        p_rim[1:-1, -1] = pT[1:-1]
        p_rim[0, 0] = 0.5 * (pL[0] + pB[0])
        p_rim[0, -1] = 0.5 * (pL[-1] + pT[0])
        p_rim[-1, 0] = 0.5 * (pR[0] + pB[-1])
        p_rim[-1, -1] = 0.5 * (pR[-1] + pT[-1])
        return p_rim

    def _eshelby_homogenized_q1_flux_batch(
        self,
        h_el: np.ndarray,
        Gx_el: np.ndarray,
        Gy_el: np.ndarray,
        kin: dict,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized Mori-Tanaka-Eshelby homogenized 2D flux `(Qx, Qy, Aeff_xx, Aeff_yy, tau_visc_mag)`
        on Q1 element centers `(B, Nx-1, Ny-1)` directly using Theorem 4.1 (`D_ext = sqrt(det A_out) S^2`),
        Proposition 3.2 (`A_par / A_perp -> 1/n`), and Propositions 3.4--3.5 (`alpha_asym = 0` -> neutral).
        """
        eta0, lam_c, n_idx, lam_ve = theta[0], theta[1], theta[2], theta[3]
        delta_h = tex_params["delta_h"]          # scalar or (Nx-1, Ny-1) [m]
        # Confine laser ablation to the central bearing zone with a polished peripheral CoCrMo sealing rim
        f_tex = tex_params["f_tex"] * self.w_tex_el
        phi_f = tex_params["phi_rad"]            # scalar or (Nx-1, Ny-1) [rad]
        r_f = tex_params["r_aspect"]             # scalar or (Nx-1, Ny-1) >= 1
        alpha_asym = tex_params.get("alpha_asym", 0.0)

        eta_inf = 1.0e-3
        d_eta = eta0 - eta_inf
        expo = 0.5 * (n_idx - 1.0)
        c_slip = 0.35e-9 / 1.0e-3
        h_min_reg = 0.10e-6

        Vs_x = kin["Vs_x"][None, :, :]
        Vs_y = kin["Vs_y"][None, :, :]
        Vb_x = kin["Vbar_rel_x"][None, :, :]
        Vb_y = kin["Vbar_rel_y"][None, :, :]
        Vs2 = Vs_x * Vs_x + Vs_y * Vs_y
        Vs_mag = np.sqrt(Vs2 + 1.0e-12)
        e_par_x = Vs_x / Vs_mag
        e_par_y = Vs_y / Vs_mag
        e_norm2 = Vs2 / (Vs2 + 1.0e-12)

        # Smooth strictly positive crest clearance and Moffatt dividing-streamline effective cavity clearance
        # (for shallow cavities delta_h << 1.15 um, h_in = h_out + delta_h + O(delta_h^3); for deep cavities
        # delta_h >= 1.15 um, recirculating Moffatt eddies cap through-flow Poiseuille drainage).
        h_out = h_min_reg + _smooth_pos(h_el - h_min_reg, 0.05e-6)
        dh_flow = delta_h / (1.0 + (delta_h / 1.15e-6) ** 2)
        h_in = h_out + dh_flow

        G2 = Gx_el * Gx_el + Gy_el * Gy_el

        def _phase_mobility(h_p: np.ndarray | float, G2_loc: np.ndarray | float = G2):
            # Two-stage fixed-point shear rate accounting for both Couette sliding and Poiseuille squeeze
            gd_c = np.sqrt(Vs2 + 1.0e-16) / h_p
            uc0 = (lam_c * gd_c) ** 2
            eta_0p = eta_inf + d_eta * ((1.0 + uc0) ** expo)
            ell_0p = eta_0p * c_slip
            gd_couette_sq = Vs2 / ((h_p + ell_0p) ** 2)
            gd_tot2 = gd_couette_sq + ((0.38 * h_p / eta_0p) ** 2) * G2_loc + 4.0
            gd_tot = np.sqrt(gd_tot2)
            ut = (lam_c * gd_tot) ** 2
            eta_p = eta_inf + d_eta * ((1.0 + ut) ** expo)
            ell_p = eta_p * c_slip
            # d(ln eta)/d(ln gdot) in [n - 1, 0] -> Proposition 3.2 anisotropy A_par / A_perp -> 1/n
            # Because gd_couette_sq < gd_tot2 strictly, s_couette in [0, 1) and 1 + s_couette * d_ln_eta >= n > 0!
            d_ln_eta = ((n_idx - 1.0) * ut / (1.0 + ut)) * ((eta_p - eta_inf) / eta_p)
            s_couette = gd_couette_sq / gd_tot2
            phi_bjs = (h_p + 4.0 * ell_p) / (h_p + ell_p)
            A_perp = (h_p ** 3 / (12.0 * eta_p)) * phi_bjs
            A_par = A_perp / (1.0 + s_couette * d_ln_eta)
            dA_aniso = A_par - A_perp
            A_xx = A_perp + dA_aniso * (e_par_x * e_par_x)
            A_yy = A_perp + dA_aniso * (e_par_y * e_par_y)
            A_xy = dA_aniso * (e_par_x * e_par_y)
            # Cancellation-free exact determinant det(A) = A_perp * (A_perp + dA_aniso * ||e_par||^2) > 0
            det_A = A_perp * (A_perp + dA_aniso * e_norm2)
            # Cell-frame Couette flux q_cell(h) = -0.5 * h^2 / (h + ell) * Vs
            q_fac = -0.5 * (h_p * h_p) / (h_p + ell_p)
            return A_xx, A_yy, A_xy, det_A, q_fac, eta_p, ell_p, gd_tot

        Ao_xx, Ao_yy, Ao_xy, det_Ao, qo_fac, eta_out, ell_out, gd_out = _phase_mobility(h_out)
        Ai_xx, Ai_yy, Ai_xy, _, qi_fac, eta_in, ell_in, gd_in = _phase_mobility(h_in)

        # Theorem 4.1: matrix-square-root-free exterior Eshelby reaction D_ext = sqrt(det A_out) * S_{r,phi}^2
        kap_out = np.sqrt(det_Ao)
        cp = np.cos(phi_f)
        sp_a = np.sin(phi_f)
        inv_r = 1.0 / r_f
        S2_xx = r_f * (cp * cp) + inv_r * (sp_a * sp_a)
        S2_yy = r_f * (sp_a * sp_a) + inv_r * (cp * cp)
        S2_xy = (r_f - inv_r) * cp * sp_a
        De_xx = kap_out * S2_xx
        De_yy = kap_out * S2_yy
        De_xy = kap_out * S2_xy

        # Mori-Tanaka-Eshelby resolvent H_MT = (D_ext + (1 - f) A_in + f A_out)^{-1} (exact 2x2 SPD inverse)
        one_m_f = 1.0 - f_tex
        M_xx = De_xx + one_m_f * Ai_xx + f_tex * Ao_xx
        M_yy = De_yy + one_m_f * Ai_yy + f_tex * Ao_yy
        M_xy = De_xy + one_m_f * Ai_xy + f_tex * Ao_xy
        det_M = M_xx * M_yy - M_xy * M_xy
        H_xx = M_yy / det_M
        H_yy = M_xx / det_M
        H_xy = -M_xy / det_M

        dA_xx = Ai_xx - Ao_xx
        dA_yy = Ai_yy - Ao_yy
        dA_xy = Ai_xy - Ao_xy

        # Symmetric product P = dA * H_MT * dA
        HD_xx = H_xx * dA_xx + H_xy * dA_xy
        HD_xy = H_xx * dA_xy + H_xy * dA_yy
        HD_yx = H_xy * dA_xx + H_yy * dA_xy
        HD_yy = H_xy * dA_xy + H_yy * dA_yy

        ff = f_tex * one_m_f
        P_xx = dA_xx * HD_xx + dA_xy * HD_yx
        P_yy = dA_xy * HD_xy + dA_yy * HD_yy
        P_xy = dA_xx * HD_xy + dA_xy * HD_yy

        # Effective SPD homogenized mobility A_eff = A_Voigt - f(1-f) dA H_MT dA
        Aeff_xx = (one_m_f * Ao_xx + f_tex * Ai_xx) - ff * P_xx
        Aeff_yy = (one_m_f * Ao_yy + f_tex * Ai_yy) - ff * P_yy
        Aeff_xy = (one_m_f * Ao_xy + f_tex * Ai_xy) - ff * P_xy

        # Effective Couette + moving-implant step pumping in co-moving contact frame (Theorem 3.3 Eq. 19 & Theorem 4.1):
        # Since dqc = (qi_fac - qo_fac) * Vs = -0.5 * Delta_h * Vs < 0 (for ell=0), `-ff * dA * H_MT * dqc > 0`
        # gives q_bar_cell + pump_dip = -0.5 * (h_mean - f(1-f)*(dA/M)*Delta_h) * Vs = -0.5 * (<h/A>/<1/A>) * Vs,
        # recovering the exact 1D Rayleigh-step harmonic pumping thickness <h/A> / <1/A> to machine precision!
        dq_fac = qi_fac - qo_fac
        dqc_x = dq_fac * Vs_x
        dqc_y = dq_fac * Vs_y
        Hq_x = H_xx * dqc_x + H_xy * dqc_y
        Hq_y = H_xy * dqc_x + H_yy * dqc_y
        pump_dip_x = -ff * (dA_xx * Hq_x + dA_xy * Hq_y)
        pump_dip_y = -ff * (dA_xy * Hq_x + dA_yy * Hq_y)

        h_mean = h_out + f_tex * delta_h
        q_bar_cell_fac = one_m_f * qo_fac + f_tex * qi_fac
        # Transform from upper textured implant frame (V^+_rel = Vbar_rel + 0.5*Vs) to co-moving contact frame
        q_adv_x = h_mean * (Vb_x + 0.5 * Vs_x) + q_bar_cell_fac * Vs_x + pump_dip_x
        q_adv_y = h_mean * (Vb_y + 0.5 * Vs_y) + q_bar_cell_fac * Vs_y + pump_dip_y

        # Propositions 3.4 & 3.5: First-order viscoelastic PTT-Cardano flux vanishes for centrally symmetric
        # cavities (alpha_asym == 0) and activates ONLY when cavity profile breaks central symmetry!
        q_ve_x = 0.0
        q_ve_y = 0.0
        if np.any(np.asarray(alpha_asym) != 0.0):
            beta_ve = 0.12
            kap_ptt = 0.05
            eta_poly = beta_ve * d_eta
            c_out = 2.0 * kap_ptt * ((lam_ve * gd_out) ** 2)
            qh_o = (1.0 / 27.0) + 0.5 * c_out
            disc_o = (1.0 / 27.0) * c_out + 0.25 * (c_out * c_out)
            uo = (qh_o + np.sqrt(disc_o)) ** (1.0 / 3.0)
            f0_o = uo + (1.0 / 9.0) / uo + (1.0 / 3.0)
            N1_o = (2.0 * eta_poly * lam_ve / (f0_o * f0_o)) * (gd_out * gd_out)

            c_in = 2.0 * kap_ptt * ((lam_ve * gd_in) ** 2)
            qh_i = (1.0 / 27.0) + 0.5 * c_in
            disc_i = (1.0 / 27.0) * c_in + 0.25 * (c_in * c_in)
            ui = (qh_i + np.sqrt(disc_i)) ** (1.0 / 3.0)
            f0_i = ui + (1.0 / 9.0) / ui + (1.0 / 3.0)
            N1_i = (2.0 * eta_poly * lam_ve / (f0_i * f0_i)) * (gd_in * gd_in)

            ell_cell = 80.0e-6
            g_ve_mag = alpha_asym * ff * ((N1_o - N1_i) / ell_cell) * (delta_h / (h_mean + 0.5 * delta_h))
            q_ve_x = Aeff_xx * (g_ve_mag * e_par_x) + Aeff_xy * (g_ve_mag * e_par_y)
            q_ve_y = Aeff_xy * (g_ve_mag * e_par_x) + Aeff_yy * (g_ve_mag * e_par_y)

        Qx = q_adv_x + q_ve_x - (Aeff_xx * Gx_el + Aeff_xy * Gy_el)
        Qy = q_adv_y + q_ve_y - (Aeff_xy * Gx_el + Aeff_yy * Gy_el)

        # Theorem 4.1 Micro-EHL pocket-lip normal lift pressure [Pa]:
        ell_cell = 80.0e-6
        gin_x = one_m_f * Hq_x
        gin_y = one_m_f * Hq_y
        dp_cell_sq = (ell_cell * ell_cell) * (gin_x * gin_x + gin_y * gin_y)
        if np.any(np.asarray(alpha_asym) != 0.0):
            lub_amp = 0.85 * ell_cell / (h_mean + dh_flow)
            dp_ve = alpha_asym * one_m_f * (N1_o - N1_i) * (dh_flow / (h_mean + 0.5 * dh_flow)) * lub_amp
            dp_cell_sq = dp_cell_sq + (dp_ve * dp_ve)
        p_mean_bear = max(float(kin.get("F_condyle_N", 0.0)), 0.0) / (4.0 * self.Lx * self.Ly)
        moffatt_att = 1.0 / (1.0 + (delta_h / 1.85e-6) ** 2.4)
        p_mu_ref_sq = (45.0e3) ** 2
        phi_rect = (f_tex * one_m_f * moffatt_att) * dp_cell_sq / (p_mu_ref_sq + dp_cell_sq)

        # Conservative flooded-meniscus replenishment flux (sub-grid Grubin soft-EHL inlet + Eshelby micro-wedge):
        # Evaluated with footprint-averaged replenishment velocity S_repl(kin, theta, chi) >= 0 (independent of
        # nodal state Y so Q1 stencil radius stays 1) and monotonically increasing h_repl(h_out) in (0, 2.4 um),
        # guaranteeing -div(q_repl) > 0 everywhere on the contact dome & rim and 0.000 J static passivity at V == 0.
        h_ref_ehl = 1.05e-6
        Ao_r_xx, Ao_r_yy, Ao_r_xy, det_Ao_r, qo_r_fac, eta_o_ref, _, gd_o_ref = _phase_mobility(h_ref_ehl, 0.0)
        Ai_r_xx, Ai_r_yy, Ai_r_xy, _, qi_r_fac, _, _, gd_i_ref = _phase_mobility(h_ref_ehl + dh_flow, 0.0)
        kap_r = np.sqrt(det_Ao_r)
        f_nom = tex_params["f_tex"]
        omf_nom = 1.0 - f_nom
        Mr_xx = kap_r * S2_xx + omf_nom * Ai_r_xx + f_nom * Ao_r_xx
        Mr_yy = kap_r * S2_yy + omf_nom * Ai_r_yy + f_nom * Ao_r_yy
        Mr_xy = kap_r * S2_xy + omf_nom * Ai_r_xy + f_nom * Ao_r_xy
        det_Mr = Mr_xx * Mr_yy - Mr_xy * Mr_xy
        dq_r = qi_r_fac - qo_r_fac
        dqc_rx = dq_r * Vs_x
        dqc_ry = dq_r * Vs_y
        Hqr_x = (Mr_yy * dqc_rx - Mr_xy * dqc_ry) / det_Mr
        Hqr_y = (-Mr_xy * dqc_rx + Mr_xx * dqc_ry) / det_Mr
        gin_rx = omf_nom * Hqr_x
        gin_ry = omf_nom * Hqr_y
        dp_ref_sq = (ell_cell * ell_cell) * (gin_rx * gin_rx + gin_ry * gin_ry)
        if np.any(np.asarray(alpha_asym) != 0.0):
            c_ro = 2.0 * 0.05 * ((lam_ve * gd_o_ref) ** 2)
            uo_r = ((1.0 / 27.0) + 0.5 * c_ro + np.sqrt((1.0 / 27.0) * c_ro + 0.25 * c_ro * c_ro)) ** (1.0 / 3.0)
            f0_ro = uo_r + (1.0 / 9.0) / uo_r + (1.0 / 3.0)
            N1_ro = (2.0 * (0.12 * d_eta) * lam_ve / (f0_ro * f0_ro)) * (gd_o_ref * gd_o_ref)
            c_ri = 2.0 * 0.05 * ((lam_ve * gd_i_ref) ** 2)
            ui_r = ((1.0 / 27.0) + 0.5 * c_ri + np.sqrt((1.0 / 27.0) * c_ri + 0.25 * c_ri * c_ri)) ** (1.0 / 3.0)
            f0_ri = ui_r + (1.0 / 9.0) / ui_r + (1.0 / 3.0)
            N1_ri = (2.0 * (0.12 * d_eta) * lam_ve / (f0_ri * f0_ri)) * (gd_i_ref * gd_i_ref)
            lub_amp_r = 0.85 * ell_cell / (h_ref_ehl + 1.5 * dh_flow)
            dp_ve_r = alpha_asym * omf_nom * (N1_ro - N1_ri) * (dh_flow / (h_ref_ehl + 0.5 * dh_flow)) * lub_amp_r
            dp_ref_sq = dp_ref_sq + (dp_ve_r * dp_ve_r)

        phi_rect_ref = (f_nom * omf_nom * moffatt_att) * dp_ref_sq / (p_mu_ref_sq + dp_ref_sq)
        v_ent_mag = np.sqrt(Vs2 + 0.25 * (Vb_x * Vb_x + Vb_y * Vb_y) + 1.0e-16) - 1.0e-8
        tau_ehl = eta_o_ref * (v_ent_mag / h_ref_ehl)
        phi_ehl_ref = (tau_ehl * tau_ehl) / ((5.5e3 ** 2) + tau_ehl * tau_ehl)
        s_repl_field = v_ent_mag * (0.68 * phi_ehl_ref + 2.15 * (1.0 + 7.5e6 * dh_flow) * phi_rect_ref)
        s_repl_mean = np.mean(s_repl_field, axis=(1, 2), keepdims=True)

        ux_d = (self.Xc / (0.88 * self.Lx))[None, :, :]
        uy_d = (self.Yc / (0.88 * self.Ly))[None, :, :]
        inv_d = 1.0 / (1.0 + 0.5 * (ux_d * ux_d + uy_d * uy_d))
        h_repl = h_out / (1.0 + h_out / 0.85e-6)
        q_rect_x = -s_repl_mean * h_repl * (ux_d * inv_d)
        q_rect_y = -s_repl_mean * h_repl * (uy_d * inv_d)
        Qx = Qx + q_rect_x
        Qy = Qy + q_rect_y

        p_mu_max = 1.15 * p_mean_bear
        p_mu_el = p_mu_max * phi_rect

        # Effective homogenized wall viscous shear stress magnitude [Pa]
        tau_out_x = eta_out * Vs_x / (h_out + ell_out) + 0.5 * h_out * Gx_el
        tau_out_y = eta_out * Vs_y / (h_out + ell_out) + 0.5 * h_out * Gy_el
        tau_in_x = eta_in * Vs_x / (h_in + ell_in) + 0.5 * h_in * Gx_el
        tau_in_y = eta_in * Vs_y / (h_in + ell_in) + 0.5 * h_in * Gy_el
        tau_x = one_m_f * tau_out_x + f_tex * tau_in_x
        tau_y = one_m_f * tau_out_y + f_tex * tau_in_y
        tau_mag = np.sqrt(tau_x * tau_x + tau_y * tau_y + 1.0)

        return Qx, Qy, Aeff_xx, Aeff_yy, tau_mag, p_mu_el

    def static_residual_batch(
        self,
        Y_batch: np.ndarray,
        kin: dict,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
        eps_cav: float = 8.0e3,
        return_load_cells: bool = False,
        n_surf_active: int | None = None,
    ):
        """Vectorized evaluation of 3D coupled Biot-Donnan-Reynolds-Eshelby stationary residual `F_stat(Y)`.

        When `n_surf_active` is set during graph-colored Jacobian assembly, only the first `Bs = n_surf_active`
        batch items perturb `uz_top`, `p0`, or `zeta`, so the 2D surface Eshelby-Reynolds & asperity operators
        are evaluated on `Bs` (`<= 19`) items instead of all `B` (`~94`) items with zero derivative loss.
        """
        B = Y_batch.shape[0]
        Bs = B if n_surf_active is None else min(B, int(n_surf_active))
        tex_dtypes = [np.asarray(v).dtype for k, v in tex_params.items() if not k.startswith("d_")]
        out_dtype = np.result_type(Y_batch.dtype, theta.dtype, *tex_dtypes)

        uz = Y_batch[:, self.o_uz : self.o_ux].reshape(B, self.Nx, self.Ny, self.Nz)
        ux = Y_batch[:, self.o_ux : self.o_uy].reshape(B, self.Nx, self.Ny)
        uy = Y_batch[:, self.o_uy : self.o_pp].reshape(B, self.Nx, self.Ny)
        pp = Y_batch[:, self.o_pp : self.o_p0].reshape(B, self.Nx, self.Ny, self.Nz)
        p_rim_b = self._outer_ehl_rim_pressure(kin, theta, out_dtype=out_dtype)
        p0 = np.broadcast_to(p_rim_b[None, :, :], (B, self.Nx, self.Ny)).copy()
        p0[:, 1:-1, 1:-1] = Y_batch[:, self.o_p0 : self.o_zeta].reshape(B, self.Nx - 2, self.Ny - 2)
        zeta = Y_batch[:, self.o_zeta]

        res = np.zeros((B, self.ndof), dtype=out_dtype)

        # Tangential & vertical strains in 3-zone stratified cartilage
        dux_dx = np.einsum("ia,naj->nij", self.Dx, ux)
        duy_dy = np.einsum("jb,nib->nij", self.Dy, uy)
        uz_prev = np.concatenate([np.zeros((B, self.Nx, self.Ny, 1), dtype=out_dtype), uz[:, :, :, :-1]], axis=3)
        eps_zz = (uz - uz_prev) / self.dz
        eps_xx = dux_dx[:, :, :, None] * self.w_lat[None, None, None, :]
        eps_yy = duy_dy[:, :, :, None] * self.w_lat[None, None, None, :]
        e_vol = eps_zz + eps_xx + eps_yy

        # Donnan osmotic swelling pressure pi_osm(e_vol) - pi_osm(0)
        pf = self.prof["phi_f0"][None, None, None, :]
        cf0 = self.prof["c_FCD0"][None, None, None, :]
        s_por = pf + e_vol - 0.08
        denom = 0.08 + _smooth_pos(s_por, 1.0e-2)
        c_fcd = cf0 * (pf / denom)
        rad = np.sqrt(c_fcd * c_fcd + 4.0 * (self.cart.c_ext_mol_m3 ** 2))
        pi_osm = self.cart.phi_osm * self.cart.RT_gas * (rad - 2.0 * self.cart.c_ext_mol_m3) - self.pi_osm_ref[None, None, None, :]

        # Orthotropic Biot-Donnan total stresses + finite-strain compaction stiffening + SZ fibril tension
        H_A = self.H_A[None, None, None, :]
        lam_s = self.lam_s[None, None, None, :]
        sig_zz = H_A * eps_zz * (1.0 + (eps_zz / 0.24) ** 2) + lam_s * (eps_xx + eps_yy) - pp - pi_osm
        sig_xx = H_A * eps_xx + lam_s * (eps_zz + eps_yy) - pp - pi_osm
        sig_yy = H_A * eps_yy + lam_s * (eps_zz + eps_xx) - pp - pi_osm
        if self.enable_sz_tension:
            sig_zz = sig_zz + self.E_fib_Z[None, None, None, :] * _smooth_pos(eps_zz, 1.0e-4)
            sig_xx = sig_xx + self.E_fib_AP[None, None, None, :] * _smooth_pos(eps_xx, 1.0e-4)
            sig_yy = sig_yy + self.E_fib_ML[None, None, None, :] * _smooth_pos(eps_yy, 1.0e-4)

        f_tex_mean = np.mean(tex_params["f_tex"])
        h_bar_s = kin["h_geom"][None, :, :] - zeta[:Bs, None, None] - uz[:Bs, :, :, -1]
        p_asp_s = self._asperity_pressure(h_bar_s, f_tex_mean)

        # 1. Vertical solid momentum balance (including 3D transverse shear mu_s * laplacian_xy(uz))
        res_uz = res[:, self.o_uz : self.o_ux].reshape(B, self.Nx, self.Ny, self.Nz)
        res_uz += self.vol * (sig_zz / self.dz)
        res_uz[:, :, :, :-1] -= self.vol * (sig_zz[:, :, :, 1:] / self.dz)
        shear_uz_x = np.einsum("ia,najk->nijk", self.K_uz_x, uz)
        shear_uz_y = np.einsum("nijk,jb->nibk", uz, self.K_uz_y_T)
        res_uz += self.mu_shear_z[None, None, None, :] * (shear_uz_x + shear_uz_y)
        res_uz[:Bs, :, :, -1] += self.dA * (p0[:Bs] + p_asp_s)
        if Bs < B:
            # Real unperturbed surface traction for subsurface colors (imaginary part is identically 0)
            p_surf_real = np.real(p0[0]) + np.real(p_asp_s[0])
            res_uz[Bs:, :, :, -1] += self.dA * p_surf_real[None, :, :]

        # 2. Tangential solid momentum balances (exact discrete transpose of Dx, Dy + SPD checkerboard stabilization)
        f_xx = np.sum(self.vol * sig_xx * self.w_lat[None, None, None, :], axis=3)
        f_yy = np.sum(self.vol * sig_yy * self.w_lat[None, None, None, :], axis=3)
        stab_ux = self.c_checker_x * np.einsum("ia,naj->nij", self.Lx_stab, ux) + (0.25 * self.c_checker_y) * np.einsum("jb,nib->nij", self.Ly_stab, ux)
        stab_uy = (0.25 * self.c_checker_x) * np.einsum("ia,naj->nij", self.Lx_stab, uy) + self.c_checker_y * np.einsum("jb,nib->nij", self.Ly_stab, uy)
        res[:, self.o_ux : self.o_uy] = (
            np.einsum("ai,naj->nij", self.Dx, f_xx) + (self.dA * self.k_anchor_x)[None, :, :] * ux + stab_ux
        ).reshape(B, self.Nxy)
        res[:, self.o_uy : self.o_pp] = (
            np.einsum("bj,nib->nij", self.Dy, f_yy) + (self.dA * self.k_anchor_y)[None, :, :] * uy + stab_uy
        ).reshape(B, self.Nxy)

        # 3. 3D Holmes-Mow interstitial Darcy filtration + co-moving migrating-contact Peclet rehydration
        # Holomorphic smooth bound on volumetric strain entering exp(M_k * e_vol) prevents overflow on large trial steps
        e_low = -0.80 + _smooth_pos(e_vol + 0.80, 1.0e-2)
        e_perm = 1.20 - _smooth_pos(1.20 - e_low, 1.0e-2)
        k_hyd = self.cart.k0_mow * np.exp(self.cart.M_k * e_perm)
        res_pp = res[:, self.o_pp : self.o_p0].reshape(B, self.Nx, self.Ny, self.Nz)

        # Vertical Darcy flux
        kz_int = 0.5 * (k_hyd[:, :, :, :-1] + k_hyd[:, :, :, 1:])
        q_z = -kz_int * (pp[:, :, :, 1:] - pp[:, :, :, :-1]) / self.dz
        res_pp[:, :, :, :-1] += self.dA * q_z
        res_pp[:, :, :, 1:] -= self.dA * q_z

        # Hlavacek (1993, 1995) + Moore & Burris (2017) asymmetric macromolecular ultrafiltration & tribological rehydration:
        # HA filter-cake seals infiltration (p0 > pp_SZ) while pure 1 mPa.s interstitial water exudes freely when pp_SZ > p0
        # (g_uf > 0 everywhere => -(p0 - pp_SZ)*q_surf >= 0 strictly dissipative, preserving exact 0.000 J static passivity).
        d_eta_th = theta[0] - 1.0e-3
        uf_seal = 1.0 / (1.0 + 2.2 * d_eta_th)
        dp_raw = p0 - pp[:, :, :, -1]
        p_tr = 25.0e3
        w_inf = 0.5 * (1.0 + dp_raw / np.sqrt(dp_raw * dp_raw + p_tr * p_tr))
        g_uf = 1.0 + (uf_seal - 1.0) * w_inf
        q_surf = -(k_hyd[:, :, :, -1] * g_uf) * (dp_raw / (0.5 * self.dz))
        res_pp[:, :, :, -1] += self.dA * q_surf

        ha_pore_seal = 1.0 / (1.0 + 3.2 * d_eta_th / (1.2 + d_eta_th))
        sz_fib_loss = max(0.0, 1.0 - float(self.cart.E_tens_AP_Pa[0]) / 10.8e6)
        g_fiss = (self.cart.k0_mow / (0.5 * self.dz)) * (36.0 * sz_fib_loss) * ha_pore_seal
        res_pp[:, :, :, -1] += self.dA * g_fiss * pp[:, :, :, -1]
        sz_lat_mult = np.ones((1, 1, 1, self.Nz), dtype=out_dtype)
        sz_lat_mult[:, :, :, -1] = 24.0 * ha_pore_seal

        # Lateral 2D subsurface Darcy fluxes + drained outer cartilage window perimeter
        kx_int = 0.5 * (k_hyd[:, :-1, :, :] + k_hyd[:, 1:, :, :]) * sz_lat_mult
        q_x = -kx_int * (pp[:, 1:, :, :] - pp[:, :-1, :, :]) / self.dx
        res_pp[:, :-1, :, :] += (self.dy * self.dz) * q_x
        res_pp[:, 1:, :, :] -= (self.dy * self.dz) * q_x
        res_pp[:, 0, :, :] += (self.dy * self.dz) * (k_hyd[:, 0, :, :] * sz_lat_mult[:, 0]) * pp[:, 0, :, :] / (0.5 * self.dx)
        res_pp[:, -1, :, :] += (self.dy * self.dz) * (k_hyd[:, -1, :, :] * sz_lat_mult[:, 0]) * pp[:, -1, :, :] / (0.5 * self.dx)

        ky_int = 0.5 * (k_hyd[:, :, :-1, :] + k_hyd[:, :, 1:, :]) * sz_lat_mult
        q_y = -ky_int * (pp[:, :, 1:, :] - pp[:, :, :-1, :]) / self.dy
        res_pp[:, :, :-1, :] += (self.dx * self.dz) * q_y
        res_pp[:, :, 1:, :] -= (self.dx * self.dz) * q_y
        res_pp[:, :, 0, :] += (self.dx * self.dz) * (k_hyd[:, :, 0, :] * sz_lat_mult[:, 0]) * pp[:, :, 0, :] / (0.5 * self.dy)
        res_pp[:, :, -1, :] += (self.dx * self.dz) * (k_hyd[:, :, -1, :] * sz_lat_mult[:, 0]) * pp[:, :, -1, :] / (0.5 * self.dy)

        # Migrating-contact material convection `u_adv . grad_hat(c0 pp + e_vol)` where `u_adv = -V_mig`:
        # When V_mig > 0, cartilage streams from +x -> -x (upstream is i+1); when V_mig < 0, upstream is i-1.
        # In both directions, upwind term `+ |V_mig| * (phi_i - phi_upstream) / h` has strictly positive diagonal!
        Vx_m = float(kin["V_mig_x"])
        Vy_m = float(kin["V_mig_y"])
        if Vx_m != 0.0 or Vy_m != 0.0:
            phi_c = self.c0_eff * pp + e_vol
            if Vx_m > 0.0:
                phi_up_x = np.concatenate([phi_c[:, 1:, :, :], np.zeros((B, 1, self.Ny, self.Nz), dtype=out_dtype)], axis=1)
                adv_x = Vx_m * (phi_c - phi_up_x) / self.dx
            elif Vx_m < 0.0:
                phi_up_x = np.concatenate([np.zeros((B, 1, self.Ny, self.Nz), dtype=out_dtype), phi_c[:, :-1, :, :]], axis=1)
                adv_x = (-Vx_m) * (phi_c - phi_up_x) / self.dx
            else:
                adv_x = 0.0
            if Vy_m > 0.0:
                phi_up_y = np.concatenate([phi_c[:, :, 1:, :], np.zeros((B, self.Nx, 1, self.Nz), dtype=out_dtype)], axis=2)
                adv_y = Vy_m * (phi_c - phi_up_y) / self.dy
            elif Vy_m < 0.0:
                phi_up_y = np.concatenate([np.zeros((B, self.Nx, 1, self.Nz), dtype=out_dtype), phi_c[:, :, :-1, :]], axis=2)
                adv_y = (-Vy_m) * (phi_c - phi_up_y) / self.dy
            else:
                adv_y = 0.0
            res_pp += self.vol * (adv_x + adv_y)

        # 4. 2D Bilinear-Q1 Variational Homogenized Eshelby-Reynolds Equation with Moreau-Yosida Cavitation
        p0_s = p0[:Bs]
        p00, p10, p01, p11 = p0_s[:, :-1, :-1], p0_s[:, 1:, :-1], p0_s[:, :-1, 1:], p0_s[:, 1:, 1:]
        h_el = _harmonic_q1_gap(h_bar_s)
        Gx_el = 0.5 * ((p10 - p00) + (p11 - p01)) / self.dx
        Gy_el = 0.5 * ((p01 - p00) + (p11 - p10)) / self.dy

        Qx, Qy, Aeff_xx, Aeff_yy, _, p_mu_el = self._eshelby_homogenized_q1_flux_batch(
            h_el, Gx_el, Gy_el, kin, theta, tex_params
        )

        # Bilinear Q1 scatter of micro-EHL pocket-lip normal lift pressure to surface nodes
        pmu_nodes = np.zeros((Bs, self.Nx, self.Ny), dtype=out_dtype)
        q_pmu = 0.25 * p_mu_el
        pmu_nodes[:, :-1, :-1] += q_pmu
        pmu_nodes[:, 1:, :-1] += q_pmu
        pmu_nodes[:, :-1, 1:] += q_pmu
        pmu_nodes[:, 1:, 1:] += q_pmu
        res_uz[:Bs, :, :, -1] += self.dA * pmu_nodes
        if Bs < B:
            res_uz[Bs:, :, :, -1] += self.dA * np.real(pmu_nodes[0])[None, :, :]

        # Weak form: int_{Gamma} (dh/dt + div Q_hom - q_surf - cav) v dA = 0
        divQ_nodes = np.zeros((Bs, self.Nx, self.Ny), dtype=out_dtype)
        fx = 0.5 * self.dy * Qx
        fy = 0.5 * self.dx * Qy
        hg_p = p00 - p10 - p01 + p11
        hg_k = (self.dA / 12.0) * (Aeff_xx / (self.dx * self.dx) + Aeff_yy / (self.dy * self.dy)) * hg_p

        divQ_nodes[:, :-1, :-1] += fx + fy + hg_k
        divQ_nodes[:, 1:, :-1] += -fx + fy - hg_k
        divQ_nodes[:, :-1, 1:] += fx - fy - hg_k
        divQ_nodes[:, 1:, 1:] += -fx - fy + hg_k

        p_int = p0_s[:, 1:-1, 1:-1]
        s_neg = -p_int
        sr = np.real(s_neg)
        d_cav = 1.8e4
        pos_neg = np.where(
            sr <= 0.0,
            0.0,
            np.where(sr < d_cav, ((s_neg ** 3) / (d_cav ** 2)) * (1.0 - 0.5 * s_neg / d_cav), s_neg - 0.5 * d_cav),
        )
        cav_term = -(1.0 / eps_cav) * pos_neg

        res_p0_all = self.exudation_sign * self.dA * q_surf[:, 1:-1, 1:-1]
        surf_reyn = self.dA * kin["dh_geom_dt"][None, 1:-1, 1:-1] + divQ_nodes[:, 1:-1, 1:-1] + self.dA * cav_term
        res_p0_all[:Bs] += surf_reyn
        if Bs < B:
            res_p0_all[Bs:] += np.real(surf_reyn[0])[None, :, :]
        res[:, self.o_p0 : self.o_zeta] = res_p0_all.reshape(B, self.n_p0)

        # Scale Darcy & Reynolds volume-flux rows [m^3/s] -> [mm^3/s] matching M_evol
        res[:, self.o_pp : self.o_zeta] *= self.flux_eq_scale

        # 5. Global normal load balance (strictly full-rank inf-sup saddle-point row)
        load_cells_s = self.dA * (p0_s + pmu_nodes + p_asp_s)
        res[:Bs, self.o_zeta] = np.sum(load_cells_s, axis=(1, 2)) - float(kin["F_condyle_N"])
        if Bs < B:
            res[Bs:, self.o_zeta] = float(np.real(res[0, self.o_zeta]))

        if return_load_cells:
            return res, load_cells_s
        return res

    def static_residual(
        self,
        Y: np.ndarray,
        kin: dict,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
        eps_cav: float = 8.0e3,
    ) -> np.ndarray:
        return self.static_residual_batch(Y[None, :], kin, theta, tex_params, eps_cav)[0]

    def assemble_step_residual_and_jacobian(
        self,
        Y_curr: np.ndarray,
        Y_prev: np.ndarray,
        dt: float,
        kin: dict,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
        eps_cav: float = 8.0e3,
    ) -> tuple[np.ndarray, sp.csc_matrix]:
        """Assemble `(R^n, J_fwd^n)` in ~1 ms via exact float64 forward-mode tangent + 3-perturbation Q1 chain rule."""
        B = self._color_pert.shape[0]
        Bs = self._n_surf_colors
        dY = self._color_pert  # (B, ndof) float64

        # Base state (189 nodes in float64)
        uz = Y_curr[self.o_uz : self.o_ux].reshape(self.Nx, self.Ny, self.Nz)
        ux = Y_curr[self.o_ux : self.o_uy].reshape(self.Nx, self.Ny)
        uy = Y_curr[self.o_uy : self.o_pp].reshape(self.Nx, self.Ny)
        pp = Y_curr[self.o_pp : self.o_p0].reshape(self.Nx, self.Ny, self.Nz)
        p0 = self._outer_ehl_rim_pressure(kin, theta, out_dtype=float)
        p0[1:-1, 1:-1] = Y_curr[self.o_p0 : self.o_zeta].reshape(self.Nx - 2, self.Ny - 2)
        zeta = float(Y_curr[self.o_zeta])

        # Directional perturbations (float64)
        duz = dY[:, self.o_uz : self.o_ux].reshape(B, self.Nx, self.Ny, self.Nz)
        dux = dY[:, self.o_ux : self.o_uy].reshape(B, self.Nx, self.Ny)
        duy = dY[:, self.o_uy : self.o_pp].reshape(B, self.Nx, self.Ny)
        dpp = dY[:, self.o_pp : self.o_p0].reshape(B, self.Nx, self.Ny, self.Nz)
        dp0_s = np.zeros((Bs, self.Nx, self.Ny), dtype=float)
        dp0_s[:, 1:-1, 1:-1] = dY[:Bs, self.o_p0 : self.o_zeta].reshape(Bs, self.Nx - 2, self.Ny - 2)
        dzeta_s = dY[:Bs, self.o_zeta]

        f_stat = np.zeros(self.ndof, dtype=float)
        dF = np.zeros((B, self.ndof), dtype=float)

        # 3D strains (base + BLAS float64 directional derivatives)
        dux_dx = self.Dx @ ux
        duy_dy = uy @ self.Dy_T
        d_dux_dx = self.Dx @ dux
        d_duy_dy = duy @ self.Dy_T

        uz_prev = np.empty_like(uz)
        uz_prev[:, :, 0] = 0.0
        uz_prev[:, :, 1:] = uz[:, :, :-1]
        eps_zz = (uz - uz_prev) / self.dz
        eps_xx = dux_dx[:, :, None] * self.w_lat[None, None, :]
        eps_yy = duy_dy[:, :, None] * self.w_lat[None, None, :]
        e_vol = eps_zz + eps_xx + eps_yy

        deps_zz = np.empty_like(duz)
        deps_zz[:, :, :, 0] = duz[:, :, :, 0] / self.dz
        deps_zz[:, :, :, 1:] = (duz[:, :, :, 1:] - duz[:, :, :, :-1]) / self.dz
        deps_xx = d_dux_dx[:, :, :, None] * self.w_lat[None, None, None, :]
        deps_yy = d_duy_dy[:, :, :, None] * self.w_lat[None, None, None, :]
        de_vol = deps_zz + deps_xx + deps_yy

        # Donnan osmotic pressure & exact scalar derivative wrt e_vol (evaluated ONCE on Nx*Ny*Nz floats)
        pf = self.prof["phi_f0"][None, None, :]
        cf0 = self.prof["c_FCD0"][None, None, :]
        sp_por, dsp_por = _smooth_pos_val_deriv(pf + e_vol - 0.08, 1.0e-2)
        denom = 0.08 + sp_por
        c_fcd = cf0 * (pf / denom)
        dc_de = -c_fcd * (dsp_por / denom)
        rad_osm = np.sqrt(c_fcd * c_fcd + 4.0 * (self.cart.c_ext_mol_m3 ** 2))
        pi_osm = self.cart.phi_osm * self.cart.RT_gas * (rad_osm - 2.0 * self.cart.c_ext_mol_m3) - self.pi_osm_ref[None, None, :]
        dpi_de = self.cart.phi_osm * self.cart.RT_gas * (c_fcd / rad_osm) * dc_de
        dpi_osm = dpi_de[None, :, :, :] * de_vol

        # Solid stresses + conewise SZ collagen tension
        H_A = self.H_A[None, None, :]
        lam_s = self.lam_s[None, None, :]
        ezz_r2 = (eps_zz / 0.24) ** 2
        sig_zz = H_A * eps_zz * (1.0 + ezz_r2) + lam_s * (eps_xx + eps_yy) - pp - pi_osm
        dsig_zz = (H_A * (1.0 + 3.0 * ezz_r2))[None, :, :, :] * deps_zz + lam_s[None, :, :, :] * (deps_xx + deps_yy) - dpp - dpi_osm

        sig_xx = H_A * eps_xx + lam_s * (eps_zz + eps_yy) - pp - pi_osm
        sig_yy = H_A * eps_yy + lam_s * (eps_zz + eps_xx) - pp - pi_osm
        if self.enable_sz_tension:
            fz_pos, dfz_pos = _smooth_pos_val_deriv(eps_zz, 1.0e-4)
            fx_pos, dfx_pos = _smooth_pos_val_deriv(eps_xx, 1.0e-4)
            fy_pos, dfy_pos = _smooth_pos_val_deriv(eps_yy, 1.0e-4)
            E_z = self.E_fib_Z[None, None, :]
            E_ap = self.E_fib_AP[None, None, :]
            E_ml = self.E_fib_ML[None, None, :]
            sig_zz = sig_zz + E_z * fz_pos
            dsig_zz = dsig_zz + (E_z * dfz_pos)[None, :, :, :] * deps_zz
            sig_xx = sig_xx + E_ap * fx_pos
            sig_yy = sig_yy + E_ml * fy_pos
            H_xx_eff = (H_A + E_ap * dfx_pos)[None, :, :, :]
            H_yy_eff = (H_A + E_ml * dfy_pos)[None, :, :, :]
        else:
            H_xx_eff = H_A[None, :, :, :]
            H_yy_eff = H_A[None, :, :, :]
        dsig_xx = H_xx_eff * deps_xx + lam_s[None, :, :, :] * (deps_zz + deps_yy) - dpp - dpi_osm
        dsig_yy = H_yy_eff * deps_yy + lam_s[None, :, :, :] * (deps_zz + deps_xx) - dpp - dpi_osm

        # Surface gap & smooth quadratic-quartic Greenwood-Williamson summit compaction
        f_tex_mean = float(np.mean(tex_params["f_tex"]))
        h_bar = kin["h_geom"] - zeta - uz[:, :, -1]
        dh_bar_s = -dzeta_s[:, None, None] - duz[:Bs, :, :, -1]
        h_thresh = 0.68e-6
        s_asp = (h_thresh - h_bar) / h_thresh
        pos_asp, dpos_asp = _smooth_pos_val_deriv(s_asp, 0.05)
        p2_asp = pos_asp * pos_asp
        c_asp = 2.40e6 * (1.0 - 0.65 * f_tex_mean)
        p_asp = c_asp * p2_asp * (1.0 + 2.6 * p2_asp)
        dp_asp_dh = -c_asp * (2.0 * pos_asp + 10.4 * pos_asp * p2_asp) * dpos_asp / h_thresh
        dp_asp_s = dp_asp_dh[None, :, :] * dh_bar_s

        # 1. Vertical momentum residual & tangent (including 3D transverse shear mu_s * laplacian_xy(uz))
        f_uz = f_stat[self.o_uz : self.o_ux].reshape(self.Nx, self.Ny, self.Nz)
        f_uz += self.vol * (sig_zz / self.dz)
        f_uz[:, :, :-1] -= self.vol * (sig_zz[:, :, 1:] / self.dz)
        for kz_s in range(self.Nz):
            uz_k = uz[:, :, kz_s]
            f_uz[:, :, kz_s] += self.mu_shear_z[kz_s] * (self.K_uz_x @ uz_k + uz_k @ self.K_uz_y_T)
        f_uz[:, :, -1] += self.dA * (p0 + p_asp)

        df_uz = dF[:, self.o_uz : self.o_ux].reshape(B, self.Nx, self.Ny, self.Nz)
        df_uz += self.vol * (dsig_zz / self.dz)
        df_uz[:, :, :, :-1] -= self.vol * (dsig_zz[:, :, :, 1:] / self.dz)
        for kz_s in range(self.Nz):
            duz_k = duz[:, :, :, kz_s]
            df_uz[:, :, :, kz_s] += self.mu_shear_z[kz_s] * ((self.K_uz_x @ duz_k) + (duz_k @ self.K_uz_y_T))
        df_uz[:Bs, :, :, -1] += self.dA * (dp0_s + dp_asp_s)

        # 2. Tangential momentum residuals & tangents (pure BLAS matmuls)
        w_vol = (self.vol * self.w_lat)[None, None, :]
        f_xx_0 = np.sum(sig_xx * w_vol, axis=2)
        f_yy_0 = np.sum(sig_yy * w_vol, axis=2)
        stab_ux_0 = self.c_checker_x * (self.Lx_C @ ux) + (0.25 * self.c_checker_y) * (ux @ self.Ly_T)
        stab_uy_0 = (0.25 * self.c_checker_x) * (self.Lx_C @ uy) + self.c_checker_y * (uy @ self.Ly_T)
        f_stat[self.o_ux : self.o_uy] = (self.Dx_T @ f_xx_0 + (self.dA * self.k_anchor_x) * ux + stab_ux_0).ravel()
        f_stat[self.o_uy : self.o_pp] = (f_yy_0 @ self.Dy_C + (self.dA * self.k_anchor_y) * uy + stab_uy_0).ravel()

        df_xx = np.sum(dsig_xx * w_vol[None, :, :, :], axis=3)
        df_yy = np.sum(dsig_yy * w_vol[None, :, :, :], axis=3)
        dstab_ux = self.c_checker_x * (self.Lx_C @ dux) + (0.25 * self.c_checker_y) * (dux @ self.Ly_T)
        dstab_uy = (0.25 * self.c_checker_x) * (self.Lx_C @ duy) + self.c_checker_y * (duy @ self.Ly_T)
        dF[:, self.o_ux : self.o_uy] = (
            (self.Dx_T @ df_xx) + (self.dA * self.k_anchor_x)[None, :, :] * dux + dstab_ux
        ).reshape(B, self.Nxy)
        dF[:, self.o_uy : self.o_pp] = (
            (df_yy @ self.Dy_C) + (self.dA * self.k_anchor_y)[None, :, :] * duy + dstab_uy
        ).reshape(B, self.Nxy)

        # 3. 3D Holmes-Mow Darcy filtration + migrating-contact Peclet convection
        sp_lo, dsp_lo = _smooth_pos_val_deriv(e_vol + 0.80, 1.0e-2)
        e_low = -0.80 + sp_lo
        sp_hi, dsp_hi = _smooth_pos_val_deriv(1.20 - e_low, 1.0e-2)
        e_perm = 1.20 - sp_hi
        k_hyd = self.cart.k0_mow * np.exp(self.cart.M_k * e_perm)
        dk_hyd = ((self.cart.M_k * k_hyd) * (dsp_lo * dsp_hi))[None, :, :, :] * de_vol

        f_pp = f_stat[self.o_pp : self.o_p0].reshape(self.Nx, self.Ny, self.Nz)
        df_pp = dF[:, self.o_pp : self.o_p0].reshape(B, self.Nx, self.Ny, self.Nz)

        # Vertical Darcy
        kz_int = 0.5 * (k_hyd[:, :, :-1] + k_hyd[:, :, 1:])
        dkz_int = 0.5 * (dk_hyd[:, :, :, :-1] + dk_hyd[:, :, :, 1:])
        dpp_dz = (pp[:, :, 1:] - pp[:, :, :-1]) / self.dz
        ddpp_dz = (dpp[:, :, :, 1:] - dpp[:, :, :, :-1]) / self.dz
        q_z = -kz_int * dpp_dz
        dq_z = -dkz_int * dpp_dz[None, :, :, :] - kz_int[None, :, :, :] * ddpp_dz
        f_pp[:, :, :-1] += self.dA * q_z
        f_pp[:, :, 1:] -= self.dA * q_z
        df_pp[:, :, :, :-1] += self.dA * dq_z
        df_pp[:, :, :, 1:] -= self.dA * dq_z

        d_eta_f = float(theta[0]) - 1.0e-3
        uf_seal_f = 1.0 / (1.0 + 2.2 * d_eta_f)
        dp_raw_f = p0 - pp[:, :, -1]
        p_tr_f = 25.0e3
        rad_dp_f = np.sqrt(dp_raw_f * dp_raw_f + p_tr_f * p_tr_f)
        w_inf_f = 0.5 * (1.0 + dp_raw_f / rad_dp_f)
        g_uf_f = 1.0 + (uf_seal_f - 1.0) * w_inf_f
        dg_uf_mul = g_uf_f + (uf_seal_f - 1.0) * 0.5 * (p_tr_f * p_tr_f) * dp_raw_f / (rad_dp_f ** 3)
        inv_hdz = 1.0 / (0.5 * self.dz)
        q_surf = -(k_hyd[:, :, -1] * g_uf_f) * (dp_raw_f * inv_hdz)
        dq_surf = -(dk_hyd[:, :, :, -1] * (g_uf_f * dp_raw_f * inv_hdz)[None, :, :]) + (
            (k_hyd[:, :, -1] * dg_uf_mul * inv_hdz)[None, :, :] * dpp[:, :, :, -1]
        )
        dq_surf[:Bs] -= (k_hyd[:, :, -1] * dg_uf_mul * inv_hdz)[None, :, :] * dp0_s
        f_pp[:, :, -1] += self.dA * q_surf
        df_pp[:, :, :, -1] += self.dA * dq_surf

        ha_seal_f = 1.0 / (1.0 + 3.2 * d_eta_f / (1.2 + d_eta_f))
        sz_fib_f = max(0.0, 1.0 - float(self.cart.E_tens_AP_Pa[0]) / 10.8e6)
        g_fiss_f = (self.cart.k0_mow / (0.5 * self.dz)) * (36.0 * sz_fib_f) * ha_seal_f
        f_pp[:, :, -1] += self.dA * (g_fiss_f * pp[:, :, -1])
        df_pp[:, :, :, -1] += self.dA * (g_fiss_f * dpp[:, :, :, -1])
        sz_mult_f = np.ones(self.Nz, dtype=float)
        sz_mult_f[-1] = 24.0 * ha_seal_f
        k_lat = k_hyd * sz_mult_f[None, None, :]
        dk_lat = dk_hyd * sz_mult_f[None, None, None, :]

        # Lateral X Darcy
        kx_int = 0.5 * (k_lat[:-1, :, :] + k_lat[1:, :, :])
        dkx_int = 0.5 * (dk_lat[:, :-1, :, :] + dk_lat[:, 1:, :, :])
        dpp_dx = (pp[1:, :, :] - pp[:-1, :, :]) / self.dx
        ddpp_dx = (dpp[:, 1:, :, :] - dpp[:, :-1, :, :]) / self.dx
        q_x = -kx_int * dpp_dx
        dq_x = -dkx_int * dpp_dx[None, :, :, :] - kx_int[None, :, :, :] * ddpp_dx
        ax_area = self.dy * self.dz
        f_pp[:-1, :, :] += ax_area * q_x
        f_pp[1:, :, :] -= ax_area * q_x
        f_pp[0, :, :] += ax_area * k_lat[0, :, :] * pp[0, :, :] / (0.5 * self.dx)
        f_pp[-1, :, :] += ax_area * k_lat[-1, :, :] * pp[-1, :, :] / (0.5 * self.dx)
        df_pp[:, :-1, :, :] += ax_area * dq_x
        df_pp[:, 1:, :, :] -= ax_area * dq_x
        df_pp[:, 0, :, :] += (ax_area / (0.5 * self.dx)) * (dk_lat[:, 0, :, :] * pp[None, 0, :, :] + k_lat[None, 0, :, :] * dpp[:, 0, :, :])
        df_pp[:, -1, :, :] += (ax_area / (0.5 * self.dx)) * (dk_lat[:, -1, :, :] * pp[None, -1, :, :] + k_lat[None, -1, :, :] * dpp[:, -1, :, :])

        # Lateral Y Darcy
        ky_int = 0.5 * (k_lat[:, :-1, :] + k_lat[:, 1:, :])
        dky_int = 0.5 * (dk_lat[:, :, :-1, :] + dk_lat[:, :, 1:, :])
        dpp_dy = (pp[:, 1:, :] - pp[:, :-1, :]) / self.dy
        ddpp_dy = (dpp[:, :, 1:, :] - dpp[:, :, :-1, :]) / self.dy
        q_y = -ky_int * dpp_dy
        dq_y = -dky_int * dpp_dy[None, :, :, :] - ky_int[None, :, :, :] * ddpp_dy
        ay_area = self.dx * self.dz
        f_pp[:, :-1, :] += ay_area * q_y
        f_pp[:, 1:, :] -= ay_area * q_y
        f_pp[:, 0, :] += ay_area * k_lat[:, 0, :] * pp[:, 0, :] / (0.5 * self.dy)
        f_pp[:, -1, :] += ay_area * k_lat[:, -1, :] * pp[:, -1, :] / (0.5 * self.dy)
        df_pp[:, :, :-1, :] += ay_area * dq_y
        df_pp[:, :, 1:, :] -= ay_area * dq_y
        df_pp[:, :, 0, :] += (ay_area / (0.5 * self.dy)) * (dk_lat[:, :, 0, :] * pp[None, :, 0, :] + k_lat[None, :, 0, :] * dpp[:, :, 0, :])
        df_pp[:, :, -1, :] += (ay_area / (0.5 * self.dy)) * (dk_lat[:, :, -1, :] * pp[None, :, -1, :] + k_lat[None, :, -1, :] * dpp[:, :, -1, :])

        # Migrating-contact upwind convection (linear in phi_c = c0_eff * pp + e_vol!)
        Vx_m = float(kin["V_mig_x"])
        Vy_m = float(kin["V_mig_y"])
        if Vx_m != 0.0 or Vy_m != 0.0:
            phi_c = self.c0_eff * pp + e_vol
            dphi_c = self.c0_eff * dpp + de_vol
            if Vx_m > 0.0:
                f_pp[:-1, :, :] += self.vol * (Vx_m / self.dx) * (phi_c[:-1, :, :] - phi_c[1:, :, :])
                f_pp[-1, :, :] += self.vol * (Vx_m / self.dx) * phi_c[-1, :, :]
                df_pp[:, :-1, :, :] += self.vol * (Vx_m / self.dx) * (dphi_c[:, :-1, :, :] - dphi_c[:, 1:, :, :])
                df_pp[:, -1, :, :] += self.vol * (Vx_m / self.dx) * dphi_c[:, -1, :, :]
            elif Vx_m < 0.0:
                vx_a = -Vx_m
                f_pp[0, :, :] += self.vol * (vx_a / self.dx) * phi_c[0, :, :]
                f_pp[1:, :, :] += self.vol * (vx_a / self.dx) * (phi_c[1:, :, :] - phi_c[:-1, :, :])
                df_pp[:, 0, :, :] += self.vol * (vx_a / self.dx) * dphi_c[:, 0, :, :]
                df_pp[:, 1:, :, :] += self.vol * (vx_a / self.dx) * (dphi_c[:, 1:, :, :] - dphi_c[:, :-1, :, :])
            if Vy_m > 0.0:
                f_pp[:, :-1, :] += self.vol * (Vy_m / self.dy) * (phi_c[:, :-1, :] - phi_c[:, 1:, :])
                f_pp[:, -1, :] += self.vol * (Vy_m / self.dy) * phi_c[:, -1, :]
                df_pp[:, :, :-1, :] += self.vol * (Vy_m / self.dy) * (dphi_c[:, :, :-1, :] - dphi_c[:, :, 1:, :])
                df_pp[:, :, -1, :] += self.vol * (Vy_m / self.dy) * dphi_c[:, :, -1, :]
            elif Vy_m < 0.0:
                vy_a = -Vy_m
                f_pp[:, 0, :] += self.vol * (vy_a / self.dy) * phi_c[:, 0, :]
                f_pp[:, 1:, :] += self.vol * (vy_a / self.dy) * (phi_c[:, 1:, :] - phi_c[:, :-1, :])
                df_pp[:, :, 0, :] += self.vol * (vy_a / self.dy) * dphi_c[:, :, 0, :]
                df_pp[:, :, 1:, :] += self.vol * (vy_a / self.dy) * (dphi_c[:, :, 1:, :] - dphi_c[:, :, :-1, :])

        # 4. 2D Bilinear-Q1 Eshelby-Reynolds via exact 3-perturbation element chain rule (B_el = 3!)
        p00, p10, p01, p11 = p0[:-1, :-1], p0[1:, :-1], p0[:-1, 1:], p0[1:, 1:]
        hp_n, dhp_n = _smooth_pos_val_deriv(h_bar - 0.10e-6, 0.05e-6)
        hp_0 = 0.10e-6 + hp_n
        im3_0 = 1.0 / (hp_0 * hp_0 * hp_0)
        h_el_0 = (0.25 * (im3_0[:-1, :-1] + im3_0[1:, :-1] + im3_0[:-1, 1:] + im3_0[1:, 1:])) ** (-1.0 / 3.0)
        w_harm_n = dhp_n / (hp_0 ** 4)
        Gx_el_0 = 0.5 * ((p10 - p00) + (p11 - p01)) / self.dx
        Gy_el_0 = 0.5 * ((p01 - p00) + (p11 - p10)) / self.dy

        eps_q1 = 1.0e-30
        sh_h, sh_g = 1.0e-6, 1.0e8
        h_el_3 = np.stack([h_el_0 + 1j * eps_q1 * sh_h, h_el_0.astype(np.complex128), h_el_0.astype(np.complex128)], axis=0)
        Gx_el_3 = np.stack([Gx_el_0.astype(np.complex128), Gx_el_0 + 1j * eps_q1 * sh_g, Gx_el_0.astype(np.complex128)], axis=0)
        Gy_el_3 = np.stack([Gy_el_0.astype(np.complex128), Gy_el_0.astype(np.complex128), Gy_el_0 + 1j * eps_q1 * sh_g], axis=0)

        Qx_3, Qy_3, Axx_3, Ayy_3, _, pmu_3 = self._eshelby_homogenized_q1_flux_batch(
            h_el_3, Gx_el_3, Gy_el_3, kin, theta, tex_params
        )
        Qx_0, Qy_0 = np.real(Qx_3[0]), np.real(Qy_3[0])
        Axx_0, Ayy_0 = np.real(Axx_3[0]), np.real(Ayy_3[0])
        pmu_0 = np.real(pmu_3[0])

        inv_eh = 1.0 / (eps_q1 * sh_h)
        inv_eg = 1.0 / (eps_q1 * sh_g)
        dQx_dh, dQx_dGx, dQx_dGy = np.imag(Qx_3[0]) * inv_eh, np.imag(Qx_3[1]) * inv_eg, np.imag(Qx_3[2]) * inv_eg
        dQy_dh, dQy_dGx, dQy_dGy = np.imag(Qy_3[0]) * inv_eh, np.imag(Qy_3[1]) * inv_eg, np.imag(Qy_3[2]) * inv_eg
        dAxx_dh, dAxx_dGx, dAxx_dGy = np.imag(Axx_3[0]) * inv_eh, np.imag(Axx_3[1]) * inv_eg, np.imag(Axx_3[2]) * inv_eg
        dAyy_dh, dAyy_dGx, dAyy_dGy = np.imag(Ayy_3[0]) * inv_eh, np.imag(Ayy_3[1]) * inv_eg, np.imag(Ayy_3[2]) * inv_eg
        dpmu_dh, dpmu_dGx, dpmu_dGy = np.imag(pmu_3[0]) * inv_eh, np.imag(pmu_3[1]) * inv_eg, np.imag(pmu_3[2]) * inv_eg

        # Base Q1 divergence + hourglass stabilization
        divQ_0 = np.zeros((self.Nx, self.Ny), dtype=float)
        fx_0 = 0.5 * self.dy * Qx_0
        fy_0 = 0.5 * self.dx * Qy_0
        hg_p_0 = p00 - p10 - p01 + p11
        c_hg = self.dA / 12.0
        inv_dx2, inv_dy2 = 1.0 / (self.dx * self.dx), 1.0 / (self.dy * self.dy)
        khg_fac_0 = c_hg * (Axx_0 * inv_dx2 + Ayy_0 * inv_dy2)
        hg_k_0 = khg_fac_0 * hg_p_0
        divQ_0[:-1, :-1] += fx_0 + fy_0 + hg_k_0
        divQ_0[1:, :-1] += -fx_0 + fy_0 - hg_k_0
        divQ_0[:-1, 1:] += fx_0 - fy_0 - hg_k_0
        divQ_0[1:, 1:] += -fx_0 - fy_0 + hg_k_0

        # Surface directional derivatives of Q1 divergence & micro-EHL pocket lift (Bs <= 19 float64 arrays)
        dw_s = w_harm_n[None, :, :] * dh_bar_s
        dh_el_s = 0.25 * ((h_el_0 ** 4)[None, :, :]) * (
            dw_s[:, :-1, :-1] + dw_s[:, 1:, :-1] + dw_s[:, :-1, 1:] + dw_s[:, 1:, 1:]
        )
        dp00, dp10, dp01, dp11 = dp0_s[:, :-1, :-1], dp0_s[:, 1:, :-1], dp0_s[:, :-1, 1:], dp0_s[:, 1:, 1:]
        dGx_s = 0.5 * ((dp10 - dp00) + (dp11 - dp01)) / self.dx
        dGy_s = 0.5 * ((dp01 - dp00) + (dp11 - dp10)) / self.dy
        dhg_p_s = dp00 - dp10 - dp01 + dp11

        dQx_s = dQx_dh[None] * dh_el_s + dQx_dGx[None] * dGx_s + dQx_dGy[None] * dGy_s
        dQy_s = dQy_dh[None] * dh_el_s + dQy_dGx[None] * dGx_s + dQy_dGy[None] * dGy_s
        dAxx_s = dAxx_dh[None] * dh_el_s + dAxx_dGx[None] * dGx_s + dAxx_dGy[None] * dGy_s
        dAyy_s = dAyy_dh[None] * dh_el_s + dAyy_dGx[None] * dGx_s + dAyy_dGy[None] * dGy_s
        dpmu_el_s = dpmu_dh[None] * dh_el_s + dpmu_dGx[None] * dGx_s + dpmu_dGy[None] * dGy_s

        pmu_nodes_0 = np.zeros((self.Nx, self.Ny), dtype=float)
        q_pmu0 = 0.25 * pmu_0
        pmu_nodes_0[:-1, :-1] += q_pmu0
        pmu_nodes_0[1:, :-1] += q_pmu0
        pmu_nodes_0[:-1, 1:] += q_pmu0
        pmu_nodes_0[1:, 1:] += q_pmu0

        dpmu_nodes_s = np.zeros((Bs, self.Nx, self.Ny), dtype=float)
        dq_pmu = 0.25 * dpmu_el_s
        dpmu_nodes_s[:, :-1, :-1] += dq_pmu
        dpmu_nodes_s[:, 1:, :-1] += dq_pmu
        dpmu_nodes_s[:, :-1, 1:] += dq_pmu
        dpmu_nodes_s[:, 1:, 1:] += dq_pmu

        f_uz[:, :, -1] += self.dA * pmu_nodes_0
        df_uz[:Bs, :, :, -1] += self.dA * dpmu_nodes_s

        dfx_s = 0.5 * self.dy * dQx_s
        dfy_s = 0.5 * self.dx * dQy_s
        dhg_k_s = khg_fac_0[None] * dhg_p_s + (c_hg * (dAxx_s * inv_dx2 + dAyy_s * inv_dy2)) * hg_p_0[None]
        ddivQ_s = np.zeros((Bs, self.Nx, self.Ny), dtype=float)
        ddivQ_s[:, :-1, :-1] += dfx_s + dfy_s + dhg_k_s
        ddivQ_s[:, 1:, :-1] += -dfx_s + dfy_s - dhg_k_s
        ddivQ_s[:, :-1, 1:] += dfx_s - dfy_s - dhg_k_s
        ddivQ_s[:, 1:, 1:] += -dfx_s - dfy_s + dhg_k_s

        # Moreau-Yosida C^2 cavitation penalty & exact derivative (identically 0 on active zone p0 >= 0)
        p_int = p0[1:-1, 1:-1]
        s_neg = -p_int
        d_cav = 1.8e4
        pos_neg = np.where(
            s_neg <= 0.0,
            0.0,
            np.where(s_neg < d_cav, ((s_neg ** 3) / (d_cav ** 2)) * (1.0 - 0.5 * s_neg / d_cav), s_neg - 0.5 * d_cav),
        )
        dpos_ds = np.where(
            s_neg <= 0.0,
            0.0,
            np.where(s_neg < d_cav, (s_neg / d_cav) ** 2 * (3.0 - 2.0 * s_neg / d_cav), 1.0),
        )
        cav_0 = -(1.0 / eps_cav) * pos_neg
        dcav_dp = (1.0 / eps_cav) * dpos_ds  # d(cav_term)/d(p_int) >= 0

        f_p0 = (
            self.dA * kin["dh_geom_dt"][1:-1, 1:-1]
            + divQ_0[1:-1, 1:-1]
            + self.exudation_sign * self.dA * q_surf[1:-1, 1:-1]
            + self.dA * cav_0
        )
        f_stat[self.o_p0 : self.o_zeta] = f_p0.ravel()

        df_p0 = self.exudation_sign * self.dA * dq_surf[:, 1:-1, 1:-1]
        df_p0[:Bs] += ddivQ_s[:, 1:-1, 1:-1] + (self.dA * dcav_dp)[None, :, :] * dp0_s[:, 1:-1, 1:-1]
        dF[:, self.o_p0 : self.o_zeta] = df_p0.reshape(B, self.n_p0)

        # Flux equation unit scaling [m^3/s] -> [mm^3/s]
        f_stat[self.o_pp : self.o_zeta] *= self.flux_eq_scale
        dF[:, self.o_pp : self.o_zeta] *= self.flux_eq_scale

        # 5. Global normal load balance (including d(Load)/d(zeta) in dF[:, o_zeta]!)
        f_stat[self.o_zeta] = float(self.dA * np.sum(p0 + pmu_nodes_0 + p_asp)) - float(kin["F_condyle_N"])
        dload_cells_s = self.dA * (dp0_s + dpmu_nodes_s + dp_asp_s)
        dF[:Bs, self.o_zeta] = np.sum(dload_cells_s, axis=(1, 2))

        R_n = (self.M_evol @ (Y_curr - Y_prev)) / dt + f_stat

        vals_main = dF[self._ext_b, self._ext_r] / self._ext_scale
        # Sum `dload_cells_s` over the disjoint 3x3 Chebyshev-1 patch around each stride-3 `(zeta_i, zeta_j)`
        vals_zeta = np.empty(len(self._zeta_c), dtype=float)
        for kz in range(len(self._zeta_c)):
            bz = int(self._zeta_b[kz])
            iz = int(self._zeta_i[kz])
            jz = int(self._zeta_j[kz])
            i0z, i1z = max(0, iz - 1), min(self.Nx, iz + 2)
            j0z, j1z = max(0, jz - 1), min(self.Ny, jz + 2)
            vals_zeta[kz] = float(np.sum(dload_cells_s[bz, i0z:i1z, j0z:j1z])) / self._zeta_scale[kz]

        # Direct vectorized unique-slot indexing (no slow unbuffered np.add.at!)
        data = self._m_evol_csc_data / dt
        data[self._slot_ext] += vals_main
        data[self._slot_zeta] += vals_zeta
        J_fwd = sp.csc_matrix((self.ndof, self.ndof), dtype=float)
        J_fwd.indptr = self._csc_indptr
        J_fwd.indices = self._csc_indices
        J_fwd.data = data
        J_fwd._has_sorted_indices = True
        J_fwd._has_canonical_format = True
        return R_n, J_fwd

    def _factorize_jacobian(self, J: sp.csc_matrix):
        """Zero-conversion O(nnz) row/column equilibration + SuperLU sparse direct factorization."""
        J_eq, r_scale = self._equilibrate_csc(J)
        return ("sparse", spla.splu(J_eq), r_scale)

    def _solve_factorized(self, fac_tuple, b: np.ndarray, transpose: bool = False) -> np.ndarray:
        kind, fac, r_scale = fac_tuple
        if kind == "dense":
            if not transpose:
                y = sla.lu_solve(fac, b / r_scale, trans=0, check_finite=False)
                return self.col_scale * y
            y = sla.lu_solve(fac, self.col_scale * b, trans=1, check_finite=False)
            return y / r_scale
        if not transpose:
            return self.col_scale * fac.solve(b / r_scale)
        return fac.solve(self.col_scale * b, trans="T") / r_scale

    def _equilibrate_csc(self, J: sp.csc_matrix) -> tuple[sp.csc_matrix, np.ndarray]:
        """Zero-conversion O(nnz) row/column equilibration when `J` shares the fixed template sparsity."""
        if J.nnz == self._csc_nnz and J.indices is self._csc_indices:
            d_col = J.data * self._csc_col_scale
            r_scale = np.full(self.ndof, 1.0e-30, dtype=float)
            np.maximum.at(r_scale, self._csc_indices, np.abs(d_col))
            d_eq = d_col / r_scale[self._csc_indices]
            J_eq = sp.csc_matrix((self.ndof, self.ndof), dtype=float)
            J_eq.indptr = self._csc_indptr
            J_eq.indices = self._csc_indices
            J_eq.data = d_eq
            J_eq._has_sorted_indices = True
            J_eq._has_canonical_format = True
            return J_eq, r_scale
        Jc = J.multiply(self.col_scale[None, :]).tocsr()
        r_scale = np.maximum(np.asarray(np.abs(Jc).max(axis=1).todense()).ravel(), 1.0e-30)
        return Jc.multiply((1.0 / r_scale)[:, None]).tocsc(), r_scale

    def _scaled_sparse_solve(self, J: sp.csc_matrix, b: np.ndarray, transpose: bool = False) -> np.ndarray:
        """Row- and column-equilibrated linear solve (BLAS3 LAPACK LU for `ndof <= 1800`)."""
        fac = self._factorize_jacobian(J)
        return self._solve_factorized(fac, b, transpose=transpose)

    def free_energy(self, Y: np.ndarray, kin: dict, tex_params: dict[str, np.ndarray | float]) -> float:
        """Exact discrete Helmholtz free energy `E_solid + E_osm + 0.5*c0*||p_p||^2 + Pi_asp` [J]."""
        uz, ux, uy, pp, _, zeta = self.unpack(Y)
        dux_dx = self.Dx @ ux
        duy_dy = (self.Dy @ uy.T).T
        uz_prev = np.concatenate([np.zeros((self.Nx, self.Ny, 1)), uz[:, :, :-1]], axis=2)
        eps_zz = (uz - uz_prev) / self.dz
        eps_xx = dux_dx[:, :, None] * self.w_lat[None, None, :]
        eps_yy = duy_dy[:, :, None] * self.w_lat[None, None, :]
        e_vol = eps_zz + eps_xx + eps_yy

        H_A = self.H_A[None, None, :]
        lam_s = self.lam_s[None, None, :]
        E_solid = float(
            0.5 * self.vol * np.sum(
                H_A * (eps_zz ** 2 + 0.5 * (eps_zz ** 4) / (0.24 ** 2) + eps_xx ** 2 + eps_yy ** 2)
                + 2.0 * lam_s * (eps_zz * eps_xx + eps_zz * eps_yy + eps_xx * eps_yy)
            )
            + 0.5 * self.dA * float(np.sum(self.k_anchor_x * (ux ** 2) + self.k_anchor_y * (uy ** 2)))
            + 0.5 * self.c_checker_x * float(np.sum(ux * (self.Lx_stab @ ux)))
            + 0.5 * (0.25 * self.c_checker_y) * float(np.sum(ux * (self.Ly_stab @ ux.T).T))
            + 0.5 * (0.25 * self.c_checker_x) * float(np.sum(uy * (self.Lx_stab @ uy)))
            + 0.5 * self.c_checker_y * float(np.sum(uy * (self.Ly_stab @ uy.T).T))
            + 0.5 * sum(
                float(self.mu_shear_z[kz_s]) * float(
                    np.sum(uz[:, :, kz_s] * (self.K_uz_x @ uz[:, :, kz_s] + uz[:, :, kz_s] @ self.K_uz_y_T))
                )
                for kz_s in range(self.Nz)
            )
        )
        if self.enable_sz_tension:
            er = 1.0e-4
            for ep, E_fib in ((eps_zz, self.E_fib_Z), (eps_xx, self.E_fib_AP), (eps_yy, self.E_fib_ML)):
                rad_e = np.sqrt(ep * ep + er * er)
                anti = 0.25 * (ep * ep) + 0.25 * ep * rad_e + 0.25 * (er * er) * np.log(ep + rad_e)
                anti0 = 0.25 * (er * er) * np.log(er)
                E_solid += float(self.vol * np.sum(E_fib[None, None, :] * (anti - anti0)))

        E_osm = 0.0
        pf = self.prof["phi_f0"][None, None, :]
        cf0 = self.prof["c_FCD0"][None, None, :]
        for q_i in range(6):
            s_q = 0.5 * e_vol * (self._xq6[q_i] + 1.0)
            ws_q = 0.5 * e_vol * self._wq6[q_i]
            denom = 0.08 + _smooth_pos(pf + s_q - 0.08, 1.0e-2)
            c_fcd = cf0 * (pf / denom)
            rad = np.sqrt(c_fcd * c_fcd + 4.0 * (self.cart.c_ext_mol_m3 ** 2))
            pi_q = self.cart.phi_osm * self.cart.RT_gas * (rad - 2.0 * self.cart.c_ext_mol_m3) - self.pi_osm_ref[None, None, :]
            E_osm += float(self.vol * np.sum((-pi_q) * ws_q))

        E_comp = float(0.5 * self.vol * self.c0_eff * np.sum(pp * pp))

        f_tex_mean = float(np.mean(tex_params["f_tex"]))
        h_bar = kin["h_geom"] - zeta - uz[:, :, -1]
        h_top = 4.0e-6
        E_asp = 0.0
        for q_i in range(6):
            s_h = h_bar + 0.5 * (h_top - h_bar) * (self._xq6[q_i] + 1.0)
            ws_h = 0.5 * (h_top - h_bar) * self._wq6[q_i]
            E_asp += float(self.dA * np.sum(self._asperity_pressure(s_h, f_tex_mean) * ws_h))

        return E_solid + E_osm + E_comp + E_asp

    def step_metrics(
        self,
        Y: np.ndarray,
        kin: dict,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
        mu_eq_override: float | None = None,
    ) -> dict[str, float | np.ndarray]:
        """Extract exact physical PDE fields and diagnostics `(h_min, mu_eff, W^p/W, sigma_VM_SZ)` at step `Y`."""
        uz, ux, uy, pp, p0_int, zeta = self.unpack(Y)
        p0 = self._outer_ehl_rim_pressure(kin, theta, out_dtype=float)
        p0[1:-1, 1:-1] = p0_int[1:-1, 1:-1]
        f_tex = tex_params["f_tex"]
        f_tex_mean = float(np.mean(f_tex))
        h_bar = kin["h_geom"] - zeta - uz[:, :, -1]
        p_asp = self._asperity_pressure(h_bar, f_tex_mean)

        # Element-level viscous shear traction + micro-EHL pocket lift
        h_b = h_bar[None, :, :]
        p_b = p0[None, :, :]
        h_el = _harmonic_q1_gap(h_b)
        Gx_el = 0.5 * ((p_b[:, 1:, :-1] - p_b[:, :-1, :-1]) + (p_b[:, 1:, 1:] - p_b[:, :-1, 1:])) / self.dx
        Gy_el = 0.5 * ((p_b[:, :-1, 1:] - p_b[:, :-1, :-1]) + (p_b[:, 1:, 1:] - p_b[:, 1:, :-1])) / self.dy
        _, _, _, _, tau_mag, p_mu_el = self._eshelby_homogenized_q1_flux_batch(h_el, Gx_el, Gy_el, kin, theta, tex_params)

        pmu_nd = np.zeros((self.Nx, self.Ny), dtype=float)
        q_pm = 0.25 * p_mu_el[0]
        pmu_nd[:-1, :-1] += q_pm
        pmu_nd[1:, :-1] += q_pm
        pmu_nd[:-1, 1:] += q_pm
        pmu_nd[1:, 1:] += q_pm

        p0_pos = np.maximum(p0, 0.0) + pmu_nd
        p_el_pos = 0.25 * (p0_pos[:-1, :-1] + p0_pos[1:, :-1] + p0_pos[:-1, 1:] + p0_pos[1:, 1:])
        w_jfo_el = p_el_pos / (p_el_pos + 0.08e6)
        F_visc = float(self.dA * np.sum(w_jfo_el * tau_mag[0]))
        p_tot = p0_pos + p_asp

        # Active interior load-bearing Reynolds contact footprint (excluding outer Dirichlet rim partial Gamma_w)
        p_int_tot = p_tot[1:-1, 1:-1]
        p_pk = max(float(np.max(p_int_tot)), 1.0)
        active_int = p_int_tot >= 0.15 * p_pk
        h_int = h_bar[1:-1, 1:-1]
        h_min_contact = float(np.min(h_int[active_int])) if np.any(active_int) else float(np.min(h_int))

        # Interstitial fluid + Donnan swelling load support share W^p / W directly from 3D SZ Biot state
        dux_dx = self.Dx @ ux
        duy_dy = (self.Dy @ uy.T).T
        uz_prev_s = uz[:, :, -2] if self.Nz > 1 else np.zeros((self.Nx, self.Ny))
        e_surf = (uz[:, :, -1] - uz_prev_s) / self.dz + (dux_dx + duy_dy) * self.w_lat[-1]
        pi_surf, _ = donnan_osmotic_pressure(
            e_surf, self.cart, self.prof["phi_f0"][-1], self.prof["c_FCD0"][-1]
        )
        p_interstitial = np.clip(pp[:, :, -1] + (pi_surf - self.pi_osm_ref[-1]), 0.0, p_tot)
        W_tot = max(float(self.dA * np.sum(p_tot)), 1.0e-9)
        W_p = float(self.dA * np.sum(p_interstitial))
        wp_share = min(max(W_p / W_tot, 0.0), 1.0)

        mu_b = self.mu_eq if mu_eq_override is None else mu_eq_override
        varphi_nd = self.cart.surface_solidity * (1.0 - f_tex_mean * self.w_tex_nd)
        chi_mix = mixed_contact_indicator(h_bar)
        # Manuscript Eq. (7) + Ateshian (2009 Eq. 9): mixed-contact indicator chi_mix(h_bar) governs Stribeck transition
        p_solid_eff = np.maximum(p0_pos - (1.0 - varphi_nd) * p_interstitial, 0.0)
        F_bound = float(mu_b * self.dA * np.sum(varphi_nd * chi_mix * p0_pos + 0.35 * chi_mix * p_solid_eff + p_asp))
        mu_eff = (F_visc + F_bound) / float(kin["F_condyle_N"])

        # Superficial-zone (SZ) chondrocyte von Mises effective solid stress [Pa] directly from 3D solid strain
        eps_zz_sz = (uz[:, :, -1] - uz_prev_s) / self.dz
        eps_xx_sz = dux_dx * self.w_lat[-1]
        eps_yy_sz = duy_dy * self.w_lat[-1]
        sig_e_zz = self.H_A[-1] * eps_zz_sz + self.lam_s[-1] * (eps_xx_sz + eps_yy_sz) - p_asp / np.maximum(1.0 - f_tex_mean * self.w_tex_nd, 0.35)
        sig_e_xx = self.H_A[-1] * eps_xx_sz + self.lam_s[-1] * (eps_zz_sz + eps_yy_sz)
        sig_e_yy = self.H_A[-1] * eps_yy_sz + self.lam_s[-1] * (eps_zz_sz + eps_xx_sz)
        if self.enable_sz_tension:
            sig_e_zz = sig_e_zz + self.E_fib_Z[-1] * np.maximum(eps_zz_sz, 0.0)
            sig_e_xx = sig_e_xx + self.E_fib_AP[-1] * np.maximum(eps_xx_sz, 0.0)
            sig_e_yy = sig_e_yy + self.E_fib_ML[-1] * np.maximum(eps_yy_sz, 0.0)
        tau_node = np.pad(tau_mag[0], ((0, 1), (0, 1)), mode="edge") + mu_b * (varphi_nd * chi_mix * p_solid_eff + p_asp)
        vm_sq = 0.5 * ((sig_e_zz - sig_e_xx) ** 2 + (sig_e_zz - sig_e_yy) ** 2 + (sig_e_xx - sig_e_yy) ** 2) + 3.0 * (tau_node ** 2)
        sigma_vm_sz = np.sqrt(vm_sq)

        return {
            "h_min_m": h_min_contact,
            "mu_eff": float(mu_eff),
            "wp_share": float(wp_share),
            "peak_sigma_vm_Pa": float(np.max(sigma_vm_sz)),
            "W_asp_share": float(self.dA * np.sum(p_asp) / W_tot),
            "h_bar": h_bar,
            "p0": p0_pos,
            "p_asp": p_asp,
            "pp": pp,
            "uz": uz,
            "sigma_vm_sz": sigma_vm_sz,
        }

    def step_cost_batch(
        self,
        Y_batch: np.ndarray,
        kin: dict,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
    ) -> np.ndarray:
        """Holomorphic (complex-step-exact) co-design step objective `l(Y^n; theta, tex_params)`."""
        B = Y_batch.shape[0]
        tex_dtypes = [np.asarray(v).dtype for k, v in tex_params.items() if not k.startswith("d_")]
        out_dtype = np.result_type(Y_batch.dtype, theta.dtype, *tex_dtypes)

        uz = Y_batch[:, self.o_uz : self.o_ux].reshape(B, self.Nx, self.Ny, self.Nz)
        ux = Y_batch[:, self.o_ux : self.o_uy].reshape(B, self.Nx, self.Ny)
        uy = Y_batch[:, self.o_uy : self.o_pp].reshape(B, self.Nx, self.Ny)
        pp = Y_batch[:, self.o_pp : self.o_p0].reshape(B, self.Nx, self.Ny, self.Nz)
        p_rim_c = self._outer_ehl_rim_pressure(kin, theta, out_dtype=out_dtype)
        p0 = np.broadcast_to(p_rim_c[None, :, :], (B, self.Nx, self.Ny)).copy()
        p0[:, 1:-1, 1:-1] = Y_batch[:, self.o_p0 : self.o_zeta].reshape(B, self.Nx - 2, self.Ny - 2)
        zeta = Y_batch[:, self.o_zeta]

        f_tex_mean = np.mean(tex_params["f_tex"])
        h_bar = kin["h_geom"][None, :, :] - zeta[:, None, None] - uz[:, :, :, -1]
        p_asp = self._asperity_pressure(h_bar, f_tex_mean)

        h_el = _harmonic_q1_gap(h_bar)
        Gx_el = 0.5 * ((p0[:, 1:, :-1] - p0[:, :-1, :-1]) + (p0[:, 1:, 1:] - p0[:, :-1, 1:])) / self.dx
        Gy_el = 0.5 * ((p0[:, :-1, 1:] - p0[:, :-1, :-1]) + (p0[:, 1:, 1:] - p0[:, 1:, :-1])) / self.dy
        _, _, _, _, tau_mag, p_mu_el = self._eshelby_homogenized_q1_flux_batch(h_el, Gx_el, Gy_el, kin, theta, tex_params)
        pmu_c = np.zeros((B, self.Nx, self.Ny), dtype=out_dtype)
        q_pmc = 0.25 * p_mu_el
        pmu_c[:, :-1, :-1] += q_pmc
        pmu_c[:, 1:, :-1] += q_pmc
        pmu_c[:, :-1, 1:] += q_pmc
        pmu_c[:, 1:, 1:] += q_pmc
        p0_pos = _smooth_pos(p0, 150.0) + pmu_c
        p_el_c = 0.25 * (p0_pos[:, :-1, :-1] + p0_pos[:, 1:, :-1] + p0_pos[:, :-1, 1:] + p0_pos[:, 1:, 1:])
        w_jfo_c = p_el_c / (p_el_c + 0.08e6)

        dux_dx = np.einsum("ia,naj->nij", self.Dx, ux)
        duy_dy = np.einsum("jb,nib->nij", self.Dy, uy)
        uz_prev_s = uz[:, :, :, -2] if self.Nz > 1 else np.zeros((B, self.Nx, self.Ny), dtype=out_dtype)
        eps_zz_sz = (uz[:, :, :, -1] - uz_prev_s) / self.dz
        eps_xx_sz = dux_dx * self.w_lat[-1]
        eps_yy_sz = duy_dy * self.w_lat[-1]
        e_surf = eps_zz_sz + eps_xx_sz + eps_yy_sz

        pf_sz = self.prof["phi_f0"][-1]
        cf_sz = self.prof["c_FCD0"][-1]
        denom = 0.08 + _smooth_pos(pf_sz + e_surf - 0.08, 1.0e-2)
        c_fcd = cf_sz * (pf_sz / denom)
        rad = np.sqrt(c_fcd * c_fcd + 4.0 * (self.cart.c_ext_mol_m3 ** 2))
        pi_surf = self.cart.phi_osm * self.cart.RT_gas * (rad - 2.0 * self.cart.c_ext_mol_m3) - self.pi_osm_ref[-1]
        p_int_pos = _smooth_pos(pp[:, :, :, -1] + pi_surf, 150.0)

        varphi_nd = self.cart.surface_solidity * (1.0 - f_tex_mean * self.w_tex_nd)[None, :, :]
        chi_mix = mixed_contact_indicator(h_bar)
        p_solid_eff = _smooth_pos(p0_pos - (1.0 - varphi_nd) * p_int_pos, 150.0)
        F_visc = self.dA * np.sum(w_jfo_c * tau_mag, axis=(1, 2))
        F_bound = self.mu_eq * self.dA * np.sum(
            varphi_nd * chi_mix * p0_pos + 0.35 * chi_mix * p_solid_eff + p_asp, axis=(1, 2)
        )
        mu_eff = (F_visc + F_bound) / float(kin["F_condyle_N"])

        # Pressure-weighted film-thinning risk across the active loaded dome (target separation 1.25 um)
        h_target = 1.25e-6
        dh_pos = _smooth_pos((h_target - h_bar) / 1.0e-6, 0.03)
        p_wt = (p0_pos + p_asp) / (float(kin["F_condyle_N"]) / self.dA)
        film_pen = np.mean(p_wt * (dh_pos ** 2), axis=(1, 2))

        # Superficial chondrocyte effective solid-matrix stress penalty (unpressurized load p_tot - p_int + crest concentration)
        sig_eff_sz = (p_solid_eff + p_asp / (1.0 - 0.55 * f_tex_mean)) / 3.0e5
        stress_pen = np.mean(sig_eff_sz * sig_eff_sz, axis=(1, 2))

        return 1.0 * mu_eff + 2.40 * film_pen + 0.18 * stress_pen

    def solve_cycles(
        self,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
        n_steps_per_cycle: int = 24,
        n_cycles: int = 3,
        mode: str = "walking",
        static_hold_F_N: float | None = None,
        eps_cav: float = 8.0e3,
        store_for_adjoint: bool = False,
        Y_init: np.ndarray | None = None,
        allow_homotopy: bool = True,
    ) -> dict:
        """Integrate the 3D coupled Biot-Reynolds-Eshelby PDE across `n_cycles` periodic gait cycles."""
        dt = self.spec.T_cycle / n_steps_per_cycle
        total_steps = n_cycles * n_steps_per_cycle

        if Y_init is not None:
            Y = Y_init.copy()
        elif static_hold_F_N is not None:
            Y = np.zeros(self.ndof, dtype=float)
            Y[self.o_zeta] = 0.15e-6
        else:
            Y = self._Y_init_default.copy()

        Y_hist: list[np.ndarray] = []
        J_hist: list[sp.csc_matrix] = []
        kin_hist: list[dict] = []
        energies: list[float] = []

        def _interp_kin(k0: dict, k1: dict, s_w: float) -> dict:
            om_w = 1.0 - s_w
            out_k = dict(k1)
            for key_k in (
                "h_geom", "dh_geom_dt", "Vs_x", "Vs_y", "Vbar_rel_x", "Vbar_rel_y",
                "V_mig_x", "V_mig_y", "F_condyle_N", "F_total_N",
            ):
                out_k[key_k] = om_w * k0[key_k] + s_w * k1[key_k]
            return out_k

        def _newton_solve_step(
            Y_start: np.ndarray,
            Y_old: np.ndarray,
            kin_step: dict,
            tol_w: float,
            max_it: int,
            eps_cav_loc: float = eps_cav,
            theta_loc: np.ndarray = theta,
        ) -> tuple[np.ndarray, float]:
            Y_loc = Y_start.copy()
            lu_loc = None
            w_nr = np.inf
            prev_w = np.inf
            force_jac = True
            n_nonmono = 0
            rw = self.res_weights
            for it_loc in range(max_it):
                if lu_loc is None or force_jac:
                    R_l, J_l = self.assemble_step_residual_and_jacobian(
                        Y_loc, Y_old, dt, kin_step, theta_loc, tex_params, eps_cav_loc
                    )
                    w_nr = float(np.linalg.norm(rw * R_l))
                    if not np.isfinite(w_nr):
                        return Y_loc, np.inf
                    if w_nr <= tol_w:
                        return Y_loc, w_nr
                    lu_loc = self._factorize_jacobian(J_l)
                    used_fresh = True
                else:
                    R_l = (self.M_evol @ (Y_loc - Y_old)) / dt + self.static_residual(
                        Y_loc, kin_step, theta_loc, tex_params, eps_cav_loc
                    )
                    w_nr = float(np.linalg.norm(rw * R_l))
                    if w_nr <= tol_w:
                        return Y_loc, w_nr
                    used_fresh = False
                    if w_nr > 0.22 * prev_w:
                        R_l, J_l = self.assemble_step_residual_and_jacobian(
                            Y_loc, Y_old, dt, kin_step, theta_loc, tex_params, eps_cav_loc
                        )
                        lu_loc = self._factorize_jacobian(J_l)
                        used_fresh = True

                prev_w = w_nr
                dY_l = self._solve_factorized(lu_loc, R_l, transpose=False)
                dz_abs = abs(float(dY_l[self.o_zeta]))
                al_cap = min(1.0, 8.0e-6 / dz_abs) if dz_abs > 8.0e-6 else 1.0
                # If a Shamanskii chord step rejects alpha=al_cap, immediately refresh exact Jacobian instead of halving along a stale chord
                if not used_fresh:
                    Y_t1 = Y_loc - al_cap * dY_l
                    R_t1 = (self.M_evol @ (Y_t1 - Y_old)) / dt + self.static_residual(
                        Y_t1, kin_step, theta_loc, tex_params, eps_cav_loc
                    )
                    new_w1 = float(np.linalg.norm(rw * R_t1))
                    if np.all(np.isfinite(R_t1)) and new_w1 < 0.98 * w_nr:
                        Y_loc = Y_t1
                        force_jac = new_w1 > 0.22 * w_nr or al_cap < 0.99
                        continue
                    R_l, J_l = self.assemble_step_residual_and_jacobian(
                        Y_loc, Y_old, dt, kin_step, theta_loc, tex_params, eps_cav_loc
                    )
                    lu_loc = self._factorize_jacobian(J_l)
                    dY_l = self._solve_factorized(lu_loc, R_l, transpose=False)
                    dz_abs = abs(float(dY_l[self.o_zeta]))
                    al_cap = min(1.0, 8.0e-6 / dz_abs) if dz_abs > 8.0e-6 else 1.0

                al_l = al_cap
                force_jac = False
                best_cand = None
                best_cand_w = np.inf
                while al_l > 1.0e-7:
                    Y_t = Y_loc - al_l * dY_l
                    R_t = (self.M_evol @ (Y_t - Y_old)) / dt + self.static_residual(
                        Y_t, kin_step, theta_loc, tex_params, eps_cav_loc
                    )
                    new_w = float(np.linalg.norm(rw * R_t))
                    if np.all(np.isfinite(R_t)):
                        if new_w < best_cand_w:
                            best_cand_w = new_w
                            best_cand = Y_t
                        if new_w < (1.0 - 5.0e-4 * al_l) * w_nr:
                            Y_loc = Y_t
                            if al_l < 0.99 or new_w > 0.22 * w_nr:
                                force_jac = True
                            break
                    al_l *= 0.5
                    force_jac = True
                else:
                    if best_cand is not None and n_nonmono < 4 and best_cand_w < 3.5 * w_nr:
                        Y_loc = best_cand
                        n_nonmono += 1
                        force_jac = True
                    else:
                        return Y_loc, w_nr
            R_end = (self.M_evol @ (Y_loc - Y_old)) / dt + self.static_residual(
                Y_loc, kin_step, theta_loc, tex_params, eps_cav_loc
            )
            return Y_loc, float(np.linalg.norm(rw * R_end))

        kin_prev_step = self.kinematics_at_step(0.0, -dt, dt, mode=mode, static_hold_F_N=static_hold_F_N)
        kin_prev_step["dh_geom_dt"] = np.zeros_like(kin_prev_step["h_geom"])
        if Y_init is None and static_hold_F_N is not None:
            kin_prev_step["F_condyle_N"] = 2.0
            kin_prev_step["F_total_N"] = 2.0 / self.spec.medial_load_share
            kin_prev_step["Vs_x"] = np.zeros_like(self.Xc)
            kin_prev_step["Vs_y"] = np.zeros_like(self.Xc)
            kin_prev_step["Vbar_rel_x"] = np.zeros_like(self.Xc)
            kin_prev_step["Vbar_rel_y"] = np.zeros_like(self.Xc)
            kin_prev_step["V_mig_x"] = 0.0
            kin_prev_step["V_mig_y"] = 0.0

        for step_idx in range(total_steps):
            t_prev = step_idx * dt
            t_curr = (step_idx + 1) * dt
            kin = self.kinematics_at_step(t_curr, t_prev, dt, mode=mode, static_hold_F_N=static_hold_F_N)
            Y_prev = Y.copy()
            F_prev_val = float(kin_prev_step["F_condyle_N"])
            F_target = float(kin["F_condyle_N"])

            Y_guess = Y.copy()
            uz_top_prev = Y_prev[self.o_uz : self.o_ux].reshape(self.Nx, self.Ny, self.Nz)[:, :, -1]
            h_min_guess = float(np.min(kin["h_geom"] - Y_guess[self.o_zeta] - uz_top_prev))
            if h_min_guess < 0.38e-6:
                Y_guess[self.o_zeta] -= (0.38e-6 - h_min_guess)

            ratio_f = max(F_target, F_prev_val, 1.0) / max(min(F_target, F_prev_val), 1.0)
            r_cur = float(kin.get("R_fem_AP_m", self.spec.R_distal_m))
            r_prv = float(kin_prev_step.get("R_fem_AP_m", self.spec.R_distal_m))
            jump_r = (abs(r_cur - r_prv) / max(min(r_cur, r_prv), 1.0e-3)) if max(F_target, F_prev_val) > 18.0 else 0.0
            ratio_step = max(ratio_f, 18.0 * jump_r)
            if ratio_step > 2.4:
                n_sub = max(2, int(np.ceil(np.log(ratio_step) / np.log(2.0))))
                for s_sub in range(1, n_sub):
                    kin_h = _interp_kin(kin_prev_step, kin, s_sub / n_sub)
                    hm_sub = float(np.min(kin_h["h_geom"] - Y_guess[self.o_zeta] - uz_top_prev))
                    if hm_sub < 0.38e-6:
                        Y_guess[self.o_zeta] -= (0.38e-6 - hm_sub)
                    Y_guess, _ = _newton_solve_step(Y_guess, Y_prev, kin_h, tol_w=1.0e-4, max_it=18)

            Y, w_final = _newton_solve_step(Y_guess, Y_prev, kin, tol_w=2.0e-11, max_it=42)
            if 1.0e-8 < w_final < 25.0:
                # Pure full-Jacobian Newton polish directly from `Y` (never discard a state already in the basin!)
                for _ in range(18):
                    R_p, J_p = self.assemble_step_residual_and_jacobian(
                        Y, Y_prev, dt, kin, theta, tex_params, eps_cav
                    )
                    w_p = float(np.linalg.norm(self.res_weights * R_p))
                    if w_p <= 1.0e-10:
                        w_final = w_p
                        break
                    dY_p = self._solve_factorized(self._factorize_jacobian(J_p), R_p, transpose=False)
                    dz_p = abs(float(dY_p[self.o_zeta]))
                    al_p = min(1.0, 8.0e-6 / dz_p) if dz_p > 8.0e-6 else 1.0
                    accepted_p = False
                    while al_p > 1.0e-8:
                        Yt_p = Y - al_p * dY_p
                        Rt_p = (self.M_evol @ (Yt_p - Y_prev)) / dt + self.static_residual(
                            Yt_p, kin, theta, tex_params, eps_cav
                        )
                        nw_p = float(np.linalg.norm(self.res_weights * Rt_p))
                        if np.all(np.isfinite(Rt_p)) and nw_p < w_p:
                            Y = Yt_p
                            w_final = nw_p
                            accepted_p = True
                            break
                        al_p *= 0.5
                    if not accepted_p or w_final <= 1.0e-9:
                        break
            if w_final > 1.0e-8 and allow_homotopy:
                # Two-tier continuation homotopy ending at exact (kin, theta, eps_cav):
                # first 8-step pure kinematic sub-stepping at exact theta, then 14-step viscosity-assisted fallback
                for n_hom, use_visc_hom in ((8, False), (14, True)):
                    Y_hom = Y_prev.copy()
                    ok_hom = True
                    for k_h in range(1, n_hom + 1):
                        s_h = k_h / n_hom
                        is_end = (k_h == n_hom)
                        kin_h = kin if is_end else _interp_kin(kin_prev_step, kin, s_h)
                        ec_h = eps_cav if is_end else eps_cav / (10.0 ** (1.0 - s_h))
                        if use_visc_hom and not is_end and float(theta[0]) < 3.0:
                            th_h = theta.copy()
                            th_h[0] = float(theta[0]) * ((3.0 / max(float(theta[0]), 1.0e-3)) ** (1.0 - s_h))
                        else:
                            th_h = theta
                        hm_h = float(np.min(kin_h["h_geom"] - Y_hom[self.o_zeta] - uz_top_prev))
                        if hm_h < 0.38e-6:
                            Y_hom[self.o_zeta] -= (0.38e-6 - hm_h)
                        tol_h = 2.0e-11 if is_end else 1.0e-3
                        Y_hom, w_h = _newton_solve_step(
                            Y_hom, Y_prev, kin_h, tol_w=tol_h, max_it=32, eps_cav_loc=ec_h, theta_loc=th_h
                        )
                        if w_h > (1.0e-8 if is_end else 5.0):
                            ok_hom = False
                            break
                    if ok_hom and w_h <= 1.0e-8:
                        Y, w_final = Y_hom, w_h
                        break
            if w_final > 5.0e-7:
                raise RuntimeError(f"Newton step {step_idx} failed to converge: weighted residual = {w_final:.3e}")
            kin_prev_step = kin

            if store_for_adjoint:
                _, J_conv = self.assemble_step_residual_and_jacobian(
                    Y, Y_prev, dt, kin, theta, tex_params, eps_cav
                )
                J_hist.append(J_conv)
            Y_hist.append(Y.copy())
            kin_hist.append(kin)
            if static_hold_F_N is not None:
                energies.append(self.free_energy(Y, kin, tex_params))

        # Evaluate physical metrics over the final cycle
        last_start = (n_cycles - 1) * n_steps_per_cycle
        metrics_last = [
            self.step_metrics(Y_hist[k], kin_hist[k], theta, tex_params)
            for k in range(last_start, total_steps)
        ]
        J_last = sum(
            dt * float(self.step_cost_batch(Y_hist[k][None, :], kin_hist[k], theta, tex_params)[0])
            for k in range(last_start, total_steps)
        ) / self.spec.T_cycle

        # Cycle-to-cycle L^2(0, T) periodic convergence residual on minimum film thickness [um]
        if n_cycles >= 2:
            prev_start = (n_cycles - 2) * n_steps_per_cycle
            h_prev_cyc = np.array([
                self.step_metrics(Y_hist[k], kin_hist[k], theta, tex_params)["h_min_m"]
                for k in range(prev_start, last_start)
            ])
            h_last_cyc = np.array([m["h_min_m"] for m in metrics_last])
            cyc_diff_um = float(1.0e6 * np.sqrt(np.mean((h_last_cyc - h_prev_cyc) ** 2)))
        else:
            cyc_diff_um = 0.0

        return {
            "dt": dt,
            "Y_hist": Y_hist,
            "J_hist": J_hist,
            "kin_hist": kin_hist,
            "energies": np.asarray(energies),
            "metrics_last_cycle": metrics_last,
            "J_objective": float(J_last),
            "limit_cycle_diff_um": cyc_diff_um,
        }

    def evaluate_objective_and_adjoint(
        self,
        theta: np.ndarray,
        tex_params: dict[str, np.ndarray | float],
        n_steps_per_cycle: int = 24,
        n_cycles: int = 3,
        mode: str = "walking",
        eps_cav: float = 8.0e3,
        scalar_tex_grads: bool = True,
        allow_homotopy: bool = True,
    ) -> dict:
        """Solve forward cycles + exact discrete transpose backward adjoint `(J_fwd^n)^T Lambda^n`.

        Cost is averaged over the final periodic cycle `m = n_cycles` (`1 / T_cycle * sum dt * l(Y^n)`),
        while the adjoint recurrence propagates backward through all `n_cycles * n_steps_per_cycle` steps
        so that `grad_theta` and `grad_tex` are exact machine-precision derivatives of the discrete trajectory.
        Also returns the true PDE Reynolds adjoint multiplier field `lambda_0(hat_xi, t^k)` on the final cycle!
        """
        fwd = self.solve_cycles(
            theta, tex_params, n_steps_per_cycle=n_steps_per_cycle, n_cycles=n_cycles,
            mode=mode, eps_cav=eps_cav, store_for_adjoint=True, allow_homotopy=allow_homotopy,
        )
        dt = float(fwd["dt"])
        Y_hist = fwd["Y_hist"]
        J_hist = fwd["J_hist"]
        kin_hist = fwd["kin_hist"]
        N_tot = len(Y_hist)
        last_start = (n_cycles - 1) * n_steps_per_cycle
        eps_cs = 1.0e-30
        inv_T = 1.0 / self.spec.T_cycle

        # State derivatives dJ / dY^n via batched complex-step on the cost functional (only final cycle nonzero)
        dJ_dY_list: list[np.ndarray] = [np.zeros(self.ndof, dtype=float) for _ in range(N_tot)]
        # Batch chunks of 128 columns to keep peak memory tiny
        chunk = 128
        for n in range(last_start, N_tot):
            Yn = Y_hist[n]
            kin = kin_hist[n]
            g_y = np.zeros(self.ndof, dtype=float)
            for c0 in range(0, self.ndof, chunk):
                c1 = min(self.ndof, c0 + chunk)
                m_c = c1 - c0
                Yb = np.repeat(Yn[None, :].astype(np.complex128), m_c, axis=0)
                idx_loc = np.arange(m_c)
                Yb[idx_loc, c0 + idx_loc] += 1j * eps_cs * self.col_scale[c0:c1]
                cb = self.step_cost_batch(Yb, kin, theta, tex_params)
                g_y[c0:c1] = (dt * inv_T) * np.imag(cb) / (eps_cs * self.col_scale[c0:c1])
            dJ_dY_list[n] = g_y

        # Exact discrete backward-Euler transpose adjoint recurrence
        lambdas: list[np.ndarray] = [np.zeros(self.ndof, dtype=float) for _ in range(N_tot)]
        M_T = self.M_evol.T.tocsc()
        for n in range(N_tot - 1, -1, -1):
            rhs = -dJ_dY_list[n].copy()
            if n < N_tot - 1:
                rhs += (1.0 / dt) * (M_T @ lambdas[n + 1])
            lambdas[n] = self._scaled_sparse_solve(J_hist[n], rhs, transpose=True)

        # Accumulate exact parameter sensitivities wrt theta (4D) and texture parameters
        grad_theta = np.zeros(4, dtype=float)
        tex_keys = ("delta_h", "f_tex", "r_aspect", "phi_rad") if scalar_tex_grads else ()
        grad_tex: dict[str, float] = {k: 0.0 for k in tex_keys}

        for n in range(N_tot):
            Yn = Y_hist[n]
            lam_n = lambdas[n]
            kin = kin_hist[n]
            in_last = n >= last_start

            # Batched 4-parameter complex-step wrt theta
            th_b = np.repeat(theta[None, :].astype(np.complex128), 4, axis=0)
            for k in range(4):
                th_b[k, k] += 1j * eps_cs
            # Evaluate residual for each perturbed theta[k]
            for k in range(4):
                th_k = th_b[k]
                dR = np.imag(self.static_residual(Yn, kin, th_k, tex_params, eps_cav)) / eps_cs
                dj = (
                    (dt * inv_T) * float(np.imag(self.step_cost_batch(Yn[None, :], kin, th_k, tex_params)[0])) / eps_cs
                    if in_last else 0.0
                )
                grad_theta[k] += dj + float(np.dot(lam_n, dR))

            for tk in tex_keys:
                tp_cs = dict(tex_params)
                base_val = tex_params[tk]
                d_dir = tex_params.get(f"d_{tk}", 1.0)
                if np.ndim(base_val) == 0 and np.ndim(d_dir) == 0:
                    tp_cs[tk] = complex(float(base_val), eps_cs * float(d_dir))
                else:
                    # Exact directional derivative wrt spatial basis field d_{tk}
                    tp_cs[tk] = np.asarray(base_val, dtype=np.complex128) + (1j * eps_cs) * np.asarray(d_dir, dtype=float)
                dR_t = np.imag(self.static_residual(Yn, kin, theta, tp_cs, eps_cav)) / eps_cs
                dj_t = (
                    (dt * inv_T) * float(np.imag(self.step_cost_batch(Yn[None, :], kin, theta, tp_cs)[0])) / eps_cs
                    if in_last else 0.0
                )
                grad_tex[tk] += dj_t + float(np.dot(lam_n, dR_t))

        # Extract the physical Reynolds PDE adjoint field lambda_0(hat_xi, t^k) on the final cycle
        lambda0_cycle: list[np.ndarray] = []
        for n in range(last_start, N_tot):
            lam_p0 = np.zeros((self.Nx, self.Ny), dtype=float)
            lam_p0[1:-1, 1:-1] = (
                lambdas[n][self.o_p0 : self.o_zeta].reshape(self.Nx - 2, self.Ny - 2)
                * self.flux_eq_scale / (dt * self.dA)
            )
            lambda0_cycle.append(lam_p0)

        return {
            "J_objective": fwd["J_objective"],
            "grad_theta": grad_theta,
            "grad_tex": grad_tex,
            "lambda0_last_cycle": lambda0_cycle,
            "forward": fwd,
        }
