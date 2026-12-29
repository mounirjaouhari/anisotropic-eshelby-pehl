"""Anisotropic non-Newtonian Eshelby exterior reaction theory, nonlinear interior polarization solver,
body-fitted 2D P1 quasilinear exterior FEM solver, and gait-averaged viscoelastic structure tensor
(Section 4, Theorems 4.1 & 4.3, Proposition 4.2, Corollary 4.4; Claims `CB-04`, `CB-05`, `CB-06`).

Manuscript equations implemented:
  - Eqs. (26)--(29), Theorem 4.1: Unimodular shape tensor `S_{r,phi}`, matrix-square-root-free exterior
    Dirichlet-to-Neumann reaction `D_ext(A_out, r, phi) = sqrt(det A_out) * S_{r,phi}^2`, and 2x2
    monotone interior pressure-gradient jump `g_in(r, phi)`.
  - Eq. (30), Proposition 4.2: Two-dimensional conformal P1 finite-element solver on `B_{R_inf}(0)`
    for both the tangent-exterior transmission problem and the full quasilinear Carreau-Yasuda exterior PDE.
  - Eqs. (32)--(36), Theorem 4.3 & Corollary 4.4: Non-commutative resolvent structure tensor
    `M_cost^VE = M_cost^(0) + M_{N1}`, rational dimple eccentricity law `r*`, and `N1` chevron rotation.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rheology.carreau_yasuda import CarreauYasudaParams, solve_film_flux_bjs, vector_fluidity_and_jacobian
from rheology.ptt_viscoelastic import integrated_normal_stress_moments


def shape_tensor_S(r: float, phi: float) -> np.ndarray:
    """Return unimodular shape tensor `S_{r,phi} = R_phi diag(sqrt(r), 1/sqrt(r)) R_phi^T` (`det S = 1`)."""
    if r <= 0.0:
        raise ValueError("Aspect ratio r must be strictly positive.")
    c, s = float(np.cos(phi)), float(np.sin(phi))
    R = np.array([[c, -s], [s, c]], dtype=float)
    D = np.array([[np.sqrt(r), 0.0], [0.0, 1.0 / np.sqrt(r)]], dtype=float)
    return R @ D @ R.T


def exterior_reaction_tensor_Dext(A_out: np.ndarray, r: float, phi: float) -> np.ndarray:
    """Exact matrix-square-root-free identity `D_ext(A_out, r, phi) = sqrt(det A_out) S_{r,phi}^2` (Theorem 4.1)."""
    A_out = np.asarray(A_out, dtype=float).reshape(2, 2)
    det_A = float(np.linalg.det(A_out))
    if det_A <= 0.0:
        raise ValueError(f"A_out must be positive definite (got det={det_A}).")
    S = shape_tensor_S(r, phi)
    return np.sqrt(det_A) * (S @ S)


def solve_eshelby_interior_gradient(
    h_out: float,
    h_in: float,
    G_out: np.ndarray,
    Vs: np.ndarray,
    r: float,
    phi: float,
    params: CarreauYasudaParams,
    L_slip_plus: float = 0.0,
    L_slip_minus: float = 0.0,
) -> dict[str, np.ndarray]:
    """Solve `-Q_tilde(h_in, G_out + g_in) + D_ext g_in = -Q_tilde(h_out, G_out) - 0.5*(h_in-h_out)*Vs`."""
    out_state = solve_film_flux_bjs(h_out, G_out, Vs, params, L_slip_plus, L_slip_minus)
    A_out = out_state["A_mob"]
    D_ext = exterior_reaction_tensor_Dext(A_out, r, phi)
    rhs = -out_state["Q_tilde"] - 0.5 * (h_in - h_out) * np.asarray(Vs, dtype=float)

    g_in = np.zeros(2, dtype=float)
    for _ in range(30):
        in_state = solve_film_flux_bjs(h_in, G_out + g_in, Vs, params, L_slip_plus, L_slip_minus)
        res = -in_state["Q_tilde"] + D_ext @ g_in - rhs
        if np.linalg.norm(res) <= 1e-13 * (1.0 + np.linalg.norm(rhs)):
            break
        J_mat = in_state["A_mob"] + D_ext
        g_in = g_in - np.linalg.solve(J_mat, res)

    in_state = solve_film_flux_bjs(h_in, G_out + g_in, Vs, params, L_slip_plus, L_slip_minus)
    return {"g_in": g_in, "D_ext": D_ext, "out_state": out_state, "in_state": in_state}


def _batch_film_flux_no_slip_fast(
    h_vec: np.ndarray,
    G_mat: np.ndarray,
    Vs: np.ndarray,
    params: CarreauYasudaParams,
    n_quad: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batch evaluation of `(Q_tilde, A_mob = -J_Q_G)` across `M` 2D FEM triangles (`L_slip_plus=0`)."""
    from numpy.polynomial.legendre import leggauss

    M = G_mat.shape[0]
    xi_q, w_q = leggauss(n_quad)
    z_q = 0.5 * h_vec[:, None] * xi_q[None, :]     # (M, Q)
    wz_q = 0.5 * h_vec[:, None] * w_q[None, :]     # (M, Q)

    tau0 = (params.eta0 / h_vec)[:, None] * Vs[None, :]  # (M, 2)
    for _ in range(18):
        tau_q = tau0[:, None, :] + z_q[:, :, None] * G_mat[:, None, :]  # (M, Q, 2)
        phi_q, jphi_q = vector_fluidity_and_jacobian(tau_q, params)
        res = np.sum(wz_q[:, :, None] * phi_q, axis=1) - Vs[None, :]    # (M, 2)
        if np.max(np.linalg.norm(res, axis=1)) <= 1e-13 * max(float(np.linalg.norm(Vs)), 1.0e-6):
            break
        M_mat = np.sum(wz_q[:, :, None, None] * jphi_q, axis=1)         # (M, 2, 2)
        det = M_mat[:, 0, 0] * M_mat[:, 1, 1] - M_mat[:, 0, 1] * M_mat[:, 1, 0]
        inv_M = np.empty_like(M_mat)
        inv_M[:, 0, 0] = M_mat[:, 1, 1] / det
        inv_M[:, 1, 1] = M_mat[:, 0, 0] / det
        inv_M[:, 0, 1] = -M_mat[:, 0, 1] / det
        inv_M[:, 1, 0] = -M_mat[:, 1, 0] / det
        tau0 = tau0 - np.einsum("mij,mj->mi", inv_M, res)

    tau_q = tau0[:, None, :] + z_q[:, :, None] * G_mat[:, None, :]
    phi_q, jphi_q = vector_fluidity_and_jacobian(tau_q, params)
    M_mat = np.sum(wz_q[:, :, None, None] * jphi_q, axis=1)
    C_mat = np.sum((wz_q * z_q)[:, :, None, None] * jphi_q, axis=1)
    D_mat = np.sum((wz_q * (z_q ** 2))[:, :, None, None] * jphi_q, axis=1)
    Q_tilde = -np.sum((wz_q * z_q)[:, :, None] * phi_q, axis=1)

    det = M_mat[:, 0, 0] * M_mat[:, 1, 1] - M_mat[:, 0, 1] * M_mat[:, 1, 0]
    inv_M = np.empty_like(M_mat)
    inv_M[:, 0, 0] = M_mat[:, 1, 1] / det
    inv_M[:, 1, 1] = M_mat[:, 0, 0] / det
    inv_M[:, 0, 1] = -M_mat[:, 0, 1] / det
    inv_M[:, 1, 0] = -M_mat[:, 1, 0] / det

    MinvC = np.einsum("mij,mjk->mik", inv_M, C_mat)
    A_mob = D_mat - np.einsum("mji,mjk->mik", C_mat, MinvC)
    return Q_tilde, A_mob


def build_conformal_ellipse_fem_mesh(
    r: float,
    phi: float,
    n_theta: int = 64,
    n_in: int = 8,
    n_out: int = 32,
    R_inf: float = 64.0,
) -> dict[str, np.ndarray]:
    """Construct a body-fitted 2D P1 triangular mesh conforming exactly to `partial E_{r,phi}`."""
    S = shape_tensor_S(r, phi)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    circle_pts = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)  # (n_theta, 2)

    # Radial rings in reference disk hat_z: rho_0 = 0 (center), rho_1..n_in in (0, 1], rho_{n_in+1..} in (1, R_inf]
    rhos_in = np.linspace(1.0 / n_in, 1.0, n_in)
    rhos_out = np.geomspace(1.0, R_inf, n_out + 1)[1:]
    all_rhos = np.concatenate([rhos_in, rhos_out])  # length N_rings = n_in + n_out

    coords_list = [np.zeros((1, 2), dtype=float)]
    for rho in all_rhos:
        hat_ring = rho * circle_pts
        coords_list.append(hat_ring @ S.T)
    coords = np.vstack(coords_list)  # (1 + N_rings * n_theta, 2)

    tris: list[tuple[int, int, int]] = []
    is_interior: list[bool] = []
    # Center fan (ring 0 = interface if n_in == 1, else first inner ring)
    for k in range(n_theta):
        kn = (k + 1) % n_theta
        tris.append((0, 1 + k, 1 + kn))
        is_interior.append(True)

    N_rings = len(all_rhos)
    for ir in range(N_rings - 1):
        base0 = 1 + ir * n_theta
        base1 = 1 + (ir + 1) * n_theta
        inside = (ir + 1) < n_in
        for k in range(n_theta):
            kn = (k + 1) % n_theta
            n00, n01 = base0 + k, base0 + kn
            n10, n11 = base1 + k, base1 + kn
            tris.append((n00, n10, n11))
            is_interior.append(inside)
            tris.append((n00, n11, n01))
            is_interior.append(inside)

    outer_ring_start = 1 + (N_rings - 1) * n_theta
    outer_nodes = np.arange(outer_ring_start, outer_ring_start + n_theta, dtype=int)
    return {
        "coords": coords,
        "triangles": np.asarray(tris, dtype=int),
        "is_interior": np.asarray(is_interior, dtype=bool),
        "outer_nodes": outer_nodes,
    }


def solve_exterior_transmission_fem_2d(
    h_out: float,
    h_in: float,
    G_out: np.ndarray,
    Vs: np.ndarray,
    r: float,
    phi: float,
    params: CarreauYasudaParams,
    quasilinear_exterior: bool = True,
    n_theta: int = 64,
    R_inf: float = 64.0,
    return_field: bool = False,
) -> dict[str, np.ndarray | float]:
    """Solve the 2D transmission problem on `E_{r,phi} U (B_{R_inf} \\ E_{r,phi})` by P1 Newton-FEM ([Claim: CB-05]).

    - If `quasilinear_exterior=False`: solves with frozen exterior tangent `A_out` and full nonlinear
      Carreau-Yasuda interior, directly testing Theorem 4.1 (`D_ext = sqrt(det A_out) S^2`).
    - If `quasilinear_exterior=True`: solves the full quasilinear Carreau-Yasuda operator in both
      interior and exterior domains (Proposition 4.2), measuring finite-jump nonlinearity.
    """
    G_out = np.asarray(G_out, dtype=float).reshape(2)
    Vs = np.asarray(Vs, dtype=float).reshape(2)
    mesh = build_conformal_ellipse_fem_mesh(r, phi, n_theta=n_theta, R_inf=R_inf)
    coords = mesh["coords"]
    tris = mesh["triangles"]
    is_int = mesh["is_interior"]
    outer_nodes = mesh["outer_nodes"]

    n_nodes = coords.shape[0]
    n_elem = tris.shape[0]
    p0 = coords[tris[:, 0]]
    p1 = coords[tris[:, 1]]
    p2 = coords[tris[:, 2]]
    # Element areas and P1 shape gradients B_e of shape (n_elem, 3, 2)
    x10, y10 = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    x20, y20 = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
    detJ = x10 * y20 - x20 * y10
    areas = 0.5 * detJ
    B = np.zeros((n_elem, 3, 2), dtype=float)
    B[:, 0, 0] = (p1[:, 1] - p2[:, 1]) / detJ
    B[:, 0, 1] = (p2[:, 0] - p1[:, 0]) / detJ
    B[:, 1, 0] = (p2[:, 1] - p0[:, 1]) / detJ
    B[:, 1, 1] = (p0[:, 0] - p2[:, 0]) / detJ
    B[:, 2, 0] = (p0[:, 1] - p1[:, 1]) / detJ
    B[:, 2, 1] = (p1[:, 0] - p0[:, 0]) / detJ

    out_ref = solve_film_flux_bjs(h_out, G_out, Vs, params)
    Q_out_0 = out_ref["Q_tilde"]
    A_out_0 = out_ref["A_mob"]
    h_elem = np.where(is_int, h_in, h_out)

    free_mask = np.ones(n_nodes, dtype=bool)
    free_mask[outer_nodes] = False
    free_idx = np.where(free_mask)[0]

    # Assembly indexing arrays
    ii = np.repeat(tris, 3, axis=1).ravel()
    jj = np.tile(tris, (1, 3)).ravel()

    W = np.zeros(n_nodes, dtype=float)
    int_idx = np.where(is_int)[0]
    ext_idx = np.where(~is_int)[0]

    norm_R0: float | None = None
    for it in range(22):
        W_el = W[tris]                                     # (n_elem, 3)
        grad_W = np.einsum("ea,ead->ed", W_el, B)          # (n_elem, 2)

        flux_excess = np.zeros((n_elem, 2), dtype=float)
        A_tan = np.zeros((n_elem, 2, 2), dtype=float)

        # Interior triangles: always full nonlinear Carreau-Yasuda
        Q_in, A_in = _batch_film_flux_no_slip_fast(h_elem[int_idx], G_out[None, :] + grad_W[int_idx], Vs, params)
        flux_excess[int_idx] = (Q_in - 0.5 * h_in * Vs[None, :]) - (Q_out_0[None, :] - 0.5 * h_out * Vs[None, :])
        A_tan[int_idx] = A_in

        if quasilinear_exterior:
            Q_ex, A_ex = _batch_film_flux_no_slip_fast(h_elem[ext_idx], G_out[None, :] + grad_W[ext_idx], Vs, params)
            flux_excess[ext_idx] = Q_ex - Q_out_0[None, :]
            A_tan[ext_idx] = A_ex
        else:
            flux_excess[ext_idx] = -np.einsum("ij,ej->ei", A_out_0, grad_W[ext_idx])
            A_tan[ext_idx] = A_out_0[None, :, :]

        # Weak residual: int_{R^2} (flux_excess) . grad V dz = 0  =>  R_i = -int flux_excess . grad psi_i dz
        el_res = -areas[:, None] * np.einsum("ead,ed->ea", B, flux_excess)  # (n_elem, 3)
        R_full = np.bincount(tris.ravel(), weights=el_res.ravel(), minlength=n_nodes)
        R_free = R_full[free_idx]
        curr_norm = float(np.linalg.norm(R_free))
        if norm_R0 is None:
            norm_R0 = max(curr_norm, 1.0e-30)
        if it > 0 and curr_norm <= 1.0e-12 * norm_R0:
            break

        el_K = areas[:, None, None] * np.einsum("ead,edf,ebf->eab", B, A_tan, B)  # (n_elem, 3, 3)
        K_full = sp.coo_matrix((el_K.ravel(), (ii, jj)), shape=(n_nodes, n_nodes)).tocsc()
        K_ff = K_full[free_idx][:, free_idx]
        dW = spla.spsolve(K_ff, R_free)
        W[free_idx] -= dW

    W_el = W[tris]
    grad_W = np.einsum("ea,ead->ed", W_el, B)
    int_areas = areas[int_idx]
    tot_int_area = float(np.sum(int_areas))  # approaches pi as n_theta -> inf
    g_in_mean = np.sum(int_areas[:, None] * grad_W[int_idx], axis=0) / tot_int_area
    g_in_std = float(np.sqrt(np.sum(int_areas * np.sum((grad_W[int_idx] - g_in_mean[None, :]) ** 2, axis=1)) / tot_int_area))

    # Effective dipole polarization vector P_pol = (1 / |E|) int_{R^2} [Q_tilde(h, G_out + grad W) - Q_tilde(h_out, G_out) + A_out_0 grad W - 0.5*(h - h_out)*Vs] dz
    if quasilinear_exterior:
        Q_in, _ = _batch_film_flux_no_slip_fast(h_elem[int_idx], G_out[None, :] + grad_W[int_idx], Vs, params)
        Q_ex, _ = _batch_film_flux_no_slip_fast(h_elem[ext_idx], G_out[None, :] + grad_W[ext_idx], Vs, params)
        pol_in = np.sum(int_areas[:, None] * (Q_in - Q_out_0[None, :] + (grad_W[int_idx] @ A_out_0.T) - 0.5 * (h_in - h_out) * Vs[None, :]), axis=0)
        pol_ex = np.sum(areas[ext_idx][:, None] * (Q_ex - Q_out_0[None, :] + (grad_W[ext_idx] @ A_out_0.T)), axis=0)
        dipole_moment = (pol_in + pol_ex) / tot_int_area
    else:
        Q_in, _ = _batch_film_flux_no_slip_fast(h_elem[int_idx], G_out[None, :] + grad_W[int_idx], Vs, params)
        dipole_moment = np.sum(int_areas[:, None] * (Q_in - Q_out_0[None, :] + (grad_W[int_idx] @ A_out_0.T) - 0.5 * (h_in - h_out) * Vs[None, :]), axis=0) / tot_int_area

    out_payload: dict[str, np.ndarray | float] = {
        "g_in_mean": g_in_mean,
        "g_in_std": g_in_std,
        "dipole_moment": dipole_moment,
        "area_ellipse": tot_int_area,
    }
    if return_field:
        out_payload["W_nodal"] = W
        out_payload["coords"] = coords
        out_payload["triangles"] = tris
        out_payload["is_interior"] = is_int
    return out_payload


def assemble_viscoelastic_structure_tensor(
    h_out_t: np.ndarray,
    Delta_h: float,
    G0_t: np.ndarray,
    Vs_t: np.ndarray,
    Vbar_t: np.ndarray,
    grad_lambda0_t: np.ndarray,
    Lambda_N_t: np.ndarray | None,
    dt_weights: np.ndarray,
    cy_params: CarreauYasudaParams,
    lambda_ve: float = 0.0,
    kappa_ptt: float = 0.05,
    ell_cell: float = 80.0e-6,
    L_slip_minus: float = 8.0e-9,
    beta_ve: float = 0.12,
) -> dict[str, np.ndarray | float]:
    """Assemble gait-averaged viscous structure tensor `M_0` and parameter-free PTT normal-stress
    structure tensor `M_N1` ([Claim: CB-06]).

    Uses the exact non-commutative resolvent differential `d((A_in + kappa_out S^2)^{-1})|_{r=1}
    = -kappa_out R_0 (Delta S) R_0` with `R_0 = (A_in + kappa_out I_2)^{-1}`, so
        `M_0 = +int_0^{T_cycle} kappa_out Sym((R_0 p_adj) (x) (R_0 j_jump)) dt`,
    and the dimensionally exact, parameter-free viscoelastic normal-stress operator (Eq. 35)
        `M_N1 = int_0^{T_cycle} kappa_out [ -(1 / ell_cell) ||R_0 p_adj|| Sym(R_0 A_in dev(Delta T_{N1}))
                                            + Sym((R_0 p_adj) (x) (R_0 j_{N1}^{adv})) ] dt`,
    with `j_{N1}^{adv} = -(lambda_eff / (2 ell_cell h_out)) A_out Delta T_{N1} V_s` in `[m^2 s^{-1}]`.
    """
    M0 = np.zeros((2, 2), dtype=float)
    M_N1 = np.zeros((2, 2), dtype=float)
    n_steps = len(dt_weights)
    w_tot = max(float(np.sum(dt_weights)), 1.0e-30)
    a_in_acc = 0.0
    kappa_out_acc = 0.0

    for k in range(n_steps):
        w_dt = float(dt_weights[k])
        h_out = float(h_out_t[k])
        h_in = h_out + Delta_h
        G0 = G0_t[k]
        Vs = Vs_t[k]
        grad_lam = grad_lambda0_t[k]

        out_m = integrated_normal_stress_moments(
            h_out, G0, Vs, cy_params, lambda_ve, kappa_ptt, 0.0, L_slip_minus, beta_ve=beta_ve
        )
        in_m = integrated_normal_stress_moments(
            h_in, G0, Vs, cy_params, lambda_ve, kappa_ptt, 0.0, L_slip_minus, beta_ve=beta_ve
        )
        f_out = out_m["film"]
        f_in = in_m["film"]

        A_out = f_out["A_mob"]
        A_in = f_in["A_mob"]
        kappa_out = np.sqrt(float(np.linalg.det(A_out)))
        a_in_sc = np.sqrt(float(np.linalg.det(A_in)))
        a_in_acc += w_dt * a_in_sc
        kappa_out_acc += w_dt * kappa_out

        # Exact non-commutative resolvent R_0 = (A_in + kappa_out I_2)^{-1}
        R0 = np.linalg.inv(A_in + kappa_out * np.eye(2))
        J_jump = f_in["Q_tilde"] - f_out["Q_tilde"] - 0.5 * Delta_h * Vs
        P_adj = -(A_in - A_out) @ grad_lam

        rp = R0 @ P_adj
        rj = R0 @ J_jump
        sym_visc = 0.5 * kappa_out * (np.outer(rp, rj) + np.outer(rj, rp))
        M0 += w_dt * sym_visc

        if lambda_ve > 0.0:
            delta_N1 = out_m["N1_bar"] - in_m["N1_bar"]
            dev_N1 = delta_N1 - 0.5 * np.trace(delta_N1) * np.eye(2)
            lam_eff = float(out_m["lambda_eff_mean"])
            # 1. Parameter-free interior-resolvent normal-stress rim dipole [||grad_lam|| * m^2 / s]
            r0_ain_dev = R0 @ (A_in @ dev_N1)
            rim_quad = -(kappa_out / ell_cell) * float(np.linalg.norm(rp)) * 0.5 * (r0_ain_dev + r0_ain_dev.T)
            # 2. Parameter-free mobility-converted convective normal-stress flux jump [m^2 / s]
            J_N1_adv = -(lam_eff / (2.0 * ell_cell * h_out)) * (A_out @ (delta_N1 @ Vs))
            rj_ve = R0 @ J_N1_adv
            sym_adv = 0.5 * kappa_out * (np.outer(rp, rj_ve) + np.outer(rj_ve, rp))
            M_N1 += w_dt * (rim_quad + sym_adv)

    return {
        "M0": M0,
        "M_N1": M_N1,
        "M_VE": M0 + M_N1,
        "a_in_mean": float(a_in_acc / w_tot),
        "kappa_out_mean": float(kappa_out_acc / w_tot),
    }


def optimal_groove_from_structure_tensor(
    M_tensor: np.ndarray,
    r_max: float = 8.0,
    a_in_mean: float | None = None,
    kappa_out_mean: float | None = None,
) -> dict[str, float | str]:
    """Compute optimal laser orientation `phi_star` (minimizing `e_phi^T M e_phi`) and exact
    rational resolvent aspect ratio `r_star = (rho * a_in - kappa_out) / (a_in - rho * kappa_out)` (Theorem 4.3).
    """
    M = 0.5 * (np.asarray(M_tensor, dtype=float).reshape(2, 2) + np.asarray(M_tensor, dtype=float).reshape(2, 2).T)
    phi_star = (0.5 * float(np.arctan2(2.0 * M[0, 1], M[0, 0] - M[1, 1])) + 0.5 * np.pi) % np.pi
    eigvals = np.linalg.eigvalsh(M)
    mu_min, mu_max = float(eigvals[0]), float(eigvals[1])
    if abs(mu_min) <= 1.0e-30 and abs(mu_max) <= 1.0e-30:
        r_star = 1.0
        regime = "smooth_plateau"
    elif 0.0 < mu_min <= mu_max:
        rho = float(np.sqrt(mu_max / max(mu_min, 1.0e-30)))
        if a_in_mean is not None and kappa_out_mean is not None and a_in_mean > kappa_out_mean > 0.0:
            if rho * kappa_out_mean < a_in_mean:
                r_exact = (rho * a_in_mean - kappa_out_mean) / (a_in_mean - rho * kappa_out_mean)
                r_star = float(np.clip(r_exact, 1.0, r_max))
                regime = "closed_elliptical_dimples" if r_star < r_max else "confined_elongated_grooves"
            else:
                r_star = float(r_max)
                regime = "confined_elongated_grooves"
        else:
            r_star = float(np.clip(rho, 1.0, r_max))
            regime = "closed_elliptical_dimples" if r_star < r_max else "confined_elongated_grooves"
    else:
        r_star = float(r_max)
        regime = "confined_elongated_grooves"
    return {
        "phi_star_rad": phi_star,
        "r_star": r_star,
        "mu_min": mu_min,
        "mu_max": mu_max,
        "delta_mu": mu_max - mu_min,
        "regime": regime,
    }
