"""Two-dimensional periodic P1 finite-element unit-cell Reynolds homogenization solver on `Y = [0, 1)^2`
and four-mode single-Cholesky/LU cellular adjoint factorization (Section 3.1, Theorem 3.3 & Section 5.2,
Proposition 5.1(ii); Claims `CB-02`, `CB-05`, `CB-07`).

Solves for the zero-mean periodic pressure-gradient corrector `w in H^1_per(Y) / R` [Pa m^-1]:
    int_Y [ Q_tilde(h_Y(y), G_0 + grad_y w(y); V_s, theta) - 0.5 * h_Y(y) * V_s ] . grad_y psi(y) dy = 0,
and evaluates:
  1. Homogenized surface volume flux `Q_hom(h_bar, G_0; chi, theta)` [m^2 s^-1] and mean wall shear [Pa];
  2. Macroscopic symmetric positive-definite tangent `A_hom = -D_G Q_hom` [m^3 Pa^-1 s^-1] via two flux
     back-substitutions `psi^(Q, 1..2)` on the factorized SPD cell stiffness `K_cell`;
  3. Exact Fréchet sensitivities wrt `(h_bar, theta, chi(y))` via four universal cellular adjoint modes
     (`psi^(Q, 1..2)` reused from `A_hom`, plus two tangential wall-shear modes `psi^(tau+, 1..2)`)
     without solving parameter-derivative cell PDEs `dw / dtheta_k` (Proposition 5.1(ii)).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rheology.carreau_yasuda import CarreauYasudaParams, solve_film_flux_bjs, vector_fluidity_and_jacobian


def smooth_lower_bounded_gap(
    h_bar: float,
    chi: np.ndarray,
    H_f: float,
    h_min: float = 20.0e-9,
    eta_h: float = 5.0e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(h_Y, dM/ds)` for smooth C^infinity lower-bounded gap `M_{h_min}(h_bar + H_f * chi) >= h_min`."""
    s = h_bar + H_f * np.asarray(chi, dtype=float)
    diff = s - h_min
    rad = np.sqrt(diff ** 2 + eta_h ** 2)
    h_Y = h_min + 0.5 * (diff + rad)
    dM = 0.5 * (1.0 + diff / rad)
    return h_Y, dM


def build_periodic_torus_mesh(ny: int = 20) -> dict[str, np.ndarray]:
    """Build a uniform periodic P1 triangular mesh on `Y = [0, 1)^2` (`ny x ny` unique periodic nodes)."""
    xs = np.linspace(0.0, 1.0, ny, endpoint=False)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    coords = np.stack([X.ravel(), Y.ravel()], axis=1)
    h_step = 1.0 / ny

    tris: list[tuple[int, int, int]] = []
    B_list: list[np.ndarray] = []
    centers: list[tuple[float, float]] = []

    # Constant P1 gradients on lower-left and upper-right triangles of each [0, h_step]^2 cell
    B_low = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], dtype=float) / h_step
    B_upp = np.array([[0.0, -1.0], [1.0, 1.0], [-1.0, 0.0]], dtype=float) / h_step

    for i in range(ny):
        inext = (i + 1) % ny
        for j in range(ny):
            jnext = (j + 1) % ny
            n00 = i * ny + j
            n10 = inext * ny + j
            n01 = i * ny + jnext
            n11 = inext * ny + jnext
            # Lower triangle (n00, n10, n01)
            tris.append((n00, n10, n01))
            B_list.append(B_low)
            centers.append(((i + 1.0 / 3.0) * h_step, (j + 1.0 / 3.0) * h_step))
            # Upper triangle (n10, n11, n01)
            tris.append((n10, n11, n01))
            B_list.append(B_upp)
            centers.append(((i + 2.0 / 3.0) * h_step, (j + 2.0 / 3.0) * h_step))

    n_elem = len(tris)
    areas = np.full(n_elem, 0.5 * (h_step ** 2), dtype=float)
    return {
        "ny": ny,
        "coords": coords,
        "triangles": np.asarray(tris, dtype=int),
        "B": np.asarray(B_list, dtype=float),
        "areas": areas,
        "centers": np.asarray(centers, dtype=float),
    }


def elliptical_gaussian_laser_profile(
    centers: np.ndarray,
    depth_dimless: float,
    r_aspect: float,
    phi_rad: float,
    area_fraction: float = 0.22,
    super_gaussian_p: int = 2,
) -> tuple[np.ndarray, float]:
    """Generate a smooth slope-bounded zero-mean periodic laser dimple `chi(y) in A_chi` on `Y = [0, 1)^2`."""
    dy = centers - 0.5
    c, s = np.cos(phi_rad), np.sin(phi_rad)
    u_par = c * dy[:, 0] + s * dy[:, 1]
    u_perp = -s * dy[:, 0] + c * dy[:, 1]
    # Effective radius rho0 matching desired cavity area fraction pi * rho0^2 = area_fraction
    rho0 = np.sqrt(area_fraction / np.pi)
    a_par = min(0.44, rho0 * np.sqrt(r_aspect))
    a_perp = min(0.44, rho0 / np.sqrt(r_aspect))
    rad2 = (u_par / max(a_par, 1e-4)) ** 2 + (u_perp / max(a_perp, 1e-4)) ** 2
    pocket = depth_dimless * np.exp(-(rad2 ** super_gaussian_p))
    f_cav = float(np.mean(rad2 <= 1.0))
    chi = pocket - np.mean(pocket)
    return chi, f_cav


def solve_periodic_cell_problem(
    h_bar: float,
    G0: np.ndarray,
    Vs: np.ndarray,
    Vbar: np.ndarray,
    chi_elem: np.ndarray,
    H_f: float,
    params: CarreauYasudaParams,
    L_slip_minus: float = 8.0e-9,
    mesh: dict[str, np.ndarray] | None = None,
    with_adjoint_modes: bool = True,
) -> dict[str, np.ndarray | float]:
    """Solve the nonlinear 2D periodic Reynolds-Carreau-BJS cell problem on `Y = [0, 1)^2`."""
    if mesh is None:
        mesh = build_periodic_torus_mesh(ny=16)
    G0 = np.asarray(G0, dtype=float).reshape(2)
    Vs = np.asarray(Vs, dtype=float).reshape(2)
    Vbar = np.asarray(Vbar, dtype=float).reshape(2)

    tris = mesh["triangles"]
    B = mesh["B"]
    areas = mesh["areas"]
    n_nodes = mesh["coords"].shape[0]
    n_elem = tris.shape[0]
    free_idx = np.arange(1, n_nodes, dtype=int)  # pin node 0 to fix additive constant

    h_Y, dM_ds = smooth_lower_bounded_gap(h_bar, chi_elem, H_f)
    ii = np.repeat(tris, 3, axis=1).ravel()
    jj = np.tile(tris, (1, 3)).ravel()

    w = np.zeros(n_nodes, dtype=float)
    for _ in range(20):
        grad_w = np.einsum("ea,ead->ed", w[tris], B)
        Q_el = np.zeros((n_elem, 2), dtype=float)
        A_el = np.zeros((n_elem, 2, 2), dtype=float)
        for e in range(n_elem):
            st = solve_film_flux_bjs(float(h_Y[e]), G0 + grad_w[e], Vs, params, 0.0, L_slip_minus)
            Q_el[e] = st["Q_tilde"] - 0.5 * h_Y[e] * Vs
            A_el[e] = st["A_mob"]

        # Weak residual R_i = -int_Y (Q_tilde - 0.5 h_Y Vs) . grad psi_i dy = 0, dR/dw = +int grad psi . A grad psi > 0
        el_res = -areas[:, None] * np.einsum("ead,ed->ea", B, Q_el)
        R_full = np.bincount(tris.ravel(), weights=el_res.ravel(), minlength=n_nodes)
        R_free = R_full[free_idx]
        if np.linalg.norm(R_free) <= 1e-12 * (1.0 + h_bar * np.linalg.norm(Vs)):
            break

        el_K = areas[:, None, None] * np.einsum("ead,edf,ebf->eab", B, A_el, B)
        K_full = sp.coo_matrix((el_K.ravel(), (ii, jj)), shape=(n_nodes, n_nodes)).tocsc()
        K_ff = K_full[free_idx][:, free_idx]
        dw = spla.spsolve(K_ff, R_free)
        w[free_idx] -= dw

    # Final element evaluation with exact sensitivities
    w = w - np.mean(w)
    grad_w = np.einsum("ea,ead->ed", w[tris], B)
    Q_tilde_el = np.zeros((n_elem, 2), dtype=float)
    A_el = np.zeros((n_elem, 2, 2), dtype=float)
    tau_plus_el = np.zeros((n_elem, 2), dtype=float)
    J_tau0_el = np.zeros((n_elem, 2, 2), dtype=float)
    dQ_dh_el = np.zeros((n_elem, 2), dtype=float)
    dtau0_dh_el = np.zeros((n_elem, 2), dtype=float)
    dQ_dth_el = np.zeros((n_elem, 2, 4), dtype=float)
    dtau0_dth_el = np.zeros((n_elem, 2, 4), dtype=float)

    for e in range(n_elem):
        G_loc = G0 + grad_w[e]
        st = solve_film_flux_bjs(
            float(h_Y[e]), G_loc, Vs, params, 0.0, L_slip_minus, with_sensitivities=with_adjoint_modes
        )
        Q_tilde_el[e] = st["Q_tilde"]
        A_el[e] = st["A_mob"]
        tau_plus_el[e] = st["tau0"] + 0.5 * h_Y[e] * G_loc
        J_tau0_el[e] = st["J_tau0_G"]
        if with_adjoint_modes:
            dQ_dh_el[e] = st["dQ_tilde_dh"]
            dtau0_dh_el[e] = st["dtau0_dh"]
            dQ_dth_el[e] = st["dQ_tilde_dtheta4"]
            dtau0_dth_el[e] = st["dtau0_dtheta4"]

    h_mean = float(np.sum(areas * h_Y))
    Q_hom = h_mean * Vbar + np.sum(areas[:, None] * (Q_tilde_el - 0.5 * h_Y[:, None] * Vs[None, :]), axis=0)
    tau_visc_plus_hom = np.sum(areas[:, None] * tau_plus_el, axis=0)

    result: dict[str, np.ndarray | float] = {
        "w": w,
        "grad_w": grad_w,
        "h_Y": h_Y,
        "Q_hom": Q_hom,
        "tau_visc_plus_hom": tau_visc_plus_hom,
    }

    if with_adjoint_modes:
        # Factorize the symmetric positive-definite cell stiffness matrix K_ff once
        el_K = areas[:, None, None] * np.einsum("ead,edf,ebf->eab", B, A_el, B)
        K_full = sp.coo_matrix((el_K.ravel(), (ii, jj)), shape=(n_nodes, n_nodes)).tocsc()
        lu = spla.splu(K_full[free_idx][:, free_idx])

        # Mode family 1: psi^(Q, beta) = dw / dG0_beta  (solves K_ff psi^(Q,beta) = -int grad psi . A e_beta dy)
        psi_Q = np.zeros((n_nodes, 2), dtype=float)
        # Mode family 2: psi^(tau+, beta) for wall-shear adjoint (J_tau0 + 0.5 h_Y I)^T e_beta
        psi_tau = np.zeros((n_nodes, 2), dtype=float)
        for beta in range(2):
            eb = np.zeros(2)
            eb[beta] = 1.0
            rhs_Q_el = -areas[:, None] * np.einsum("ead,ed->ea", B, A_el @ eb)
            rhs_Q = np.bincount(tris.ravel(), weights=rhs_Q_el.ravel(), minlength=n_nodes)
            psi_Q[free_idx, beta] = lu.solve(rhs_Q[free_idx])

            J_tp_T_eb = np.einsum("eji,j->ei", J_tau0_el, eb) + 0.5 * h_Y[:, None] * eb[None, :]
            rhs_t_el = areas[:, None] * np.einsum("ead,ed->ea", B, J_tp_T_eb)
            rhs_t = np.bincount(tris.ravel(), weights=rhs_t_el.ravel(), minlength=n_nodes)
            psi_tau[free_idx, beta] = lu.solve(rhs_t[free_idx])

        grad_psi_Q = np.einsum("eab,ead->ebd", psi_Q[tris], B)     # (n_elem, 2, 2): [e, beta, d]
        grad_psi_tau = np.einsum("eab,ead->ebd", psi_tau[tris], B)

        # Macroscopic tangent D_G Q_hom[:, beta] = int_Y (-A_el (e_beta + grad psi^(Q,beta))) dy
        D_G_Q = np.zeros((2, 2), dtype=float)
        for beta in range(2):
            eb = np.zeros(2)
            eb[beta] = 1.0
            tot_dir = eb[None, :] + grad_psi_Q[:, beta, :]
            D_G_Q[:, beta] = -np.sum(areas[:, None] * np.einsum("eij,ej->ei", A_el, tot_dir), axis=0)

        # Macroscopic sensitivities dQ_hom / dh_bar and dQ_hom / dtheta4 via four-mode adjoint back-solves
        # For any direction d in R^2: d . (dQ_hom / dtheta_k) = int_Y (d + grad(sum_b d_b psi^(Q,b))) . (dQ_tilde/dtheta_k)|_{w fixed} dy
        dQ_hom_dth = np.zeros((2, 4), dtype=float)
        dQ_hom_dhbar = np.sum(areas * dM_ds) * Vbar
        for alpha in range(2):
            ea = np.zeros(2)
            ea[alpha] = 1.0
            adj_dir = ea[None, :] + grad_psi_Q[:, alpha, :]  # (n_elem, 2)
            dQ_hom_dth[alpha, :] = np.sum(
                areas[:, None] * np.einsum("ed,edk->ek", adj_dir, dQ_dth_el), axis=0
            )
            dQ_hom_dhbar[alpha] += float(np.sum(
                areas * dM_ds * np.einsum("ed,ed->e", adj_dir, dQ_dh_el - 0.5 * Vs[None, :])
            ))

        dtau_plus_dth = np.zeros((2, 4), dtype=float)
        for alpha in range(2):
            grad_adj_t = grad_psi_tau[:, alpha, :]  # (n_elem, 2)
            dtau_plus_dth[alpha, :] = (
                np.sum(areas[:, None] * dtau0_dth_el[:, alpha, :], axis=0)
                - np.sum(areas[:, None] * np.einsum("ed,edk->ek", grad_adj_t, dQ_dth_el), axis=0)
            )

        result.update({
            "D_G_Q_hom": D_G_Q,
            "A_hom": -D_G_Q,
            "dQ_hom_dtheta4": dQ_hom_dth,
            "dQ_hom_dhbar": dQ_hom_dhbar,
            "dtau_plus_dtheta4": dtau_plus_dth,
            "psi_Q": psi_Q,
            "psi_tau": psi_tau,
            "dM_ds": dM_ds,
            "dQ_dh_el": dQ_dh_el,
            "dtau0_dh_el": dtau0_dh_el,
        })

    return result
