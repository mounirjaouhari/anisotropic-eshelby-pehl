"""Depth-stratified orthotropic conewise tension-compression osmotic Biot poroelasticity
(Wan, Guo & Mow 2010; Holmes & Mow 1990; Mow et al. 1980) and Ateshian (2009) mixed load-sharing
friction and unilateral cavitation Reynolds coupling (Section 2, Eqs. 1--10; Claims `CB-01`, `CB-07`, `CB-08`).

Unit convention (distinguishing Mow hydraulic permeability from geometric Darcy permeability):
  - `k0_mow` is Mow's hydraulic permeability `k_hyd = K_Darcy / eta_int` in `[m^4 N^-1 s^-1]`
    (`2.519e-15 m^4 N^-1 s^-1` healthy, Holmes & Mow 1990, p. 1152; `7.5e-15 m^4 N^-1 s^-1` is an
    assumed osteoarthritic degradation scenario, not a tabulated measurement).
  - Intrinsic geometric Darcy permeability is `K_Darcy = k0_mow * eta_int` in `[m^2]`
    (`2.519e-18 m^2`, i.e., `sqrt(K_Darcy) ~ 1.6 nm`).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StratifiedCartilageParams:
    """Three-zone (SZ / MZ / DZ) orthotropic osmotic cartilage parameters (Wan, Guo & Mow 2010 Table 1)."""
    thickness_m: float = 2.0e-3            # Total cartilage thickness (0.3 SZ + 1.2 MZ + 0.5 DZ) [m]
    H_A_zones_Pa: tuple[float, float, float] = (1.0e6, 1.0e6, 1.2e6)   # Vertical compressive moduli (SZ, MZ, DZ) [Pa]
    E_tens_AP_Pa: tuple[float, float, float] = (10.8e6, 1.0e6, 0.4e6)   # Split-line tensile moduli (SZ, MZ, DZ) [Pa]
    E_tens_ML_Pa: tuple[float, float, float] = (3.8e6, 1.0e6, 0.4e6)    # Transverse tensile moduli (SZ, MZ, DZ) [Pa]
    phi_f0_zones: tuple[float, float, float] = (0.75, 0.80, 0.65)       # Fluid porosities (Wan et al. Table 1) [-]
    c_FCD0_zones_mol_m3: tuple[float, float, float] = (120.0, 250.0, 200.0)  # Fixed charge density [mol/m^3 = uEq/mL]
    k0_mow: float = 2.519e-15              # Mow hydraulic permeability K_Darcy/eta_int (Holmes & Mow 1990, p. 1152) [m^4/(N.s)]
    eta_int: float = 1.0e-3                # Interstitial water viscosity [Pa.s]
    M_k: float = 4.638                     # Holmes & Mow (1990, Fig. 3) permeability compaction exponent [-]
    c_ext_mol_m3: float = 150.0            # Physiological 0.15 M NaCl bath [mol/m^3]
    phi_osm: float = 0.90                  # Donnan osmotic coefficient (Wan et al. 2010 Eq. 1) [-]
    RT_gas: float = 8.31446 * 310.15       # R * T at 37 C [J/mol]
    c0_storage: float = 1.0e-10            # Specific storage regularization [Pa^-1]

    @property
    def K0_darcy_m2(self) -> float:
        """Intrinsic geometric Darcy permeability `K_0 = k0_mow * eta_int` in `[m^2]`."""
        return float(self.k0_mow * self.eta_int)

    @property
    def surface_solidity(self) -> float:
        """Superficial-zone solid volume fraction `varphi_cart^s = 1 - phi_f0(SZ)` (Ateshian 2009 Eq. 7)."""
        return float(1.0 - self.phi_f0_zones[0])

    @classmethod
    def osteoarthritic(cls) -> "StratifiedCartilageParams":
        """Assumed osteoarthritic degradation scenario (SZ collagen fibrillation, GAG/FCD loss, elevated k0).

        These values are modelling assumptions of this study; they are not taken from Wan, Guo & Mow (2010),
        whose Table 1 reports healthy tissue only.
        """
        return cls(
            thickness_m=1.8e-3,
            H_A_zones_Pa=(0.42e6, 0.55e6, 0.85e6),
            E_tens_AP_Pa=(2.6e6, 0.65e6, 0.35e6),
            E_tens_ML_Pa=(1.4e6, 0.65e6, 0.35e6),
            phi_f0_zones=(0.82, 0.84, 0.70),
            c_FCD0_zones_mol_m3=(45.0, 105.0, 110.0),
            k0_mow=7.5e-15,
            M_k=3.8,
        )


def zone_profiles(z_norm: np.ndarray, p: StratifiedCartilageParams) -> dict[str, np.ndarray]:
    """Evaluate smooth SZ (0.85..1), MZ (0.25..0.85), DZ (0..0.25) depth profiles on `z_norm in [0, 1]`."""
    zn = np.asarray(z_norm, dtype=float)
    # Smooth sigmoidal transitions of width 0.04 around z=0.25 (DZ/MZ) and z=0.85 (MZ/SZ)
    w_dz = 0.5 * (1.0 - np.tanh((zn - 0.25) / 0.04))
    w_sz = 0.5 * (1.0 + np.tanh((zn - 0.85) / 0.04))
    w_mz = np.maximum(0.0, 1.0 - w_dz - w_sz)

    def blend(vals: tuple[float, float, float]) -> np.ndarray:
        return vals[0] * w_sz + vals[1] * w_mz + vals[2] * w_dz

    return {
        "H_A": blend(p.H_A_zones_Pa),
        "E_tens_AP": blend(p.E_tens_AP_Pa),
        "E_tens_ML": blend(p.E_tens_ML_Pa),
        "phi_f0": blend(p.phi_f0_zones),
        "c_FCD0": blend(p.c_FCD0_zones_mol_m3),
    }


def donnan_osmotic_pressure(
    e_vol: np.ndarray | float,
    p: StratifiedCartilageParams,
    phi_f0: np.ndarray | float | None = None,
    c_fcd0: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pi_osm(e_vol), d_pi_osm/d_e_vol)` where `d_pi_osm/d_e_vol = -Pi_Donnan <= 0`."""
    ev = np.asarray(e_vol, dtype=float)
    pf = np.asarray(p.phi_f0_zones[1] if phi_f0 is None else phi_f0, dtype=float)
    cf0 = np.asarray(p.c_FCD0_zones_mol_m3[1] if c_fcd0 is None else c_fcd0, dtype=float)
    denom = np.maximum(pf + ev, 0.08)
    c_fcd = cf0 * (pf / denom)
    rad = np.sqrt(c_fcd ** 2 + 4.0 * (p.c_ext_mol_m3 ** 2))
    pi_osm = p.phi_osm * p.RT_gas * (rad - 2.0 * p.c_ext_mol_m3)
    dpi_dev = -p.phi_osm * p.RT_gas * (c_fcd ** 2) / (denom * rad)
    return pi_osm, dpi_dev


def holmes_mow_hydraulic_permeability(
    e_vol: np.ndarray | float,
    p: StratifiedCartilageParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(k_hyd(e_vol), dk_hyd/de_vol)` in Mow units `[m^4 / (N.s)]` (`q_Darcy = -k_hyd * grad p_p`)."""
    ev = np.asarray(e_vol, dtype=float)
    k_hyd = p.k0_mow * np.exp(p.M_k * ev)
    return k_hyd, p.M_k * k_hyd


def conewise_fibril_tension_stress(eps_tangent: np.ndarray | float, E_fib: np.ndarray | float, eps_reg: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Smooth C^2 conewise linear tension-only collagen reinforcement (Soltz & Ateshian 2000; Wan et al. 2010)."""
    ep = np.asarray(eps_tangent, dtype=float)
    pos = 0.5 * (ep + np.sqrt(ep ** 2 + eps_reg ** 2))
    dpos = 0.5 * (1.0 + ep / np.sqrt(ep ** 2 + eps_reg ** 2))
    return E_fib * pos, E_fib * dpos


def mixed_contact_indicator(
    h_bar: np.ndarray | float,
    h_boundary: float = 0.45e-6,
    sigma_mix: float = 0.32e-6,
    eps_smooth: float = 0.02e-6,
) -> np.ndarray:
    """Smooth C^infinity Stribeck / Greenwood-Williamson mixed-lubrication solid contact indicator
    `chi_mix(h_bar) in (0, 1]` weighting Ateshian's solid load-sharing term `varphi_ss * p_0`.

    Satisfies `chi_mix ~ 1` in boundary contact (`h_bar <= h_boundary`) and decays as a Gaussian
    summit-overlap tail `exp(-((h_bar - h_boundary)_+ / sigma_mix)^2) -> 0` under full fluid-film
    separation (`h_bar >> 3 * sigma_rms = 0.68 um`), preventing unphysical dry Coulomb friction
    across a continuous liquid film.
    """
    h = np.asarray(h_bar, dtype=np.result_type(np.asarray(h_bar).dtype, float))
    dh = h - h_boundary
    pos = 0.5 * (dh + np.sqrt(dh ** 2 + eps_smooth ** 2))
    return np.exp(-((pos / sigma_mix) ** 2))


def ateshian_load_sharing_friction(
    p0: np.ndarray,
    p_asp: np.ndarray,
    tau_visc_mag: np.ndarray,
    dA: float,
    mu_eq: float,
    varphi_cart_s: float,
    f_cavity_area: float,
    h_bar: np.ndarray | float = 0.35e-6,
) -> dict[str, float]:
    """Evaluate Ateshian (2009, Eq. 7-9) interstitial fluid load support `W^p / W` and mixed-regime `mu_eff`."""
    varphi_ss = varphi_cart_s * (1.0 - np.clip(f_cavity_area, 0.0, 0.95))
    chi_mix = mixed_contact_indicator(h_bar)
    p0_pos = np.maximum(p0, 0.0)
    W_fluid = float(np.sum(p0_pos) * dA)
    W_asp = float(np.sum(p_asp) * dA)
    W_tot = max(W_fluid + W_asp, 1e-12)
    fluid_load_support = W_fluid / W_tot
    # Mixed-regime tangential friction = viscous shear + mu_eq * (varphi_ss * chi_mix(h_bar) * p0 + p_asp)
    F_visc = float(np.sum(tau_visc_mag) * dA)
    F_bound = mu_eq * float(np.sum(varphi_ss * chi_mix * p0_pos + p_asp) * dA)
    mu_eff = (F_visc + F_bound) / W_tot
    return {
        "W_fluid_N": W_fluid,
        "W_asp_N": W_asp,
        "W_tot_N": W_tot,
        "fluid_load_support": fluid_load_support,
        "varphi_ss": float(varphi_ss),
        "mu_eff": float(mu_eff),
        "mu_visc_share": float(F_visc / W_tot),
        "mu_boundary_share": float(F_bound / W_tot),
    }


def migrating_contact_peclet(V_slide: float, a_contact: float, p: StratifiedCartilageParams) -> float:
    """Ateshian (2009, p. 1170) migrating-contact Peclet number `Pe = V * a / (H_A * k0_mow)`."""
    H_eff = float(np.mean(p.H_A_zones_Pa))
    return float(abs(V_slide) * a_contact / (H_eff * p.k0_mow))


def moreau_yosida_cavitation(p0: np.ndarray | float, eps_cav: float, delta_reg: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Smooth Moreau-Yosida cavitation penalty `C_eps(p0) = -(1/eps_cav) * (-p0)_+` (`C_eps <= 0`, `C_eps' >= 0`).

    In the weak Reynolds equation tested against `q0`, the penalized cavitation term `-C_eps(p0) * q0`
    contributes `+(1/eps_cav) * [(-p0)_+]^2 >= 0` when tested with `q0 = p0`, preserving strict coercivity
    and discrete Clausius-Duhem passivity while driving negative pressures toward zero as `eps_cav -> 0^+`.
    """
    p = np.asarray(p0, dtype=float)
    s = -p
    pos_smooth = 0.5 * (s + np.sqrt(s ** 2 + delta_reg ** 2)) - 0.5 * delta_reg
    dpos_dp = -0.5 * (1.0 + s / np.sqrt(s ** 2 + delta_reg ** 2))
    C_val = -(1.0 / eps_cav) * pos_smooth   # <= 0 when p < 0, ~ 0 when p > 0
    dC_dp = -(1.0 / eps_cav) * dpos_dp      # >= 0 everywhere (+1/eps_cav when p << 0)
    return C_val, dC_dp
