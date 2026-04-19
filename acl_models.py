"""
acl_models.py — Core physics models for the EUVL ACL simulator

All models rederived from the Claude Opus 4.7 engineering analysis:
- Angus–Jansen / Robertson cluster model for f_sp3(x_H)
- Phillips–Thorpe rigidity constraint on <Z_CC>
- Tauc cluster model for optical gap
- Henke/CXRO atomic scattering for EUV n,k
- Mott variable-range hopping for electrical
- PEB reaction-diffusion couplings
- Shelf-life aging via H erfc diffusion into PR bottom

Engineer-oriented inputs (process parameters) map to the underlying
physical x_H and film thickness.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.special import erfc

# ---------------------------------------------------------------
# Process → material mapping
# ---------------------------------------------------------------
def x_H_from_process(ch4_frac: float, bias_W: float, T_deposit_C: float) -> float:
    """
    Empirical mapping from PECVD process parameters to the H atomic fraction
    x_H in the deposited a-C:H film.

    Rationale / approximate scaling (Jacob–Möller 1993; Koidl 1990):
        - Higher CH4 fraction in the precursor → more H (polymer-like)
        - Higher bias power → more ion bombardment → sub-implantation, H loss
        - Higher substrate T → thermal H evolution, graphitization
    """
    # Baseline from feedstock chemistry (CH4 has high H/C, C2H2 low)
    x_H_feed = 0.10 + 0.45 * ch4_frac
    # Bias-induced H loss (bias 0-300W, monotonic)
    x_H = x_H_feed * np.exp(-bias_W / 220.0)
    # Thermal H desorption (moderate, kicks in above ~250C)
    x_H *= np.exp(-max(T_deposit_C - 200.0, 0) / 250.0)
    return float(np.clip(x_H, 0.02, 0.55))


# ---------------------------------------------------------------
# Composition and network statistics
# ---------------------------------------------------------------
def f_sp3(x_H: float | np.ndarray) -> np.ndarray:
    """sp3 fraction of C sites versus H content (Angus-Jansen-like)."""
    f3 = 0.30 + 1.9 * x_H * np.exp(-x_H / 0.22) * (1.0 - x_H / 0.60)
    return np.clip(f3, 0.05, 0.92)

def f_sp2(x_H):
    return 1.0 - f_sp3(x_H)

def mean_coordination(x_H):
    f3 = f_sp3(x_H); f2 = f_sp2(x_H)
    Z = 4 * f3 + 3 * f2
    Z_CC = Z - x_H / np.clip(1.0 - x_H, 1e-6, None)
    return Z, Z_CC

def cluster_size_M(x_H):
    """Robertson cluster size (fused 6-rings)."""
    f2 = f_sp2(x_H)
    return 40.0 * (f2 / 0.70) ** 2.5 * np.exp(-x_H / 0.15) + 0.8


# ---------------------------------------------------------------
# Mechanical
# ---------------------------------------------------------------
def young_modulus(x_H):
    f3 = f_sp3(x_H); f2 = f_sp2(x_H)
    return 1050.0 * f3 * (1 - x_H) ** 1.5 + 40.0 * f2 * (1 - x_H) ** 2

def bulk_modulus(x_H):
    _, Z_CC = mean_coordination(x_H)
    return 440.0 * np.clip((Z_CC - 2.4) / (4.0 - 2.4), 0, None) ** 1.5

def density(x_H):
    f3 = f_sp3(x_H); f2 = f_sp2(x_H)
    return 3.52 * f3 * (1 - x_H) + 2.25 * f2 * (1 - x_H) + 1.0 * x_H

def hardness(x_H):
    f3 = f_sp3(x_H)
    E = young_modulus(x_H)
    return E * (0.02 + 0.08 * f3 * (1.0 - x_H))

def residual_stress(x_H):
    """Compressive residual stress (+ = compressive, GPa)."""
    f3 = f_sp3(x_H)
    return np.clip(9.0 * f3 * (1.0 - x_H) - 0.5, 0.0, None)


# ---------------------------------------------------------------
# Optical (Tauc gap and EUV)
# ---------------------------------------------------------------
def tauc_gap(x_H):
    M = cluster_size_M(x_H)
    return 2.0 * 2.9 / np.sqrt(M)

def _euv_nk(x_H: float):
    """Henke-like n, k at 13.5 nm for a-C:H."""
    lam = 13.5e-9
    r_e = 2.8179403227e-15
    N_A = 6.02214076e23
    rho_kg = density(x_H) * 1e3
    Mbar = (1 - x_H) * 12.011e-3 + x_H * 1.008e-3
    n_atom = rho_kg * N_A / Mbar
    f1 = (1 - x_H) * 6.00 + x_H * 1.00
    f2 = (1 - x_H) * 1.01 + x_H * 0.0006
    delta = (n_atom / (2 * np.pi)) * r_e * lam ** 2 * f1
    beta  = (n_atom / (2 * np.pi)) * r_e * lam ** 2 * f2
    return delta, beta

def euv_absorption(x_H, thickness_nm: float):
    """Fraction of 13.5-nm EUV absorbed by an ACL of given thickness."""
    if np.isscalar(x_H):
        _, beta = _euv_nk(x_H)
        alpha = 4 * np.pi * beta / 13.5e-9
        return 1 - np.exp(-alpha * thickness_nm * 1e-9)
    else:
        return np.array([euv_absorption(x, thickness_nm) for x in x_H])

def euv_absorbance_per_nm(x_H):
    """Absorbance coefficient per nm at 13.5 nm."""
    if np.isscalar(x_H):
        _, beta = _euv_nk(x_H)
        return 4 * np.pi * beta / 13.5e-9 * 1e-9
    return np.array([euv_absorbance_per_nm(x) for x in x_H])


# ---------------------------------------------------------------
# Electrical
# ---------------------------------------------------------------
def conductivity(x_H, T=300.0):
    f2 = f_sp2(x_H)
    M = cluster_size_M(x_H)
    xi = 1.0 * (0.5 + 0.5 * f2) * np.exp(-x_H / 0.30)
    NEF = 1e21 * f2 / (M + 0.5)
    kB = 8.617e-5
    T0 = 18.0 / (kB * (NEF * 1e-21) * (xi ** 3) + 1e-9)
    return 1e3 * np.exp(-(T0 / T) ** 0.25)


# ---------------------------------------------------------------
# z-depth profile (Part 2)
# ---------------------------------------------------------------
def depth_profile(H_nm: float, x_H: float, phi_bulk_frac: float = 0.40,
                  lam_phi: float = 0.30, n_points: int = 200):
    """
    Returns z [nm], f_sp3(z), f_sp2/f_sp3(z), phi(z), E_g(z).
    z=0 at PR interface, z=-H at substrate.
    """
    z_nm = np.linspace(-H_nm, 0.0, n_points)
    zt = np.abs(z_nm) / H_nm
    # Subplantation network profile
    f_surf, f_bulk, f_mid, z_peak, w = 0.22, 0.28, 0.45, 0.35, 0.20
    base = f_surf + (f_bulk - f_surf) * zt
    peak = (f_mid - 0.5*(f_surf + f_bulk)) * np.exp(-((zt - z_peak) ** 2) / (2 * w ** 2))
    f3_net = base + peak
    # Global phi (C-H participation), surface-biased
    phi_g = x_H
    phi = phi_g * ((1 - phi_bulk_frac) * np.exp(-zt / lam_phi) + phi_bulk_frac)
    # Combined sp3
    f3_local = phi * 1.0 + (1 - phi) * f3_net
    f2_local = 1 - f3_local
    ratio = f2_local / np.clip(f3_local, 1e-6, None)
    # Local cluster size and Tauc
    M = 40.0 * (f2_local / 0.70) ** 2.5 * np.exp(-phi / 0.15) + 0.8
    Eg = 2.0 * 2.9 / np.sqrt(M)
    return z_nm, f3_local, ratio, phi, Eg


# ---------------------------------------------------------------
# Aging model (shelf-life): H diffusion from ACL into PR bottom
# ---------------------------------------------------------------
def sn_h_contamination(x_H, storage_days: float, y_mon_nm: float = 3.0):
    """
    Fraction of bottom-PR Sn-OH converted to Sn-H after storage_days,
    using semi-infinite erfc diffusion of H from ACL/PR interface.

    D_H at 298K in a-C:H: 1e-4 nm²/s scaled by (1+3·x_H).
    Reaction probability per encounter: ~0.3 (tunable).
    """
    x_H = np.asarray(x_H, dtype=float)
    D_H = 1e-4 * (1 + 3 * x_H)           # nm^2/s at ambient
    t_s = storage_days * 86400.0
    ell = np.sqrt(D_H * t_s + 1e-12)
    f = 0.3 * x_H * erfc(y_mon_nm / (2 * ell))
    return np.clip(f, 0.0, x_H)


# ---------------------------------------------------------------
# RLS (Resolution - LWR/LER - Sensitivity) trilemma
# ---------------------------------------------------------------
def rls_metrics(x_H, acl_thick_nm: float = 40.0,
                dose_mJ_cm2: float = 40.0,
                pitch_nm: float = 28.0,
                storage_days: float = 0.0):
    """
    Return resolution margin, LER σ, dose sensitivity, and aged values.

    σ_LER formulation (simplified Van Schoot / Wallow 2011):
        σ_LER² = σ_shot² + σ_blur² + σ_interface²
    with:
        σ_shot = 1 / (NILS · √N_ph_edge)
        N_ph_edge = photons per nm of edge (dose · pixel_area / E_ph)
        NILS = normalized image log-slope ≈ 2-4 at EUV
        σ_blur = l_SE / √n_π  (SE blur from ACL π electrons)
        σ_interf = interfacial roughness term

    Typical EUV values: σ_LER ~ 1.5-3.5 nm at 30-50 mJ/cm².
    """
    f2 = f_sp2(x_H)

    # --- Photon shot noise term (EUV) ---
    # Photons per nm² at wafer
    E_ph_J = 91.86 * 1.602e-19
    dose_J_per_nm2 = dose_mJ_cm2 * 1e-3 * 1e-14   # 1 mJ/cm² = 1e-17 J/nm²
    n_ph_per_nm2 = dose_J_per_nm2 / E_ph_J        # ~27 photons/nm² at 40 mJ/cm²
    # Active (absorbed) photons per blur volume:
    blur_area = np.pi * 3.0**2  # nm²
    absorption_eff = 0.30  # MOR absorption × quantum yield
    N_events = n_ph_per_nm2 * blur_area * absorption_eff
    NILS = 3.0
    # Shot-limited LER component
    sigma_shot = 3.0 / np.sqrt(max(N_events, 1.0))   # blur radius / sqrt(events)

    # --- Chemical stochastic floor (photoacid/radical distribution noise) ---
    # Represents molecular discreteness: typical ~0.8-1.2 nm
    # Amplified by H contamination from ACL (more H → more Sn-OH deactivation)
    # This is the dominant source for MOR at 30-50 mJ/cm²
    sigma_chem = 1.0 + 0.3 * (0.35 - min(dose_mJ_cm2/100.0, 0.35))
    sigma_chem *= (1.0 + 0.5 * x_H)   # more H → more molecular noise

    # --- SE blur from ACL ---
    l_SE = 2.0 * (0.5 + 1.5 * f2 * (1.0 - x_H))
    n_pi = 50.0 * f2 * (1.0 - x_H) + 5.0
    sigma_blur = l_SE / np.sqrt(n_pi)

    # --- Interface roughness contribution ---
    sigma_interf = 0.3 + 0.4 * f2 * (1.0 - x_H)

    sigma_LER_fresh = float(np.sqrt(sigma_shot**2 + sigma_blur**2 +
                                    sigma_interf**2 + sigma_chem**2))

    # --- Aging amplification ---
    sn_h = float(sn_h_contamination(x_H, storage_days))
    E_size_aged = dose_mJ_cm2 * (1 + 1.5 * sn_h)
    sigma_LER_aged = sigma_LER_fresh * (1 + 2.0 * sn_h)
    resolution_aged = pitch_nm / 2 - 3 * sigma_LER_aged

    return {
        "l_SE": float(l_SE),
        "sigma_shot": float(sigma_shot),
        "sigma_blur": float(sigma_blur),
        "sigma_interf": float(sigma_interf),
        "sigma_chem": float(sigma_chem),
        "sigma_LER_fresh": float(sigma_LER_fresh),
        "sigma_LER_aged":  float(sigma_LER_aged),
        "E_size_fresh":    float(dose_mJ_cm2),
        "E_size_aged":     float(E_size_aged),
        "E_size_drift_pct": float(100 * (E_size_aged / dose_mJ_cm2 - 1)),
        "resolution_margin": float(resolution_aged),
        "sn_h_contam":     float(sn_h),
    }


# ---------------------------------------------------------------
# PEB reaction-diffusion (simplified 1D, z-only)
# ---------------------------------------------------------------
def peb_dynamics(x_H_ACL: float, t_end_s: float = 60.0,
                 PR_thick_nm: float = 30.0, ACL_thick_nm: float = 40.0,
                 T_K: float = 370.0, dose_mJ_cm2: float = 40.0,
                 Nz: int = 180):
    """Run 1D PEB PDE; return z, snapshots."""
    z = np.linspace(-PR_thick_nm, ACL_thick_nm, Nz)
    dz = z[1] - z[0]
    # Initial
    C_SnOH = np.where(z < 0, 1.0, 0.0).astype(float)
    mu_PR = 0.015
    exposed = np.where(z < 0, np.exp(-mu_PR * (-z)), 0.0)
    C_OH = 0.3 * (dose_mJ_cm2 / 40.0) * exposed
    f3 = f_sp3(x_H_ACL); f2 = 1 - f3
    labile_frac = 0.3 * f2 + 0.15 * x_H_ACL
    nCH_per_C = x_H_ACL / (1 - x_H_ACL + 1e-9)
    C_CH = np.where(z > 0, labile_frac * nCH_per_C * np.exp(-z / 15.0), 0.0)
    D_SnOH, D_OH, D_CH = 1.0, 15.0, 0.3
    k_cond, k_quench, k_reduc = 0.015, 3.0, 2.0
    dt = 0.0005
    Nt = int(t_end_s / dt)
    save_every = max(1, Nt // 8)
    history = [(0.0, C_SnOH.copy(), C_OH.copy(), C_CH.copy())]
    for it in range(Nt):
        def lap(v):
            lv = np.zeros_like(v)
            lv[1:-1] = (v[:-2] - 2 * v[1:-1] + v[2:]) / dz**2
            lv[0]    = 2 * (v[1] - v[0]) / dz**2
            lv[-1]   = 2 * (v[-2] - v[-1]) / dz**2
            return lv
        r_cond = k_cond * C_SnOH**2 * (z < 0)
        r_quench = k_quench * C_OH * C_CH
        r_reduc = k_reduc * C_SnOH * C_CH * (z < 0)
        C_SnOH = np.clip(C_SnOH + dt*(D_SnOH*lap(C_SnOH) - 2*r_cond - r_reduc), 0, None)
        C_OH   = np.clip(C_OH   + dt*(D_OH*lap(C_OH)   - r_quench),             0, None)
        C_CH   = np.clip(C_CH   + dt*(D_CH*lap(C_CH)   - r_quench - r_reduc),   0, None)
        if it % save_every == 0:
            history.append((it*dt, C_SnOH.copy(), C_OH.copy(), C_CH.copy()))
    history.append((t_end_s, C_SnOH.copy(), C_OH.copy(), C_CH.copy()))
    return z, history


# ---------------------------------------------------------------
# Composite FOM (Figure of Merit) for optimization guidance
# ---------------------------------------------------------------
def composite_FOM(x_H, storage_days: float = 7.0):
    """
    Normalized figure of merit (0-1, higher=better).
    Combines mechanical, EUV absorption, low outgassing,
    shelf-life, low SE blur, and manufacturability penalty.
    """
    x_H = np.asarray(x_H, dtype=float)
    f3 = f_sp3(x_H)
    _, Z_CC = mean_coordination(x_H)
    rigidity = np.clip((Z_CC - 2.4) / (4.0 - 2.4), 0, 1)
    FOM_mech = np.clip(f3 / 0.42, 0, 1) * (0.4 + 0.6 * rigidity)

    # EUV absorption (normalized to its max, which occurs at x_H=0)
    abs_per_nm = euv_absorbance_per_nm(x_H)
    # reference at x_H=0
    abs_ref = euv_absorbance_per_nm(np.array([0.0]))[0]
    FOM_abs = abs_per_nm / abs_ref

    # Low outgassing
    outgas = 0.4 * x_H ** 1.2 + 0.1 * x_H * (1 - f3)
    outgas_ref = 0.4 * 0.55 ** 1.2 + 0.1 * 0.55 * (1 - f_sp3(0.55))
    FOM_outgas = 1 - outgas / outgas_ref

    # Shelf-life
    f_contam = sn_h_contamination(x_H, storage_days)
    FOM_shelf = np.exp(-f_contam / 0.03)

    # Low SE blur
    SE_blur = (0.5 + 0.5 * (1 - f3)) * (1.0 - 0.4 * x_H)
    FOM_SE = np.clip(1 - SE_blur / np.max(SE_blur) if SE_blur.size > 1 else 
                     1 - SE_blur / 1.5, 0, 1) if SE_blur.size > 1 else \
             np.clip(1 - SE_blur / 1.5, 0, 1)

    # Manufacturability (PECVD limit)
    manu = 1.0 / (1.0 + np.exp(-(x_H - 0.08) / 0.015))

    w_mech, w_abs, w_og, w_shelf, w_se, w_manu = 0.25, 0.15, 0.12, 0.23, 0.10, 0.15
    total = (w_mech*FOM_mech + w_abs*FOM_abs + w_og*FOM_outgas +
             w_shelf*FOM_shelf + w_se*FOM_SE + w_manu*manu)
    return {
        "mech": FOM_mech, "abs": FOM_abs, "outgas": FOM_outgas,
        "shelf": FOM_shelf, "se": FOM_SE, "manu": manu,
        "total": total
    }
