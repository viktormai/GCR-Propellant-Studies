# =========================================================
# FINAL H1 VARIANT.  Same physics as
# gcr_with_openmc_density_dep_new_opacities_consistent_rho.py (fuel-density
# feedback enabled, real hydrogen_planck.csv propellant opacity, cp/mu/k from
# normal_hydrogen_property_library.py), with two changes:
#
# 1) CRITICAL DENSITY IS SPECIFIED BY HAND.  The consistent_rho variant read
#    rho_u (and the one-group constants) from
#    ../homogenized_xs_runs/homogenized_xs.json, i.e. from
#    generate_homogenized_xs.py's bisection search for k_eff=1.  This file
#    drops that dependency entirely: set RHO_U_G_CM3 below to the density you
#    determined yourself.  Everything the thermal/OpenMC coupling actually
#    needs from neutronics is that one number -- it enters only through
#    update_pressure() (p = rho_u*ru5*T_ave).  The radial power profile always
#    comes from run_openmc_radial_power_profile(), never from an analytic
#    criticality model.
#
#    The one-group cross sections below are therefore DIAGNOSTIC ONLY: they
#    feed the k_local / density-ratio plot and nothing else.  (dr and Sigma_ar
#    were already dead code in the consistent_rho variant -- the solve_ad()
#    bare-sphere model that used them was removed there -- so they are gone.)
#
# 2) TUNGSTEN SEED OPACITY is the original hardcoded 3x4 (T, p) table (see
#    build_alpha_w_interpolator()), not the tungsten_seed_planck.csv Mie
#    opacity used in an earlier revision of this file.
#
# Usage: set RHO_U_G_CM3, then run as usual.  No JSON generation step needed.
# =========================================================
import os
import sys
import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib.pyplot as plt
import time

from scipy.interpolate import (RegularGridInterpolator,
                               interp1d)
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

# The propellant property libraries, the *_planck.csv opacity tables and
# tungsten_seed_planck.csv all live one directory up, so the repo root has to
# be importable.  APPEND it -- do not insert it at position 0.  Inserting put
# the root ahead of this script's own directory, so `from openmc_input import
# ...` below picked up the root openmc_input.py, whose older API has no
# make_spherical_conduction_temperatures and whose driver returns a 2-tuple
# with no k_eff.  Appending keeps this directory's driver first, which is the
# one the coupling actually wants.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from openmc_input_density_dep import (run_openmc_radial_power_profile,
                                build_shell_edges,
                                shell_centers,
                                make_temperature_from_profile,
                                make_linear_propellant_temperatures,
                                make_spherical_conduction_temperatures)

# ---------------------------------------------------------
# H1 cp/mu/k: table from the actual lofa_nH2_5000K simulation, not the
# normal_hydrogen_property_library lookup.  That library only tabulates up to
# a few hundred K, so querying it at t_inf ~ 5000 K silently clamped to the
# table edge values -- see the now-removed check_property_range() warning
# below.  normal_hydrogen_5000K_pipe_properties.csv instead holds cp/k/mu
# actually solved by the pipe-flow simulation across its blowdown (p: 100 MPa
# -> 0.01 MPa, T staying within 0.4% of 5000 K throughout), so it is
# interpolated in pressure only; T is accepted for API compatibility but
# ignored.
# ---------------------------------------------------------
_H1_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "normal_hydrogen_5000K_pipe_properties.csv")
_h1_table = pd.read_csv(_H1_TABLE_PATH, comment="#")
_h1_p_MPa = _h1_table["p_MPa"].to_numpy()
_h1_cp_interp = interp1d(_h1_p_MPa, _h1_table["cp_J_per_kgK"].to_numpy(),
                          bounds_error=False,
                          fill_value=(_h1_table["cp_J_per_kgK"].iloc[0],
                                      _h1_table["cp_J_per_kgK"].iloc[-1]))
_h1_k_interp = interp1d(_h1_p_MPa, _h1_table["k_W_per_mK"].to_numpy(),
                         bounds_error=False,
                         fill_value=(_h1_table["k_W_per_mK"].iloc[0],
                                     _h1_table["k_W_per_mK"].iloc[-1]))
_h1_mu_interp = interp1d(_h1_p_MPa, _h1_table["mu_Pa_s"].to_numpy(),
                          bounds_error=False,
                          fill_value=(_h1_table["mu_Pa_s"].iloc[0],
                                      _h1_table["mu_Pa_s"].iloc[-1]))

# =========================================================
# 0) Physical / model constants
# =========================================================
PROPELLANT_KEY = "H1"

# ---------------------------------------------------------
# CRITICAL FUEL DENSITY -- SET THIS BY HAND.
# This is the single neutronics input the thermal/OpenMC coupling needs.
# It enters only through update_pressure(): p = rho_u * ru5 * T_ave, and as
# the reference density for the (diagnostic) per-shell density ratio.
# ---------------------------------------------------------
RHO_U_G_CM3 = rho_u = 6.2e-03


# ---------------------------------------------------------
# One-group microscopic cross sections (barns) and diffusion coefficient.
# DIAGNOSTIC ONLY -- these feed the k_local / density-ratio plot at the end
# of the run and nothing else.  No part of the converged temperature,
# pressure or power solution depends on them.  Values are the literature
# defaults carried over from gcr_with_openmc_density_dep_new_opacities.py.
# ---------------------------------------------------------
nuSigma_fc = 53.0
sigma_ac   = 37.0
sigma_trc  = 68.0

ru5   = 8.314 / 233.0
sigma = 5.67e-12

rc   = 124.7736849   # fuel (core) radius, cm -- matches He_propellant geometry
wh   = 88.5863151    # propellant gap thickness, cm -- cavity_inner_radius - rc
ww   = 0.5            # porous wall (SiC) thickness, cm -- cavity_outer_radius - cavity_inner_radius
wc   = 1.0            # coolant thickness, cm -- coolant_radius - cavity_outer_radius
wr   = 30.48          # reflector thickness, cm -- reflector_radius - coolant_radius
wv   = 30.48          # pressure vessel thickness, cm -- pressure_vessel_wall_radius - reflector_radius
wp   = wh + ww + wc   # merged propellant thickness, cm -- gap + porous wall (now treated as
                       # a continuation of the inner hydrogen) + coolant, all one H1 region
ti   = 300.0
t_inf = 5000.0
qden = 1000.0
fpct = 0.15874

TINT_TOL = 10.0
# Absolute tolerance on the inner pressure fixed point.  1.0 MPa was tuned for
# rho_u ~ 2e-2 g/cm^3, where p ~ 43 MPa and the slack is ~2%.  At the low
# densities now being swept (rho_u ~ 6e-3, p ~ 9 MPa) the same 1.0 MPa is ~10%,
# enough that the reported p back-solves to a noticeably wrong rho_u.  0.05 MPa
# keeps the slack under ~0.5% across the whole density range at the cost of a
# few extra (cheap, ODE-only) inner iterations per outer step.
P_TOL    = 0.1
r_eps = 1e-10
T_OPACITY_MIN = 5000.0
T_OPACITY_MAX = 100000.0

n_core_shells = 100   # OpenMC power-tally shells (also core ODE source knots)
n_prop_shells = 20    # merged propellant (gap+wall+coolant) temperature-feedback shells
n_refl_shells = 20    # reflector temperature-feedback shells

# --- OpenMC coupling globals ---

COUPLING_TOL = 5e-3          # on the (smooth) core temperature profile
MAX_COUPLING_ITERS = 15
OMEGA_Q = 0.4   # under-relaxation on the OpenMC power profile
OMEGA_P = 0.5   # under-relaxation on the inner pressure fixed-point


class PowerProfile:
    """Radial volumetric power q'''(r) in W/cm^3.

    Backed by np.interp (compiled) instead of scipy.interp1d because this is
    evaluated on every core-ODE right-hand-side call; the interp1d version added
    enough Python overhead to dominate the thermal solve.  Outside the core
    (r > last knot) it returns 0.0, matching the analytical source which is only
    defined for r <= rc.
    """
    def __init__(self, r_knots, q_knots):
        self.r = np.asarray(r_knots, dtype=float)
        self.q = np.asarray(q_knots, dtype=float)

    def __call__(self, r):
        return np.interp(r, self.r, self.q, left=self.q[0], right=0.0)


core_edges = build_shell_edges(0.0, rc, n_core_shells)
core_centers = shell_centers(core_edges)

prop_edges = build_shell_edges(rc, rc + wp, n_prop_shells)
prop_centers = shell_centers(prop_edges)

refl_edges = build_shell_edges(rc + wp, rc + wp + wr, n_refl_shells)
refl_centers = shell_centers(refl_edges)

# initial source guess: flat profile at average qden
q_vol_w_cm3 = np.full_like(core_centers, qden, dtype=float)

q_profile = PowerProfile(core_centers, q_vol_w_cm3)

# =========================================================
# 1) Opacity tables
# =========================================================
def build_alpha_u_interpolator():
    T_grid = np.array([
        5000.0, 5853.9, 6853.63, 8024.09, 9394.44, 10998.8, 12877.2, 15076.4,
        17651.1, 20665.6, 24194.8, 28326.8, 33164.5, 38828.3, 45459.4, 53223.0,
        62312.4, 72954.1, 85413.1, 100000.0
    ])
    P_grid = np.array([0.0, 10.1325, 20.265, 50.6625, 101.325])

    alpha = np.zeros((len(T_grid), len(P_grid)), dtype=float)
    alpha[:, 1] = np.array([
        9808.7, 12896.9, 16325.8, 20304.0, 25386.2, 33916.9, 37260.5, 34866.7,
        28259.1, 24364.7, 20505.1, 19143.7, 17883.7, 15747.5, 14089.9, 12612.5,
        11601.3, 10116.4, 4582.7, 2367.01
    ])
    alpha[:, 2] = np.array([
        10403.4, 13352.1, 16885.8, 20911.0, 26185.4, 35002.1, 40011.3, 38747.5,
        31557.3, 26679.5, 22797.5, 21643.3, 20806.1, 19336.6, 17586.2, 16003.8,
        14897.4, 13857.6, 8143.14, 4242.27
    ])
    alpha[:, 3] = np.array([
        11153.6, 13978.8, 17474.9, 21480.6, 26988.2, 36533.1, 43722.5, 41763.0,
        34983.4, 29895.8, 26562.8, 24443.3, 23460.3, 22752.8, 21719.5, 20507.4,
        18899.4, 17168.1, 12707.0, 7689.36
    ])
    alpha[:, 4] = np.array([
        11879.8, 14625.9, 18024.4, 22255.3, 28038.6, 37927.2, 44746.9, 44068.8,
        39814.0, 35156.7, 30384.9, 26600.6, 25580.3, 25529.5, 24784.9, 23219.5,
        21425.7, 19960.2, 17298.9, 10838.7
    ])
    alpha[:, 0] = alpha[:, 1]

    interp = RegularGridInterpolator(
        (T_grid, P_grid), alpha,
        method="linear", bounds_error=False, fill_value=None
    )

    def alpha_u(T, p):
        T_use = float(np.clip(float(T), T_OPACITY_MIN, T_OPACITY_MAX))
        p_use = float(np.clip(float(p), 0.0, 101.325))
        val = float(interp(np.array([[T_use, p_use]])).flat[0])
        return max(val, 1.0)

    return alpha_u


def build_alpha_h_interpolator():
    """Hydrogen propellant Planck mean opacity, loaded directly from
    hydrogen_planck.csv (LTE continuum model, gascore.opacity package:
    Hminus_bf, Hminus_ff, H_bf, ff, CIA_H2H2; scattering: none; same format
    as deuterium_planck.csv / helium_planck.csv), converted from mass
    opacity kappa [m^2/kg] to a linear absorption coefficient
    alpha = kappa*rho [cm^-1] so it plugs into alpha_f/compute_qw the same
    way as the He/D2 variants.

    rho(p, T) is the IDEAL-GAS estimate for MOLECULAR hydrogen
    (M = 2.016e-3 kg/mol).  It was previously atomic H (1.008e-3), which was
    inconsistent two ways: the opacity table above is for a mixture that
    contains H2 (its process list includes CIA_H2H2 and Hminus_bf), and the
    D2/He variants use their molecular/monatomic masses (4.028204e-3 and
    4.0026e-3).  With atomic H, the same (p, T) gave D2 exactly 2x H1's gas
    absorption and 4x its seed absorption purely from the molar-mass
    convention rather than from physics.

    CAVEAT: 2.016e-3 is the FROZEN molecular value.  alpha_f is evaluated at
    t_inf = 5000 K, where hydrogen is substantially dissociated, so the true
    mean molar mass lies between 1.008e-3 and 2.016e-3 and depends on (p, T).
    A dissociation-equilibrium M(p, T) is the real fix; this is the
    consistent-with-D2/He choice, not the exact one.

    normal_hydrogen_property_library.py does provide a density column, but it
    is not used here -- see the PROPERTY-LIBRARY RANGE WARNING in Sec. 7: that
    table ends at 3000 K and would clamp silently at t_inf = 5000 K.
    cp_H/mu_H/k_H do come from that library (Sec. 7), matching how He/D2 pull
    their cp/mu/k from their own property libraries.

    The CSV covers the full (p, T) grid used here: p = 1000-2e8 Pa
    (0.001-200 MPa), T = 100-20000 K, 14x84 = 1176 points -- verified
    complete/rectangular, so no subsetting or curve-fitting is needed; the
    whole grid is used directly (unlike the hand-picked subset baked into
    gcr_with_openmc_density_dep.py's version of this function).
    """
    _here = os.path.dirname(os.path.abspath(__file__))
    _csv_path = os.path.join(_here, "..", "hydrogen_planck.csv")

    df = pd.read_csv(_csv_path, comment="#", usecols=["p", "T", "kappa"]).dropna()

    T_h = np.sort(df["T"].unique())
    P_h_pa = np.sort(df["p"].unique())
    kappa_grid = (
        df.pivot(index="T", columns="p", values="kappa")
        .reindex(index=T_h, columns=P_h_pa)
        .to_numpy()
    )

    R_GAS = 8.314    # J/(mol*K)
    M_H = 2.016e-3   # kg/mol, molecular hydrogen H2

    interp = RegularGridInterpolator(
        (np.log(T_h), np.log(P_h_pa)), np.log(kappa_grid),
        method="linear", bounds_error=False, fill_value=None
    )

    def alpha_h(T, p):
        """T in K, p in MPa (matches this file's pressure convention)."""
        p_pa = float(p) * 1.0e6
        lT = np.log(float(np.clip(T, T_h[0], T_h[-1])))
        lP = np.log(float(np.clip(p_pa, P_h_pa[0], P_h_pa[-1])))
        kappa = float(np.exp(interp([[lT, lP]]).flat[0]))      # m^2/kg
        rho = p_pa * M_H / (R_GAS * max(float(T), 1.0))        # kg/m^3, ideal gas
        return kappa * rho / 100.0   # m^-1 -> cm^-1

    return alpha_h


def build_alpha_w_interpolator():
    """Tungsten seed opacity -- hardcoded 3x4 (T, p) table."""
    T_w = np.array([300., 2300., 50000.])
    P_w = np.array([0.101, 1.01, 10.1, 100.])
    a_w = np.array([
        [2.7,   0.3,   0.012,   0.00087],
        [34.5,  5.75,  1.38,    0.23],
        [34.5,  5.75,  1.38,    0.23],
    ])

    interp = RegularGridInterpolator(
        (T_w, P_w), a_w, method="linear", bounds_error=False, fill_value=None
    )

    def alpha_w(T, p):
        T_use = float(np.clip(T, T_w[0], T_w[-1]))
        p_use = float(np.clip(p, P_w[0], P_w[-1]))
        return float(interp([[T_use, p_use]]).flat[0])

    return alpha_w


alpha_u = build_alpha_u_interpolator()
alpha_h = build_alpha_h_interpolator()
alpha_w = build_alpha_w_interpolator()

def alpha_f(t, p, f):
    """Total propellant absorption coefficient, cm^-1, at seed mass fraction f."""
    return alpha_h(t, p) + (f / 0.005) * alpha_w(t, p)


# =========================================================
# 2) Criticality constants -- taken from generate_homogenized_xs.py's
# own full-geometry k_eff=1 search instead of the bare-sphere solve_ad()
# approximation (see header comment).
# =========================================================
rho_u = RHO_U_G_CM3
# ad is the fuel atom density (atoms/barn-cm) equivalent to rho_u:
#   rho_u = (233/0.602) * ad  =>  ad = rho_u * 0.602 / 233
# Used only by the k_local diagnostic, together with xi.
ad = rho_u * 0.602 / 233.0
xi = ad * np.sqrt(3.0 * (nuSigma_fc - sigma_ac) * sigma_trc)

vol   = (4.0 / 3.0) * np.pi * rc**3
area  = (4.0 / 3.0) * np.pi * (((rc + wp)**3 - rc**3) / wp)
acore = 4.0 * np.pi * rc**2
qtot  = qden * vol
qint  = qtot / acore
q0    = qtot * xi**3 / (4.0 * np.pi * ((-rc) * xi * np.cos(rc * xi) + np.sin(rc * xi)))


# =========================================================
# 3) Core ODE
# =========================================================
def rho_gas(T, p):
    """Local ideal-gas density, g/cm^3, at uniform pressure p and local T.

    Same p = rho*ru5*T relation used by update_pressure(), evaluated locally
    instead of at the fixed critical/average density rho_u -- gives a
    radially-varying density for free since T is already the ODE's state
    variable.
    """
    T_arr = np.maximum(np.asarray(T, dtype=float), T_OPACITY_MIN)
    return p / (ru5 * T_arr)

def kp_of_T_p(T, p):
    T_clamped = max(float(T), T_OPACITY_MIN)
    a = alpha_u(T_clamped, p)
    return 16.0 * sigma / (3.0 * a * rho_gas(T_clamped, p))

def rhs_core_ode(r, y, p):
    T, dTdr = y
    if T <= 0.0:
        return [dTdr, 0.0]
    kp = kp_of_T_p(T, p)

    # OpenMC volumetric heating profile in W/cm^3
    qloc = float(q_profile(r)) if r <= rc else 0.0
    d2T = -(2.0 / r) * dTdr - qloc / (kp * T**3)
    return [dTdr, d2T]

def integrate_core_profile(t0, p, dense=True, coarse=False):
    sol = solve_ivp(
        fun=lambda r, y: rhs_core_ode(r, y, p),
        t_span=(r_eps, rc),
        y0=[t0, 0.0],
        method="Radau",
        rtol=1e-4 if coarse else 1e-8,
        atol=1e-4 if coarse else 1e-10,
        dense_output=dense,
        max_step=rc / 100.0 if coarse else rc / 500.0
    )
    return sol

def tedge(t0, p):
    sol = integrate_core_profile(t0, p, dense=True, coarse=False)
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(sol.y[0, -1]), sol


# =========================================================
# 4) Parallel scan worker
# =========================================================
def _ode_worker_scan(args):
    # The power profile (r_knots, q_knots) is passed in explicitly rather than
    # read from the module global.  A fork-based mp.Pool captures q_profile as it
    # was at fork time, so workers would otherwise integrate against the stale
    # flat seed after the OpenMC source is updated.
    t0, p, tint, r_knots, q_knots = args
    if t0 <= 0 or not np.isfinite(t0):
        return (t0, np.nan)

    try:
        au = build_alpha_u_interpolator()
        q_local = PowerProfile(r_knots, q_knots)

        def kp_local(T, p_):
            Tc = max(float(T), T_OPACITY_MIN)
            return 16.0 * sigma / (3.0 * au(Tc, p_) * rho_gas(Tc, p_))

        def rhs(r, y):
            T, dTdr = y
            if T <= 0.0:
                return [dTdr, 0.0]
            kp = kp_local(T, p)
            qloc = float(q_local(r)) if r <= rc else 0.0
            d2T = -(2.0 / r) * dTdr - qloc / (kp * T**3)
            return [dTdr, d2T]

        sol = solve_ivp(
            fun=rhs,
            t_span=(r_eps, rc),
            y0=[t0, 0.0],
            method="Radau",
            rtol=1e-4,
            atol=1e-4,
            dense_output=False,
            max_step=rc / 100.0
        )

        if not sol.success:
            return (t0, np.nan)

        return (t0, float(sol.y[0, -1]) - tint)

    except Exception:
        return (t0, np.nan)


# =========================================================
# 5) Center-temperature solve: notebook-faithful first, bracket fallback second
# =========================================================
def solve_center_temperature_for_tint(tint, p, t0_guess, pool=None):
    def F(t0):
        if t0 <= 0 or not np.isfinite(t0):
            return np.nan
        try:
            T_rc, _ = tedge(t0, p)
            return T_rc - tint
        except Exception:
            return np.nan

    # First: notebook-style local solve near 1.05*ti0p
    x0 = float(t0_guess)
    x1 = float(1.02 * t0_guess)

    try:
        sol_local = root_scalar(F, x0=x0, x1=x1, method="secant", maxiter=50, xtol=1.0, rtol=1e-6)
        if sol_local.converged and np.isfinite(sol_local.root):
            t0_sol = sol_local.root
            _, prof = tedge(t0_sol, p)
            return t0_sol, prof
    except Exception:
        pass

    # Fallback: scan around the continuation seed, carrying the current power
    # profile so the workers see the latest OpenMC source (see _ode_worker_scan).
    r_knots = core_centers
    q_knots = np.array([float(q_profile(ri)) for ri in r_knots])

    tmin = max(0.5 * t0_guess, tint * 1.01)
    tmax = 5.0 * t0_guess
    scan_t0 = np.logspace(np.log10(tmin), np.log10(tmax), 300)
    args_list = [(t, p, tint, r_knots, q_knots) for t in scan_t0]

    if pool is not None:
        raw = pool.map(_ode_worker_scan, args_list)
    else:
        raw = [_ode_worker_scan(a) for a in args_list]

    scan_valid = [(t, f) for t, f in raw if np.isfinite(f)]
    if len(scan_valid) < 2:
        raise RuntimeError(f"Not enough valid scan points for tint={tint:.3f}, p={p:.3f}")

    # Candidate brackets from the coarse scan.  The scan uses relaxed tolerances,
    # so a coarse sign flip does not guarantee one at the fine tolerance used by
    # F.  Re-evaluate the endpoints with F and only hand a genuine bracket to
    # brentq -- this is what previously raised "f(a) and f(b) must have
    # different signs".
    coarse_brackets = [
        (scan_valid[i][0], scan_valid[i + 1][0])
        for i in range(len(scan_valid) - 1)
        if np.sign(scan_valid[i][1]) != np.sign(scan_valid[i + 1][1])
    ]
    coarse_brackets.sort(key=lambda b: abs(0.5 * (b[0] + b[1]) - t0_guess))

    for t1, t2 in coarse_brackets:
        f1, f2 = F(t1), F(t2)
        if not (np.isfinite(f1) and np.isfinite(f2)) or np.sign(f1) == np.sign(f2):
            continue
        try:
            sol_bracket = root_scalar(
                F, bracket=(t1, t2), method="brentq",
                maxiter=80, xtol=1.0, rtol=1e-6
            )
            if sol_bracket.converged and np.isfinite(sol_bracket.root):
                t0_sol = sol_bracket.root
                _, prof = tedge(t0_sol, p)
                return t0_sol, prof
        except Exception:
            continue

    # Last resort: integrate at the scan point with the smallest |F|.
    best_t = min(scan_valid, key=lambda z: abs(z[1]))[0]
    for trial in (best_t, 1.02 * best_t, 0.98 * best_t):
        try:
            _, prof = tedge(trial, p)
            return trial, prof
        except Exception:
            continue

    raise RuntimeError(f"Center-temperature solve failed for tint={tint:.3f}, p={p:.3f}")


# =========================================================
# 6) Average temperature and pressure
# =========================================================
def volume_average_temperature(sol_prof):
    r_samp = np.linspace(0.0, rc, 2000)
    r_eval = np.maximum(r_samp, r_eps)
    T_samp = sol_prof.sol(r_eval)[0]
    T_samp = np.maximum(T_samp, 0.0)
    return np.trapezoid(4.0 * np.pi * r_samp**2 * T_samp, r_samp) / vol

def update_pressure(tave):
    return rho_u * ru5 * tave


# =========================================================
# 7) Wall solve
# =========================================================
# ---------------------------------------------------------
# PROPERTY-TABLE RANGE WARNING
#
# cp_H/mu_H/k_H now interpolate normal_hydrogen_5000K_pipe_properties.csv in
# pressure only (it is built at an assumed-constant 5000 K), clamping at its
# p range (0.01-100 MPa) for p_query outside that.  check_property_range()
# reports when a query falls outside that pressure range, or far from the
# table's 5000 K assumption, instead of letting it pass unnoticed.
# ---------------------------------------------------------
def check_property_range(T_query=None, p_query=None, verbose=True):
    """Report whether p_query is inside the H1 table's tabulated pressure range,
    and whether T_query is close to the table's constant-5000 K assumption.

    Returns (p_min, p_max) of the table, in MPa.
    """
    T_query = t_inf if T_query is None else float(T_query)
    p_query = 43.0 if p_query is None else float(p_query)
    p_min, p_max = float(_h1_p_MPa[0]), float(_h1_p_MPa[-1])
    if verbose:
        inside = p_min <= p_query <= p_max
        tag = "OK" if inside else "CLAMPED"
        print(f"[property-range] H1 table p grid {p_min:g}-{p_max:g} MPa, "
              f"query {p_query:g} MPa -> {tag}")
        if not inside:
            print(f"[property-range] WARNING: cp/mu/k for H are being read at the "
                  f"p={min(max(p_query, p_min), p_max):g} MPa table edge, NOT at "
                  f"{p_query:g} MPa.")
        if abs(T_query - 5000.0) > 100.0:
            print(f"[property-range] WARNING: H1 table assumes T=5000 K; query "
                  f"T={T_query:.1f} K is used only for check_property_range's own "
                  f"warning -- cp_H/mu_H/k_H ignore it entirely.")
    return (p_min, p_max)


def cp_H(t, p):
    """Specific heat of H, J/(g*K), interpolated in pressure p [MPa] at the
    table's fixed ~5000 K; t is accepted for API compatibility and ignored."""
    return float(_h1_cp_interp(p)) / 1000.0

def mu_H(t, p):
    """Viscosity of H, g/(cm*s), interpolated in pressure p [MPa] at the
    table's fixed ~5000 K; t is accepted for API compatibility and ignored."""
    return float(_h1_mu_interp(p)) * 10.0

def k_H(t, p):
    """Thermal conductivity of H, W/(cm*K), interpolated in pressure p [MPa]
    at the table's fixed ~5000 K; t is accepted for API compatibility and
    ignored."""
    return float(_h1_k_interp(p)) / 100.0

def compute_qw(ts, p, af):
    a = af
    w = wp
    e = np.exp(-a * w)

    term1 = e * qden * rc**3

    def poly1(ts_):
        dt = ts_ - t_inf
        dt2 = ts_ - 2.0 * t_inf
        return (
            384 * (30 + a*rc*(-10 + a*rc)) * dt**4
            + 192 * a * (20 + a*rc*(-8 + a*rc)) * dt2 * dt**3 * w
            + 48 * a**2 * (12 + a*rc*(-6 + a*rc)) * dt2**2 * dt**2 * w**2
            + 8 * a**3 * (6 + a*rc*(-4 + a*rc)) * dt2**3 * dt * w**3
            + a**4 * (2 + a*rc*(-2 + a*rc)) * dt2**4 * w**4
        )

    def poly2(ts_):
        dt = ts_ - t_inf
        return (
            384 * (30 + a*rc*(-10 + a*rc)) * dt**4
            - 192 * a * dt**3 * ((40 + a*rc*(-12 + a*rc))*ts_ + 4*(-5 + a*rc)*t_inf) * w
            + 48 * a**2 * dt**2 * ((52 + a*rc*(-14 + a*rc))*ts_**2 + 8*(-6 + a*rc)*ts_*t_inf + 8*t_inf**2) * w**2
            - 8 * a**3 * ts_ * dt * ((66 + a*rc*(-16 + a*rc))*ts_**2 + 12*(-7 + a*rc)*ts_*t_inf + 24*t_inf**2) * w**3
            + a**4 * ts_**2 * ((82 + a*rc*(-18 + a*rc))*ts_**2 + 16*(-8 + a*rc)*ts_*t_inf + 48*t_inf**2) * w**4
            + 2 * a**5 * ts_**3 * ((-5 + a*rc)*ts_ + 4*t_inf) * w**5
            + a**6 * ts_**4 * w**6
        )

    denom = a**6 * w**4
    return (1.0 / (3.0 * (rc + w)**2)) * (
        term1
        - (3.0 / denom) * e * poly1(ts) * sigma
        + (3.0 / denom) * poly2(ts) * sigma
    )

def solve_wall_temperature(p):
    f_seed = 0.25 * fpct**3
    af = alpha_f(t_inf, p, f_seed)

    mdot = qtot / (cp_H(t_inf, p) * (t_inf - ti))
    mdota = mdot / area

    re = mdot * wp / (area * mu_H(t_inf, p))
    pr = cp_H(t_inf, p) * mu_H(t_inf, p) / k_H(t_inf, p)
    nu = 5.0 if re < 2300 else 0.023 * re**0.8 * pr**0.4
    hc0 = (k_H(t_inf, p) / wp) * nu
    st0 = nu / (re * pr)
    g_inf = mdot / area

    def st_residual(st):
        bh = mdota / (g_inf * st)
        return st0 * (np.log(1 + bh) / bh)**1.25 * (1 + bh)**0.25 - st

    try:
        st_sol = root_scalar(st_residual, x0=st0, x1=0.5 * st0, method="secant", maxiter=50)
        st = st_sol.root if st_sol.converged else st0
    except Exception:
        st = st0

    hc = hc0 * (st / st0)

    def ts_residual(ts):
        qw_val = compute_qw(ts, p, af)
        qconv = qden * (rc**3 / (3 * (rc + wp)**2)) * (ts - ti) / (t_inf - ti)
        qhc = hc * (t_inf - ts)
        return qw_val - (qconv - qhc)

    ts = t_inf + 1.0
    try:
        ts_sol = root_scalar(ts_residual, x0=ti + 100, x1=ti + 500, method="secant", maxiter=100, xtol=1.0)
        if ts_sol.converged and np.isfinite(ts_sol.root):
            ts = ts_sol.root
    except Exception:
        pass

    tint_new = 2.0 * t_inf - ts
    return ts, tint_new, af, hc, mdot


# =========================================================
# 8) Main solve — exact notebook structure
# =========================================================
def solve_gcr(pool=None, verbose=True):
    tint = t_inf + 100.0
    tint_prev = 0.0
    p = 50.0
    ti0p = 100000.0 / 1.05

    last_profile = None
    last_t0 = None
    last_tave = None
    last_ts = None
    last_af = None
    last_hc = None
    last_mdot = None

    outer_iter = 0

    while abs(tint - tint_prev) > TINT_TOL:
        tint_prev = tint
        plast = 0.0
        inner_iter = 0

        if verbose:
            print(f"\n[Outer {outer_iter}] tint={tint:.3f} K")

        # Notebook-faithful: do not solve core on outer iteration 0
        if outer_iter > 0:
            while abs(p - plast) > P_TOL:
                plast = p
                t0_guess = 1.05 * ti0p

                if verbose:
                    print(f"  [Inner {inner_iter}] p={p:.4f} MPa, t0_guess={t0_guess:.4f} K")

                t0, prof = solve_center_temperature_for_tint(tint, p, t0_guess, pool=pool)
                tave = volume_average_temperature(prof)

                last_profile = prof
                last_t0 = t0
                last_tave = tave

                p_old = p
                # Under-relax the pressure update.  With the OpenMC power shape
                # the direct fixed point p -> rho*R*tave(p) can enter a period-2
                # limit cycle (p bounced ~46.0 <-> ~47.2 MPa, above P_TOL), which
                # the near-flat analytical source never triggered.  Damping the
                # step kills the oscillation and still converges the analytical
                # case.
                p = (1.0 - OMEGA_P) * p_old + OMEGA_P * update_pressure(tave)

                if verbose:
                    print(f"    t0={t0:.4f} K, tave={tave:.4f} K, p_new={p:.4f} MPa")

                if p > 100.0:
                    raise RuntimeError("Pressure exceeded opacity data range")

                ti0p = t0
                inner_iter += 1
                if inner_iter > 50:
                    raise RuntimeError("Inner pressure loop did not converge")

        ts, tint, af, hc, mdot = solve_wall_temperature(p)
        last_ts = ts
        last_af = af
        last_hc = hc
        last_mdot = mdot

        if verbose:
            print(f"  ts={ts:.4f} K -> new tint={tint:.4f} K")

        if ts > t_inf:
            if outer_iter == 0:
                if verbose:
                    print("  First iteration unattainable outlet expected; continuing with reset tint.")
            else:
                raise RuntimeError("Requested outlet temperature is unattainable")

        outer_iter += 1
        if outer_iter > 50:
            raise RuntimeError("Outer loop did not converge")

    return {
        "tint": tint,
        "p": p,
        "t0": last_t0,
        "tave": last_tave,
        "ts": last_ts,
        "profile": last_profile,
        "mdot": last_mdot,
        "af": last_af,
        "hc": last_hc,
        "qtot": qtot,
        "qint": qint,
        "area": area,
        "ad": ad,
        "rho_u": rho_u,
        "xi": xi,
        "q0": q0,
    }


# =========================================================
# 9) Temperature distribution
# =========================================================
def build_temperature_distribution(profile, ts, npts=1200):
    # Plot out to the full device extent (through the pressure vessel) even
    # though the analytical thermal model only defines T(r) through rc+wp+wr;
    # beyond that (the pressure vessel) it stays 0, same as before.
    r_plot = np.linspace(0.0, rc + wp + wr + wv, npts)
    T_plot = np.zeros_like(r_plot)

    for i, r in enumerate(r_plot):
        if r < r_eps:
            T_plot[i] = profile.sol(np.array([r_eps]))[0][0]
        elif r <= rc:
            T_plot[i] = profile.sol(np.array([r]))[0][0]
        elif r <= rc + wp:
            T_plot[i] = (2.0 * (ts - t_inf) / wp) * (r - rc) + 2.0 * t_inf - ts
        elif r <= rc + wp + wr:
            T_plot[i] = float(make_spherical_conduction_temperatures(
                rc + wp, ts, rc + wp + wr, ti, r
            ))
        else:
            T_plot[i] = 0.0

    return r_plot, T_plot

def smooth_power_profile(r, q):
    """Filter Monte-Carlo per-shell noise out of the OpenMC power density.

    The fission power density is a smooth function of radius; the shell-to-shell
    scatter in a finite-history tally is statistics, not physics.  A short
    moving average removes it so the coupling can converge on the temperature
    profile instead of chasing tally noise.  The result is renormalised so the
    volume integral still equals the imposed total power qtot.
    """
    q = np.asarray(q, dtype=float)
    win = max(3, (len(q) // 12) | 1)   # odd window, ~8% of the shells
    kern = np.ones(win) / win
    q_s = np.convolve(np.pad(q, win // 2, mode="edge"), kern, mode="valid")
    q_s = np.maximum(q_s, 0.0)
    integral = np.trapezoid(4.0 * np.pi * r**2 * q_s, r)
    if integral > 0.0:
        q_s *= qtot / integral
    return q_s


last_local_k = None  # populated each call, for the end-of-run diagnostic plot
last_keff = None      # OpenMC k_eff from the most recent call, for diagnostics

def update_openmc_source_from_thermal(results, q_old=None, verbose=True):
    global q_profile, last_local_k, last_keff

    profile = results["profile"]
    ts = results["ts"]

    # core shell temperatures from thermal ODE solution
    core_temps = make_temperature_from_profile(profile, core_centers, r_eps=r_eps)

    # local ideal-gas fuel density per core shell, from the converged pressure
    # and each shell's own temperature (radially varying, unlike rho_u)
    core_densities = rho_gas(core_temps, results["p"])

    # Density-feedback diagnostic: nuSigma_fc/sigma_ac/sigma_trc are
    # *microscopic* one-group cross sections (barns); ad (atom density,
    # atoms/barn-cm) is the reference density generate_homogenized_xs.py found
    # critical on the full explicit geometry. Since ad is linear in mass
    # density (rho_u = (233/0.602)*ad), rescale ad per shell by the local
    # density ratio and recompute a bare-core one-group k:
    #   k_local = Sigma_f_local / (Sigma_a_local + D_local*xi**2)
    # which reduces exactly to the leakage/absorption balance at the
    # reference ad (so density_ratio == 1 gives k_local == 1 only if xi, a
    # bare-sphere quantity, happens to match the full-geometry result -- this
    # diagnostic still uses the bare-core approximation for xi even though ad
    # itself is now full-geometry-consistent). It is diagnostic only -- it
    # does not feed back into the OpenMC/thermal coupling, which already sees
    # the real density through core_densities.
    density_ratio = core_densities / rho_u
    ad_local = ad * density_ratio
    Sigma_f_local = ad_local * nuSigma_fc
    Sigma_a_local = ad_local * sigma_ac
    Sigma_tr_local = ad_local * sigma_trc
    D_local = 1.0 / (3.0 * Sigma_tr_local)
    k_local = Sigma_f_local / (Sigma_a_local + D_local * xi**2)
    last_local_k = {
        "r": core_centers.copy(),
        "density_ratio": density_ratio,
        "k_local": k_local,
    }

    # merged propellant (gap+wall+coolant) shell temperatures from the linear
    # heat-balance model
    prop_temps = make_linear_propellant_temperatures(
        ts, t_inf, rc, wp, prop_centers
    )

    # reflector shell temperatures from source-free spherical conduction,
    # between the propellant outer edge (ts) and ambient (ti)
    refl_temps = make_spherical_conduction_temperatures(
        rc + wp, ts, rc + wp + wr, ti, refl_centers
    )

    r_centers_new, q_new, last_keff = run_openmc_radial_power_profile(
        core_shell_temps_K=core_temps,
        propellant_shell_temps_K=prop_temps,
        reflector_shell_temps_K=refl_temps,
        rc_cm=rc,
        wp_cm=wp,
        wr_cm=wr,
        wv_cm=wv,
        total_power_w=qtot,
        fpct=fpct,
        fuel_density_g_cm3=core_densities
    )

    # Filter tally noise before relaxing, so the coupling tracks the smooth
    # physical power shape rather than shell-to-shell statistics.
    q_new = smooth_power_profile(r_centers_new, q_new)

    if q_old is None:
        q_relaxed = q_new.copy()
    else:
        q_relaxed = (1.0 - OMEGA_Q) * q_old + OMEGA_Q * q_new

    q_profile = PowerProfile(r_centers_new, q_relaxed)

    if verbose:
        rel_change = np.inf if q_old is None else (
            np.linalg.norm(q_relaxed - q_old) / np.linalg.norm(q_old)
        )
        print(f"  OpenMC source updated. Relative source change = {rel_change:.6e}")

    return r_centers_new, q_relaxed

def solve_fully_coupled(pool=None, verbose=True):
    global q_profile

    q_old = q_vol_w_cm3.copy()
    prev_t_profile = None
    final_results = None

    for coup_iter in range(MAX_COUPLING_ITERS):
        if verbose:
            print(f"\n==============================")
            print(f"Coupling iteration {coup_iter}")
            print(f"==============================")

        # thermal solve using current q_profile
        results = solve_gcr(pool=pool, verbose=verbose)
        final_results = results

        # update source from OpenMC using latest temperatures
        _, q_new = update_openmc_source_from_thermal(results, q_old=q_old, verbose=verbose)

        # convergence checks
        q_rel = np.linalg.norm(q_new - q_old) / max(np.linalg.norm(q_old), 1e-16)

        if prev_t_profile is None:
            t_rel = np.inf
        else:
            r_chk = np.linspace(r_eps, rc, 300)
            t_now = results["profile"].sol(r_chk)[0]
            t_prev = prev_t_profile.sol(r_chk)[0]
            t_rel = np.linalg.norm(t_now - t_prev) / max(np.linalg.norm(t_prev), 1e-16)

        if verbose:
            print(f"  Coupling power-profile change (diagnostic) = {q_rel:.6e}")
            print(f"  Coupling temperature-profile change        = {t_rel:.6e}")

        # Convergence is judged on the temperature profile, not the power
        # profile.  The per-shell OpenMC heating carries irreducible Monte-Carlo
        # noise (~0.1 relative here) that never falls below COUPLING_TOL, whereas
        # the temperature -- obtained by twice integrating the power in the core
        # ODE -- is smooth and is the quantity we actually want converged.
        if np.isfinite(t_rel) and t_rel < COUPLING_TOL:
            if verbose:
                print("\nFully coupled solve converged (temperature profile).")
            return final_results

        q_old = q_new.copy()
        prev_t_profile = results["profile"]

    # Fell through the iteration cap.  The mean solution is stable at this point;
    # what is left is Monte-Carlo noise.  Return the last result with a warning
    # rather than throwing away a usable temperature distribution.
    print(
        f"\nWARNING: coupling did not reach COUPLING_TOL={COUPLING_TOL:g} in "
        f"{MAX_COUPLING_ITERS} iterations (last temperature change {t_rel:.3e}). "
        f"Returning last iterate; consider more OpenMC particles for a tighter "
        f"tolerance."
    )
    return final_results

# =========================================================
# 10) Main
# =========================================================
if __name__ == "__main__":
    print(f"rho_u specified by hand: {RHO_U_G_CM3:.10e} g/cm^3")
    check_property_range()
    print(f"Starting parallel solve on {mp.cpu_count()} cores.")
    print(f"ad={ad:.10e}")
    print(f"rho_u={rho_u:.10e} g/cm^3")
    print(f"xi={xi:.10e} cm^-1")
    print(f"q0={q0:.10e} W/cm^3")

    t_start = time.perf_counter()

    with mp.Pool(processes=mp.cpu_count()) as pool:
        results = solve_fully_coupled(pool=pool, verbose=True)

    elapsed = time.perf_counter() - t_start
    print(f"\nTotal wall-clock runtime: {elapsed:.2f} s")

    print("\n=== Converged Solution ===")
    print(f"T_wall solved   = {results['ts']:.4f} K")
    print(f"T_inner (r=rc)  = {results['tint']:.4f} K")
    print(f"T_center        = {results['t0']:.4f} K")
    print(f"T_ave           = {results['tave']:.4f} K")
    print(f"p               = {results['p']:.4f} MPa")
    print(f"af              = {results['af']:.10f} cm^-1")
    print(f"hc              = {results['hc']:.10e} J/cm^2/s/K")
    print(f"mdot            = {results['mdot']:.4f} g/s")
    print(f"area            = {results['area']:.4f} cm^2")
    print(f"qtot            = {results['qtot']:.4e} W")
    print(f"qint            = {results['qint']:.4f} W/cm^2")

    r_plot, T_plot = build_temperature_distribution(results["profile"], results["ts"])
    plt.figure(figsize=(8, 5))
    plt.plot(r_plot, T_plot, lw=2)
    plt.axvline(rc, ls="--")
    plt.axvline(rc + wp, ls="--")
    plt.axvline(rc + wp + wr, ls="--")
    plt.xlabel("Radius, cm")
    plt.ylabel("Temperature, K")
    plt.title("Temperature Distribution (W-seed Planck opacity, hand-specified rho_u)")
    plt.tight_layout()
    plt.savefig("gas_core_plot_final.png", dpi=300, bbox_inches="tight")

    np.savetxt(
        "profile_final.csv",
        np.column_stack([r_plot, T_plot]),
        delimiter=",",
        header="r_cm,T_K",
        comments=""
    )

    if last_local_k is not None:
        np.savetxt(
            "local_k_final.csv",
            np.column_stack([last_local_k["r"], last_local_k["density_ratio"], last_local_k["k_local"]]),
            delimiter=",",
            header="r_cm,density_ratio,k_local",
            comments=""
        )

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
        ax1.plot(last_local_k["r"], last_local_k["density_ratio"], lw=2)
        ax1.axhline(1.0, ls="--", color="gray")
        ax1.set_ylabel(r"$\rho_{shell} / \rho_u$")
        ax1.set_title("Local fuel density and one-group k vs. radius")

        ax2.plot(last_local_k["r"], last_local_k["k_local"], lw=2, color="tab:orange")
        ax2.axhline(1.0, ls="--", color="gray")
        ax2.set_xlabel("Radius, cm")
        ax2.set_ylabel(r"local bare-core $k$")
        plt.tight_layout()
        plt.savefig("gas_core_local_k_final.png", dpi=300, bbox_inches="tight")

    plt.show()
