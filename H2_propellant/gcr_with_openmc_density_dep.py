# =========================================================
# COMPARISON VARIANT: fuel-density feedback ENABLED (this is the physical
# model). Each core shell gets its own ideal-gas density rho_gas(T_shell, p)
# fed to OpenMC, and -- since macroscopic cross sections scale with atom
# density, Sigma = N*sigma -- the reference one-group constants
# (nuSigma_fc, sigma_ac, sigma_trc) are also rescaled per shell by
# (rho_shell / rho_u) for the local-k diagnostic below. Pair with
# gcr_with_openmc_no_density_dep.py -- run both, then feed the two
# profile_*.npz files this script writes to compare_density_dependence.py
# to see how much the radial fuel-density variation matters.
# =========================================================
import sys
import os
import numpy as np
import multiprocessing as mp
import matplotlib.pyplot as plt
import time

from scipy.interpolate import (RegularGridInterpolator,
                               interp1d)
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import deuterium_property_library_MASTER as d2_props

from openmc_input import (run_openmc_radial_power_profile,
                                build_shell_edges,
                                shell_centers,
                                make_temperature_from_profile,
                                make_linear_propellant_temperatures,
                                make_spherical_conduction_temperatures)

# =========================================================
# 0) Physical / model constants — match notebook
# =========================================================
# D2-propellant variant of ../gcr_with_openmc.py: geometry (rc, wh, wr, and
# the new ww/wc/wv shells) carried over unchanged from the He_propellant
# workflow's fuel/gap/porous-wall/coolant/reflector/pressure-vessel radii.
# Everything else -- opacity tables (Sec. 1, still the uranium Rosseland and
# H2 Planck data), criticality cross sections
# (nuSigma_fc/sigma_ac/sigma_trc/dr/Sigma_are_log10), and the U-235 molar
# mass baked into ru5/rho_u below -- is left as the original U235/H2
# placeholder pending real U233/D2 material properties and cross sections.
ru5   = 8.314 / 235.0
sigma = 5.67e-12
nuSigma_fc = 53.0
sigma_ac   = 37.0
sigma_trc  = 68.0
Sigma_are_log10 = np.log10(0.00123)

dr   = 0.54
rc   = 124.7736849   # fuel (core) radius, cm -- carried over from the He_propellant geometry
wh   = 88.5863151    # propellant gap thickness, cm -- cavity_inner_radius - rc
ww   = 0.5            # porous wall (SiC) thickness, cm -- cavity_outer_radius - cavity_inner_radius
wc   = 1.0            # coolant thickness, cm -- coolant_radius - cavity_outer_radius
wr   = 30.48          # reflector thickness, cm -- reflector_radius - coolant_radius
wv   = 30.48          # pressure vessel thickness, cm -- pressure_vessel_wall_radius - reflector_radius
wp   = wh + ww + wc   # merged propellant thickness, cm -- gap + porous wall (now treated as
                       # a continuation of the inner deuterium) + coolant, all one D2 region
ti   = 300.0
t_inf = 5000.0
qden = 1000.0
fpct = 0.15874

TINT_TOL = 10.0
P_TOL    = 1.0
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
    # Deuterium propellant Planck mean opacity, converted from mass opacity
    # to a linear absorption coefficient alpha = kappa * rho [cm^-1] so it
    # plugs into alpha_f/compute_qw the same way as the rest of Sec. 1.
    # Source: deuterium_planck.csv (LTE continuum model, gascore.opacity
    # package: H-_bf, H-_ff, H_bf, ff, CIA_H2H2; kappa in [m^2/kg] vs.
    # p [Pa], T [K]).  rho(p, T) [kg/m^3] comes from
    # deuterium_property_library_MASTER.get_property (same gascore EOS), so
    # alpha = kappa * rho / 100 converts kg/m^3 * m^2/kg = 1/m into 1/cm.
    # A subset of the CSV's (p, T) grid is used here, spanning 100-20000 K
    # and 0.01-100 MPa (the property-library's pressure domain).
    T_h = np.array([
        100, 141.276, 199.588, 281.969, 398.354, 562.776, 795.066, 1123.23,
        1586.86, 2241.84, 3000, 3500, 3987.64, 4474.44, 5000, 5500,
        6000, 6500, 7092.98, 7750, 8250, 8930.45, 9500, 10020.6,
        10750, 11250, 12000, 12616.5, 14156.7, 15884.9, 17824.1, 20000
    ])
    P_h = np.array([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 20, 40, 70, 100])

    alpha_h_data = np.array([
        [9.01175e-08, 8.09701e-07, 9.01534e-06, 8.1081e-05, 0.000904534, 0.00815291, 0.0872874, 0.301976, 0.895586, 1.97292, 3.20484],
        [6.55126e-08, 5.89545e-07, 6.5487e-06, 5.8868e-05, 0.000652146, 0.00580667, 0.0613138, 0.22229, 0.722208, 1.70913, 2.85548],
        [4.00516e-08, 3.60403e-07, 4.00286e-06, 3.59641e-05, 0.000397966, 0.0035344, 0.0373812, 0.138676, 0.477019, 1.19359, 2.07922],
        [1.99315e-08, 1.79871e-07, 1.99209e-06, 1.79521e-05, 0.000198153, 0.00176743, 0.0187863, 0.0711707, 0.253765, 0.669657, 1.19771],
        [8.91517e-09, 8.0263e-08, 8.91141e-07, 8.01389e-06, 8.87391e-05, 0.000791594, 0.00851325, 0.032658, 0.119643, 0.326916, 0.603772],
        [4.0118e-09, 3.61545e-08, 4.01055e-07, 3.61133e-06, 3.99811e-05, 0.000357878, 0.00387799, 0.0149966, 0.0563124, 0.158522, 0.299653],
        [2.83412e-09, 2.54322e-08, 2.83329e-07, 2.5405e-06, 2.82503e-05, 0.000251897, 0.00274517, 0.0106327, 0.0400559, 0.113117, 0.215125],
        [3.04406e-09, 2.73699e-08, 3.04317e-07, 2.73406e-06, 3.03429e-05, 0.000271089, 0.00294852, 0.0114366, 0.0432031, 0.121889, 0.23106],
        [3.28629e-09, 2.95498e-08, 3.2934e-07, 2.95182e-06, 3.2838e-05, 0.00029268, 0.00319097, 0.0123618, 0.0466365, 0.131585, 0.25006],
        [2.58382e-09, 2.35672e-08, 2.63956e-07, 2.38323e-06, 2.64796e-05, 0.000237263, 0.00258093, 0.0100108, 0.037767, 0.106653, 0.202254],
        [8.80112e-10, 1.08753e-08, 1.46912e-07, 1.45413e-06, 1.71434e-05, 0.000157856, 0.00174408, 0.00682556, 0.0258647, 0.0734106, 0.139126],
        [4.48938e-10, 3.82694e-09, 6.60295e-08, 8.32316e-07, 1.15094e-05, 0.000115633, 0.00134521, 0.00536944, 0.0206002, 0.0586362, 0.112159],
        [5.89433e-09, 2.61589e-08, 1.19467e-07, 6.0972e-07, 6.84124e-06, 7.48494e-05, 0.000961983, 0.00398916, 0.0157362, 0.0456623, 0.0876434],
        [4.06951e-08, 2.01762e-07, 1.07358e-06, 4.23416e-06, 1.68214e-05, 7.62888e-05, 0.000711711, 0.00291224, 0.0117307, 0.0347662, 0.067418],
        [1.99438e-07, 1.01971e-06, 5.92489e-06, 2.75826e-05, 0.000125557, 0.00041503, 0.00147817, 0.0035948, 0.0106434, 0.0281177, 0.0530151],
        [6.75829e-07, 3.43941e-06, 2.04223e-05, 0.000100894, 0.000532812, 0.00205596, 0.00712493, 0.0134084, 0.025321, 0.0448774, 0.0680309],
        [1.92979e-06, 9.56736e-06, 5.61815e-05, 0.000280665, 0.00158556, 0.00693317, 0.0278428, 0.0544528, 0.0969925, 0.14636, 0.188158],
        [5.10304e-06, 2.38336e-05, 0.000134803, 0.000665369, 0.003815, 0.0177527, 0.0813384, 0.171397, 0.323308, 0.489404, 0.612891],
        [1.58259e-05, 6.6366e-05, 0.00034387, 0.0016235, 0.00909483, 0.0434223, 0.218206, 0.500541, 1.01856, 1.63443, 2.09609],
        [5.41794e-05, 0.000202005, 0.000928287, 0.00401641, 0.0212481, 0.0995593, 0.520096, 1.25894, 2.76386, 4.70936, 6.31278],
        [0.000132421, 0.000460202, 0.00194537, 0.00781506, 0.0387939, 0.175368, 0.915057, 2.24485, 5.15004, 9.1417, 12.503],
        [0.000398069, 0.00131521, 0.00511769, 0.0188239, 0.0853143, 0.359853, 1.79883, 4.47453, 10.5004, 19.3915, 27.3962],
        [0.000896261, 0.00290654, 0.0108973, 0.0379865, 0.160166, 0.63574, 3.04237, 7.47778, 17.6532, 33.2887, 47.8055],
        [0.00171985, 0.00557087, 0.0204223, 0.0689564, 0.277674, 1.05317, 4.80991, 11.6035, 27.2666, 51.7106, 75.3856],
        [0.00374653, 0.0123286, 0.0450421, 0.149043, 0.57386, 2.06796, 8.91594, 20.9317, 48.6393, 92.8021, 135.449],
        [0.00582973, 0.0196918, 0.0725678, 0.239049, 0.909483, 3.1907, 13.2957, 30.7909, 70.67, 133.894, 196.125],
        [0.00977005, 0.0353629, 0.135611, 0.447612, 1.68214, 5.78164, 23.3066, 52.7843, 118.737, 223.925, 327.284],
        [0.0131613, 0.0520755, 0.208259, 0.701661, 2.63992, 8.99632, 35.5855, 79.4799, 176.818, 330.117, 483.571],
        [0.0167948, 0.0905872, 0.447999, 1.67189, 6.59979, 22.6467, 88.3773, 192.632, 423.448, 775.659, 1133.85],
        [0.0125961, 0.0917982, 0.637693, 2.95182, 13.2801, 48.2203, 191.614, 421.668, 915.563, 1685.21, 2439.31],
        [0.00746077, 0.0624906, 0.566659, 3.50831, 20.1213, 83.0061, 355.073, 794.799, 1753.88, 3222.68, 4719.26],
        [0.00410988, 0.0360895, 0.371315, 2.83084, 21.3286, 108.916, 533.392, 1255.9, 2841.11, 5355.74, 7906.3],
    ])

    interp = RegularGridInterpolator(
        (np.log(T_h), np.log(P_h)), np.log(alpha_h_data),
        method="linear", bounds_error=False, fill_value=None
    )

    def alpha_h(T, p):
        lT = np.log(float(np.clip(T, T_h[0], T_h[-1])))
        lP = np.log(float(np.clip(p, P_h[0], P_h[-1])))
        return float(np.exp(interp([[lT, lP]]).flat[0]))

    return alpha_h


def build_alpha_w_interpolator():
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
    return alpha_h(t, p) + (f / 0.005) * alpha_w(t, p)


# =========================================================
# 2) Criticality / geometry setup
# =========================================================
def compute_refl_term(rc_, wr_, Sigma_ar_, dr_):
    beta = np.sqrt(Sigma_ar_ / dr_)
    refl = dr_ * (1.0 / rc_ + beta / np.tanh(beta * wr_))
    return refl, beta

def criticality_residual(ad, rc_, wr_, Sigma_ar_, dr_, nuSfc, sac, strc):
    refl, _ = compute_refl_term(rc_, wr_, Sigma_ar_, dr_)
    xi_ = ad * np.sqrt(3.0 * (nuSfc - sac) * strc)
    tan_val = np.tan(xi_ * rc_)
    if abs(tan_val) < 1e-30:
        return 1e30
    return (1.0 / (3.0 * ad * strc)) * (1.0 / rc_ - xi_ / tan_val) - refl

def solve_ad():
    Sigma_ar = 10 ** Sigma_are_log10

    def f(ad):
        return criticality_residual(ad, rc, wr, Sigma_ar, dr, nuSigma_fc, sigma_ac, sigma_trc)

    # The fundamental critical mode is the smallest positive ad with
    # 0 < xi*rc < pi (the flux shape sin(xi*r)/r must stay single-signed
    # inside the core). A fixed two-point bracket like (1e-10, 1e-3) only
    # finds that root by luck -- criticality_residual dips negative, crosses
    # zero once below xi*rc=pi, then diverges through a pole exactly at
    # xi*rc=pi, so for some geometries (e.g. larger rc) both bracket
    # endpoints land on the same side of the dip and the root gets missed
    # entirely, with any fallback bracket landing on a spurious higher
    # harmonic instead (huge ad -> unphysical fuel density). Scan finely
    # from 0 up to the xi*rc=pi pole and bisect the first sign change.
    ad_max = np.pi / (rc * np.sqrt(3.0 * (nuSigma_fc - sigma_ac) * sigma_trc))
    ad_scan = np.linspace(ad_max * 1e-6, ad_max * 0.999, 4000)
    f_scan = np.array([f(a) for a in ad_scan])

    finite = np.isfinite(f_scan)
    sign_changes = np.flatnonzero(np.diff(np.sign(f_scan[finite])) != 0)
    if len(sign_changes) == 0:
        raise RuntimeError("Could not bracket fundamental-mode ad root")

    idx = np.flatnonzero(finite)[sign_changes[0]]
    a, b = ad_scan[idx], ad_scan[idx + 1]

    sol = root_scalar(f, bracket=(a, b), method="brentq", maxiter=200)
    return sol.root

Sigma_ar = 10 ** Sigma_are_log10
ad = solve_ad()
xi = ad * np.sqrt(3.0 * (nuSigma_fc - sigma_ac) * sigma_trc)
rho_u = (235.0 / 0.602) * ad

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
def cp_D2(t, p):
    """Specific heat of D2, J/(g*K), at local temperature t [K] and pressure p [MPa]."""
    return d2_props.get_property(p, t, "cp")

def mu_D2(t, p):
    """Viscosity of D2, g/(cm*s), at local temperature t [K] and pressure p [MPa]."""
    return d2_props.get_property(p, t, "mu") * 10.0

def k_D2(t, p):
    """Thermal conductivity of D2, W/(cm*K), at local temperature t [K] and pressure p [MPa]."""
    return d2_props.get_property(p, t, "k") / 100.0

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

    mdot = qtot / (cp_D2(t_inf, p) * (t_inf - ti))
    mdota = mdot / area

    re = mdot * wp / (area * mu_D2(t_inf, p))
    pr = cp_D2(t_inf, p) * mu_D2(t_inf, p) / k_D2(t_inf, p)
    nu = 5.0 if re < 2300 else 0.023 * re**0.8 * pr**0.4
    hc0 = (k_D2(t_inf, p) / wp) * nu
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

def update_openmc_source_from_thermal(results, q_old=None, verbose=True):
    global q_profile, last_local_k

    profile = results["profile"]
    ts = results["ts"]

    # core shell temperatures from thermal ODE solution
    core_temps = make_temperature_from_profile(profile, core_centers, r_eps=r_eps)

    # local ideal-gas fuel density per core shell, from the converged pressure
    # and each shell's own temperature (radially varying, unlike rho_u)
    core_densities = rho_gas(core_temps, results["p"])

    # Density-feedback diagnostic: nuSigma_fc/sigma_ac/sigma_trc are
    # *microscopic* one-group cross sections (barns); ad (atom density,
    # atoms/barn-cm) is the free parameter solve_ad() found to make macroscopic
    # Sigma = ad*sigma critical at rc for the fixed core buckling xi**2. Since
    # ad is linear in mass density (rho_u = (235/0.602)*ad), rescale ad per
    # shell by the local density ratio and recompute a bare-core one-group k:
    #   k_local = Sigma_f_local / (Sigma_a_local + D_local*xi**2)
    # which reduces exactly to the leakage/absorption balance solve_ad()
    # enforced at ad (so density_ratio == 1 gives k_local == 1 by
    # construction) and shows how k drifts off-critical where the local fuel
    # density departs from the reference rho_u. It ignores reflector savings
    # (bare-core approximation) and is diagnostic only -- it does not feed
    # back into the OpenMC/thermal coupling, which already sees the real
    # density through core_densities.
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

    r_centers_new, q_new = run_openmc_radial_power_profile(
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
    plt.title("Temperature Distribution (with fuel-density feedback)")
    plt.tight_layout()
    plt.savefig("gas_core_plot_density_dep.png", dpi=300, bbox_inches="tight")

    np.savez("profile_density_dep.npz", r=r_plot, T=T_plot)
    np.savetxt(
        "profile_density_dep.csv",
        np.column_stack([r_plot, T_plot]),
        delimiter=",",
        header="r_cm,T_K",
        comments=""
    )

    if last_local_k is not None:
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
        plt.savefig("gas_core_local_k_density_dep.png", dpi=300, bbox_inches="tight")

    plt.show()