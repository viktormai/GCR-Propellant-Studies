import os
import numpy as np
import openmc


# =========================================================
# Density-dependence variant of openmc_input_no_den.py: fuel_density_g_cm3
# below is broadcast to one value per core shell instead of a single scalar,
# so gcr_with_openmc_density_dep.py can feed each shell its own local
# ideal-gas density. Import target for gcr_with_openmc_density_dep.py only;
# gcr_with_openmc_no_den.py still uses openmc_input_no_den.py.
#
# Geometry matches He_propellant/openmc_input.py: fuel core -> merged
# propellant (former gap + porous-wall + coolant, all one H1/W zone) ->
# reflector -> pressure vessel (vacuum boundary). Materials are U233 fuel
# (matching H2_propellant/He_propellant) and H1/W propellant (this is the
# H1-propellant case, not the He4 one).
# =========================================================

# =========================================================
# Cross-section library selection
# =========================================================
# The gas core runs at multi-10^4 K.  Point OpenMC at the project's
# high-temperature library (U233 -> 100000 K, H1 -> 15000 K, Be9 -> 2500 K)
# regardless of whatever OPENMC_CROSS_SECTIONS is set to in the shell.
# Without this, OpenMC falls back to a 2500 K-capped library and aborts
# the moment a fuel shell is hotter than 2500 K.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_XS = os.path.abspath(os.path.join(_HERE, "..", "..", "cross_sections.xml"))
if os.path.exists(_PROJECT_XS):
    os.environ["OPENMC_CROSS_SECTIONS"] = _PROJECT_XS

# Temperature bounds of that library (K).  Temperatures handed to OpenMC are
# clamped just inside these so the interpolation always has a bracketing grid
# point and never trips the "data does not bound T" abort.
U233_T_MIN = 294.0
U233_T_MAX = 100000.0
H1_T_MIN   = 294.0
H1_T_MAX   = 15000.0
BE9_T_MIN  = 294.0
BE9_T_MAX  = 2500.0

# Default critical/analytical fuel density (g/cm^3); callers override.
# Stale U235-era value -- never actually used since every caller passes its
# own solve_ad()-derived critical density explicitly; left unchanged because
# nothing reads this default in practice.
FUEL_DENSITY_DEFAULT = 0.022962986274063252


# Standard deviation of the k_eff reported by the most recent
# run_openmc_radial_power_profile() call, as a module global so adding it did
# not change the function's return signature.  A root-find on k_eff=1 is
# meaningless below this, so find_critical_density_quick.py reads it to decide
# when it has hit the Monte-Carlo noise floor.
LAST_KEFF_STD = None

def build_shell_edges(r0, r1, n):
    return np.linspace(r0, r1, n + 1)


def shell_centers(edges):
    return 0.5 * (edges[:-1] + edges[1:])


def make_temperature_from_profile(profile, r_centers_cm, r_eps=1e-10):
    r_eval = np.maximum(r_centers_cm, r_eps)
    return profile.sol(r_eval)[0]


def make_linear_propellant_temperatures(ts, t_inf, rc_cm, w_cm, r_centers_cm):
    return (2.0 * (ts - t_inf) / w_cm) * (r_centers_cm - rc_cm) + 2.0 * t_inf - ts


def make_spherical_conduction_temperatures(r1_cm, T1, r2_cm, T2, r_centers_cm):
    """Steady-state, source-free spherical-shell conduction profile.

    Solves d/dr(r^2 dT/dr) = 0 between (r1_cm, T1) and (r2_cm, T2).
    """
    inv_r1 = 1.0 / r1_cm
    inv_r2 = 1.0 / r2_cm
    inv_r = 1.0 / np.asarray(r_centers_cm, dtype=float)
    return T1 + (T2 - T1) * (inv_r1 - inv_r) / (inv_r1 - inv_r2)


def run_openmc_radial_power_profile(
    core_shell_temps_K,
    propellant_shell_temps_K,
    reflector_shell_temps_K,
    rc_cm=124.7736849,
    wp_cm=90.0863151,
    wr_cm=30.48,
    wv_cm=30.48,
    total_power_w=4.1887902047863903e9,
    fpct=0.15874,
    fuel_density_g_cm3=FUEL_DENSITY_DEFAULT,  # scalar (uniform) or one value per core shell
    batches=50,
    inactive=10,
    particles=30000,
    output_dir="openmc_run"
):
    os.makedirs(output_dir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(output_dir)

    try:
        n_core = len(core_shell_temps_K)
        n_prop = len(propellant_shell_temps_K)
        n_refl = len(reflector_shell_temps_K)

        # Accept either a single uniform density or one value per core shell.
        fuel_density_g_cm3 = np.broadcast_to(
            np.atleast_1d(np.asarray(fuel_density_g_cm3, dtype=float)), (n_core,)
        )

        # Clamp the thermal-solve temperatures to what the cross-section data
        # can represent.  The physical core temperature stays below 100000 K in
        # the converged state; this is a safety net for transient overshoots.
        core_shell_temps_K = np.clip(
            np.asarray(core_shell_temps_K, dtype=float),
            U233_T_MIN, U233_T_MAX - 1000.0
        )
        propellant_shell_temps_K = np.clip(
            np.asarray(propellant_shell_temps_K, dtype=float),
            H1_T_MIN, H1_T_MAX - 100.0
        )
        reflector_shell_temps_K = np.clip(
            np.asarray(reflector_shell_temps_K, dtype=float),
            BE9_T_MIN, BE9_T_MAX - 100.0
        )

        core_edges = build_shell_edges(0.0, rc_cm, n_core)
        prop_edges = build_shell_edges(rc_cm, rc_cm + wp_cm, n_prop)
        refl_edges = build_shell_edges(rc_cm + wp_cm, rc_cm + wp_cm + wr_cm, n_refl)

        f_seed = 0.25 * fpct**3  # tungsten seed used in model/notebook [1][2]

        materials = openmc.Materials()

        # --- core materials, one per shell ---
        core_mats = []
        for i, T in enumerate(core_shell_temps_K):
            m = openmc.Material(name=f"fuel_shell_{i}")
            m.add_nuclide("U233", 1.0)
            m.set_density("g/cm3", float(fuel_density_g_cm3[i]))
            m.temperature = float(T)
            core_mats.append(m)
            materials.append(m)

        # --- propellant materials, one per shell (H1 + W seed) ---
        # Merged region: former gap + porous-wall + coolant thickness, all
        # treated as a single H1/W propellant zone (the porous wall's former
        # radial span is now just a continuation of the inner hydrogen).
        prop_mats = []
        for i, T in enumerate(propellant_shell_temps_K):
            m = openmc.Material(name=f"h1_w_shell_{i}")
            m.set_density("g/cm3", 1.0e-4)
            m.add_nuclide("H1", max(1.0 - f_seed, 1e-12))
            m.add_element("W", f_seed)
            m.temperature = float(T)
            prop_mats.append(m)
            materials.append(m)

        # --- reflector materials, one per shell (Be) ---
        refl_mats = []
        for i, T in enumerate(reflector_shell_temps_K):
            m = openmc.Material(name=f"reflector_shell_{i}")
            m.add_element("Be", 1.0)
            m.set_density("g/cm3", 1.85)
            m.temperature = float(T)
            refl_mats.append(m)
            materials.append(m)

        # --- pressure vessel material (Ti alloy), fixed temperature ---
        pressure_vessel = openmc.Material(name="pressure_vessel")
        pressure_vessel.add_nuclide("O16", 0.002000, "wo")
        pressure_vessel.add_nuclide("Al27", 0.060000, "wo")
        pressure_vessel.add_nuclide("V50", 0.040000, "wo")
        pressure_vessel.add_nuclide("Fe56", 0.002500, "wo")
        pressure_vessel.add_nuclide("Ti48", 0.895500, "wo")
        pressure_vessel.set_density("g/cm3", 4.43000000)
        pressure_vessel.temperature = 900.0
        materials.append(pressure_vessel)

        materials.export_to_xml()

        # --- geometry ---
        # Radial order: fuel -> propellant (merged gap/wall/coolant) ->
        # reflector -> pressure vessel (vacuum). The porous wall's former
        # radial span is now just a continuation of the inner-hydrogen
        # propellant material rather than its own SiC region.
        r_vessel_out = refl_edges[-1] + wv_cm

        outer = openmc.Sphere(r=r_vessel_out, boundary_type="vacuum")

        cells = []

        # core shells
        prev_region = -openmc.Sphere(r=core_edges[1])
        cells.append(openmc.Cell(fill=core_mats[0], region=prev_region))

        for i in range(1, n_core):
            r_in = openmc.Sphere(r=core_edges[i])
            r_out = openmc.Sphere(r=core_edges[i + 1])
            region = +r_in & -r_out
            cells.append(openmc.Cell(fill=core_mats[i], region=region))

        # propellant (merged gap/wall/coolant) shells
        for i in range(n_prop):
            r_in = openmc.Sphere(r=prop_edges[i])
            r_out = openmc.Sphere(r=prop_edges[i + 1])
            region = +r_in & -r_out
            cells.append(openmc.Cell(fill=prop_mats[i], region=region))

        # reflector shells
        for i in range(n_refl):
            r_in = openmc.Sphere(r=refl_edges[i])
            r_out = openmc.Sphere(r=refl_edges[i + 1])
            region = +r_in & -r_out
            cells.append(openmc.Cell(fill=refl_mats[i], region=region))

        # pressure vessel
        s_refl_out = openmc.Sphere(r=refl_edges[-1])
        cells.append(openmc.Cell(fill=pressure_vessel, region=+s_refl_out & -outer))

        universe = openmc.Universe(cells=cells)
        geometry = openmc.Geometry(universe)
        geometry.export_to_xml()

        # --- settings ---
        settings = openmc.Settings()
        settings.run_mode = "eigenvalue"
        settings.batches = batches
        settings.inactive = inactive
        settings.particles = particles

        # Use interpolation between data
        settings.temperature = {
            "method": "interpolation",
            "range": (294.0, 100000.0),
            "tolerance": 1500.0
        }

        source = openmc.IndependentSource()
        source.space = openmc.stats.SphericalIndependent(
            r=openmc.stats.PowerLaw(a=0.0, b=rc_cm, n=2),
            cos_theta=openmc.stats.Uniform(-1.0, 1.0),
            phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
            origin=(0.0, 0.0, 0.0)
        )
        settings.source = source
        settings.export_to_xml()

        # --- tally core heating on same shell mesh ---
        mesh = openmc.SphericalMesh(
            r_grid=core_edges,
            theta_grid=[0.0, np.pi],
            phi_grid=[0.0, 2.0 * np.pi],
            origin=(0.0, 0.0, 0.0)
        )
        tally = openmc.Tally(name="radial_heating")
        tally.filters = [openmc.MeshFilter(mesh)]
        tally.scores = ["heating"]
        tallies = openmc.Tallies([tally])
        tallies.export_to_xml()

        openmc.run()

        # Close the statepoint before returning.  Leaving the h5py handle open
        # keeps an HDF5 read lock on statepoint.<batches>.h5, and the NEXT
        # call's openmc.run() then dies with
        #   H5F_open(): unable to lock the file / errno 11
        #   ERROR: Failed to open HDF5 file with mode 'w'
        # when its child process tries to recreate the same file.  The leak was
        # intermittent (it depended on when CPython dropped the last reference
        # to the tally objects), which is why some coupled runs finished and
        # others aborted mid-iteration.  Copy the arrays out so nothing keeps
        # the file reachable after the block exits.
        global LAST_KEFF_STD
        with openmc.StatePoint(f"statepoint.{batches}.h5") as sp:
            keff = float(sp.keff.n)
            LAST_KEFF_STD = float(sp.keff.s)
            t = sp.get_tally(name="radial_heating")
            heating = np.array(
                t.get_values(scores=["heating"]).flatten(), copy=True
            )

        shell_volumes = (4.0 / 3.0) * np.pi * (core_edges[1:]**3 - core_edges[:-1]**3)
        heating_sum = np.sum(heating)
        if heating_sum <= 0.0:
            raise RuntimeError("OpenMC heating tally sum is non-positive.")

        shell_power_w = total_power_w * heating / heating_sum
        q_vol_w_cm3 = shell_power_w / shell_volumes
        r_centers_cm = shell_centers(core_edges)

        return r_centers_cm, q_vol_w_cm3, keff

    finally:
        os.chdir(cwd)
