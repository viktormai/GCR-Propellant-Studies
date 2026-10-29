"""
Fast, approximate critical-density search for the H1 consistent_rho model.

Rationale
---------
gcr_with_openmc_density_dep_new_opacities_consistent_rho.py's rho_u (loaded
from ../homogenized_xs_runs/homogenized_xs.json) does not reliably land the
full coupled solve near k_eff=1 (see full_itr1.log/full_itr2.log: k_eff
stays pinned around 1.05-1.06). Bisecting rho_u against the FULL coupled
solve (solve_fully_coupled(), ~15 min per evaluation per full_itr1.log's
"Total wall-clock runtime: 1034.08 s") would find the right answer but is
expensive.

This script instead evaluates each trial rho_u with:
  1. ONE call to solve_gcr() -- the thermal-only ODE solve, no OpenMC,
     using the model's initial flat-power guess instead of iterating the
     OpenMC<->thermal coupling to convergence.
  2. ONE OpenMC run (run_openmc_radial_power_profile) at that thermal
     state, with reduced particles/batches for speed.

This is an approximation: density_dep.log shows k_eff drifting by only
~0.5% across the full coupled iteration (1.014 -> 1.018), so a single
iteration's k_eff should be close to the fully-converged value, but it is
NOT guaranteed to equal it. Treat this script's output as a fast initial
estimate of the critical rho_u, then re-run the real
solve_fully_coupled() (gcr_with_openmc_density_dep_new_opacities_consistent_rho.py)
with that estimate to get the real, converged answer.

Requires the `keff` return value added to run_openmc_radial_power_profile
in openmc_input_density_dep.py (a 3-tuple return instead of 2) -- already
applied in this checkout.

This script does not run anything on its own import; running the search
itself only happens under `if __name__ == "__main__":`.
"""
import numpy as np

import gcr_with_openmc_density_dep as m

# Per-shell fuel volumes, fixed by geometry -- computed once.
_CORE_SHELL_VOLUMES = (4.0 / 3.0) * np.pi * (m.core_edges[1:] ** 3 - m.core_edges[:-1] ** 3)


def quick_keff(rho_u_trial, particles=3000, batches=20, inactive=5):
    """Evaluate k_eff and the volume-averaged fuel density for one trial
    rho_u, using a single thermal ODE solve + a single (cheap) OpenMC run
    instead of the full outer coupling loop."""
    m.rho_u = rho_u_trial  # update_pressure() reads the module global fresh each call

    results = m.solve_gcr(pool=None, verbose=False)

    core_temps = m.make_temperature_from_profile(results["profile"], m.core_centers, r_eps=m.r_eps)
    core_densities = m.rho_gas(core_temps, results["p"])
    prop_temps = m.make_linear_propellant_temperatures(
        results["ts"], m.t_inf, m.rc, m.wp, m.prop_centers
    )
    refl_temps = m.make_spherical_conduction_temperatures(
        m.rc + m.wp, results["ts"], m.rc + m.wp + m.wr, m.ti, m.refl_centers
    )

    _, _, keff = m.run_openmc_radial_power_profile(
        core_shell_temps_K=core_temps,
        propellant_shell_temps_K=prop_temps,
        reflector_shell_temps_K=refl_temps,
        rc_cm=m.rc,
        wp_cm=m.wp,
        wr_cm=m.wr,
        wv_cm=m.wv,
        total_power_w=m.qtot,
        fpct=m.fpct,
        fuel_density_g_cm3=core_densities,
        batches=batches,
        inactive=inactive,
        particles=particles,
    )

    avg_density = float(np.sum(core_densities * _CORE_SHELL_VOLUMES) / np.sum(_CORE_SHELL_VOLUMES))
    return keff, avg_density


def bisect_rho_u(rho_lo, rho_hi, tol=1e-2, max_iter=15, **quick_keff_kwargs):
    """Bisect rho_u for k_eff=1 using quick_keff() as the (approximate,
    single-OpenMC-run) evaluation. Mirrors find_critical_rho_u() in
    generate_homogenized_xs.py."""
    k_lo, _ = quick_keff(rho_lo, **quick_keff_kwargs)
    k_hi, _ = quick_keff(rho_hi, **quick_keff_kwargs)
    widen_tries = 0
    while not (k_lo < 1.0 < k_hi) and widen_tries < 4:
        if k_lo >= 1.0:
            rho_lo *= 0.5
            k_lo, _ = quick_keff(rho_lo, **quick_keff_kwargs)
        if k_hi <= 1.0:
            rho_hi *= 1.5
            k_hi, _ = quick_keff(rho_hi, **quick_keff_kwargs)
        widen_tries += 1
    if not (k_lo < 1.0 < k_hi):
        raise RuntimeError(
            f"Could not bracket k_eff=1: k(rho_u={rho_lo})={k_lo:.4f}, "
            f"k(rho_u={rho_hi})={k_hi:.4f}. Pass a wider [rho_lo, rho_hi]."
        )

    rho_mid, k_mid, rho_avg = rho_lo, k_lo, None
    for i in range(max_iter):
        rho_mid = 0.5 * (rho_lo + rho_hi)
        k_mid, rho_avg = quick_keff(rho_mid, **quick_keff_kwargs)
        print(f"  iter {i:2d}: rho_u={rho_mid:.6e} g/cm3  k_eff={k_mid:.5f}  "
              f"avg shell density={rho_avg:.6e} g/cm3")
        if abs(k_mid - 1.0) < tol:
            break
        if k_mid < 1.0:
            rho_lo = rho_mid
        else:
            rho_hi = rho_mid

    return rho_mid, k_mid, rho_avg


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Bracket chosen from density_dep.log: rho_u=0.01924 g/cm3 gave a
    # (fully coupled, converged) k_eff of ~1.01-1.02 -- so the true single-
    # iteration critical point should be at or a bit below that.
    p.add_argument("--rho-lo", type=float, default=0.012)
    p.add_argument("--rho-hi", type=float, default=0.0192)
    p.add_argument("--particles", type=int, default=3000)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--inactive", type=int, default=5)
    p.add_argument("--keff-tol", type=float, default=1e-2)
    p.add_argument("--max-iter", type=int, default=15)
    args = p.parse_args()

    print("-- quick (single-OpenMC-run) critical density search --")
    rho_star, k_star, rho_avg_star = bisect_rho_u(
        args.rho_lo, args.rho_hi,
        tol=args.keff_tol, max_iter=args.max_iter,
        particles=args.particles, batches=args.batches, inactive=args.inactive,
    )
    print(f"\ncritical rho_u (bisected)      = {rho_star:.6e} g/cm3")
    print(f"single-run k_eff at that rho_u = {k_star:.5f}")
    print(f"volume-averaged shell density  = {rho_avg_star:.6e} g/cm3  <-- use this")
    print("\nThis is a fast estimate from a single OpenMC run per trial density, "
          "not the fully-converged coupled solve. Re-run "
          "gcr_with_openmc_density_dep_new_opacities_consistent_rho.py's "
          "solve_fully_coupled() with rho_u set to the value above to confirm.")
