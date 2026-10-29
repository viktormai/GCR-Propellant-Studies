"""Overlay the temperature profiles produced by the two fuel-density-feedback
comparison variants (final vs. final_no_density_dep), restricted to the core
+ propellant region (r <= rc + wp). The reflector/vessel region beyond that
isn't part of the density-feedback comparison, so it's clipped out.

Run these first (each is a full coupled OpenMC solve, so this is not fast):
    python gcr_with_openmc_final.py
    python gcr_with_openmc_final_no_density_dep.py

Then run this script to plot both T(r) curves together over r in [0, rc+wp].
Reads the two CSVs each solve script writes (profile_final.csv,
profile_final_no_density_dep.csv) rather than re-running the coupled solve.
"""
import numpy as np
import matplotlib.pyplot as plt

# End of the propellant region (core radius + merged gap/wall/coolant
# thickness), matching rc/wh/ww/wc in gcr_with_openmc_final.py. Hardcoded
# here rather than imported so this script doesn't pay for
# gcr_with_openmc_final.py's module-level load_homogenized_xs()/OpenMC setup
# just to read two CSVs.
RC = 124.7736849
WP = 88.5863151 + 0.5 + 1.0
R_MAX = RC + WP

no_dep = np.genfromtxt("profile_final_no_density_dep.csv", delimiter=",", names=True)
with_dep = np.genfromtxt("profile_final.csv", delimiter=",", names=True)

no_dep = no_dep[no_dep["r_cm"] <= R_MAX]
with_dep = with_dep[with_dep["r_cm"] <= R_MAX]

plt.figure(figsize=(8, 5))
plt.plot(no_dep["r_cm"], no_dep["T_K"], lw=2, label="no fuel-density feedback")
plt.plot(with_dep["r_cm"], with_dep["T_K"], lw=2, ls="--", label="with fuel-density feedback")
plt.axvline(RC, ls=":", color="gray", lw=1)
plt.xlabel("Radius, cm")
plt.ylabel("Temperature, K")
plt.xlim(0.0, R_MAX)
plt.legend()
plt.tight_layout()
plt.savefig("gas_core_density_dependence_comparison2.png", dpi=300, bbox_inches="tight")
plt.savefig("gas_core_density_dependence_comparison2.pdf", dpi=300, bbox_inches="tight")
plt.show()
