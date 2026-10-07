"""Overlay the temperature profiles produced by the two density-dependence
comparison variants.

Run these first (each is a full coupled OpenMC solve, so this is not fast):
    python gcr_with_openmc_no_density_dep.py
    python gcr_with_openmc_density_dep.py

Then run this script to plot both T(r) curves together.
"""
import numpy as np
import matplotlib.pyplot as plt

no_dep = np.load("profile_no_density_dep.npz")
with_dep = np.load("profile_density_dep.npz")

plt.figure(figsize=(8, 5))
plt.plot(no_dep["r"], no_dep["T"], lw=2, label="no fuel-density feedback")
plt.plot(with_dep["r"], with_dep["T"], lw=2, ls="--", label="with fuel-density feedback")
plt.xlabel("Radius, cm")
plt.ylabel("Temperature, K")
plt.title("Effect of fuel-density feedback on the temperature distribution")
plt.legend()
plt.tight_layout()
plt.savefig("gas_core_density_dependence_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
