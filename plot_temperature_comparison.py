"""Overlay the converged core temperature distribution T(r) for the three
propellant variants (H1/protium, He4, D2/deuterium) on one plot.

Each propellant directory writes its own profile CSV (r_cm, T_K) when its
fuel-density-feedback ("_density_dep") solve script is run to convergence:
    python H1_propellant/gcr_with_openmc_density_dep.py
    python He_propellant/gcr_with_openmc_density_dep.py
    python H2_propellant/gcr_with_openmc_density_dep.py

This script does not re-run any of those (each is a full coupled OpenMC
solve); it only reads the three CSVs they leave behind and plots them
together, with the core/propellant/reflector boundaries marked.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> (directory, profile CSV, plot color)
PROPELLANTS = [
    ("H1 (protium)",       "H1_propellant", "tab:blue"),
    ("He4 (helium)",       "He_propellant", "tab:orange"),
    ("D2 (deuterium)",     "H2_propellant", "tab:green"),
]
PROFILE_CSV = "profile_density_dep.csv"

# Core/propellant/reflector geometry (cm), shared by all three propellant
# variants as of this writing -- each is a copy of the same
# rc/wh/ww/wc/wr constants defined at the top of its own gcr_with_openmc*.py.
# Update these if any propellant's geometry is changed independently.
RC = 124.7736849                  # core (fuel) outer radius
WP = 88.5863151 + 0.5 + 1.0       # propellant region thickness (gap+wall+coolant)
WR = 30.48                        # reflector thickness

R_PROP_END = RC + WP              # propellant / reflector boundary
R_REFL_END = RC + WP + WR         # reflector outer edge


def load_profile(directory, filename):
    path = os.path.join(HERE, directory, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run {directory}/gcr_with_openmc_density_dep.py "
            f"to convergence first (it writes {filename})."
        )
    data = np.genfromtxt(path, delimiter=",", names=True)
    return data["r_cm"], data["T_K"]


def main():
    fig, ax = plt.subplots(figsize=(9, 6))

    for label, directory, color in PROPELLANTS:
        r, T = load_profile(directory, PROFILE_CSV)
        ax.plot(r, T, lw=2, color=color, label=label)

    # Shade the three regions and mark their boundaries.
    ax.axvspan(0.0, RC, color="tab:red", alpha=0.06)
    ax.axvspan(RC, R_PROP_END, color="tab:gray", alpha=0.08)
    ax.axvspan(R_PROP_END, R_REFL_END, color="tab:purple", alpha=0.06)

    for r_bound in (RC, R_PROP_END, R_REFL_END):
        ax.axvline(r_bound, ls="--", color="black", lw=0.8)

    y_top = ax.get_ylim()[1]
    label_y = y_top * 0.97
    ax.text(0.5 * RC, label_y, "Core", ha="center", va="top")
    ax.text(0.5 * (RC + R_PROP_END), label_y, "Propellant", ha="center", va="top")
    ax.text(0.5 * (R_PROP_END + R_REFL_END), label_y, "Reflector", ha="center", va="top")

    ax.set_xlabel("Radius, cm")
    ax.set_ylabel("Temperature, K")
    ax.set_title("Core temperature distribution by propellant")
    ax.set_xlim(0.0, R_REFL_END)
    ax.legend()
    fig.tight_layout()
    fig.savefig("temperature_comparison_H1_He4_D2.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
