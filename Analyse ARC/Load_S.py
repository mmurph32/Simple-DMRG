import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
import pickle
from time import perf_counter
from constrained_DMRG.central_charge import (
    central_charge_fit,
    plot_entropy
)

# ========================================
# Select simulation
# ========================================

L = 997
chi = 128
Jeff = -0.75

x_initial = 0
x_final = 0
tol = 1e-9

# ========================================
# Analysis settings
# ========================================

TRIM = 0.2

PLOT_NORMAL = True
PLOT_LOG = True
PLOT_OCCUPATION = True
PLOT_BOND_DIMENSIONS = True


# ========================================
# ARC analysis directory
# ========================================

ANALYSIS = Path(r"Y:\AGS_Anyons\analysis\10_week_M")

TAG = (
    f"constrained_chain_L={L}_chi={chi}_Jeff={float(Jeff)}"
    f"_xi={x_initial}_xf={x_final}"
    f"_tol={tol:.0e}"
)

# ========================================
# Load precomputed observables
# ========================================

with np.load(ANALYSIS / f"{TAG}.npz") as data:

    S = data["S"]
    n = data["n"]
    chi_I = data["chi_I"]
    chi_tau = data["chi_tau"]

# ========================================
# Central charge
# ========================================

results = central_charge_fit(S, n, trim=TRIM)

print(f"L={L}, chi={chi}, Jeff={Jeff}")
print(f"Central charge: {results['c_corrected']:.6f}")

plot_entropy(
    results,
    chi=chi,
    Jeff=Jeff,
    plot_normal=PLOT_NORMAL,
    plot_log=PLOT_LOG
)

# ========================================
# Occupation profile
# ========================================

x = np.arange(len(n))

if PLOT_OCCUPATION:

    plt.figure(figsize=(9, 4))
    plt.plot(x, n, ".-")

    plt.xlabel("Fusion label")
    plt.ylabel(r"$P(\tau)$")
    plt.title(f"L={L}, chi={chi}, Jeff={Jeff}")
    plt.tight_layout()
    plt.show()

# ========================================
# Bond dimensions
# ========================================

if PLOT_BOND_DIMENSIONS:

    plt.figure(figsize=(9, 4))

    plt.plot(x, chi_I, label=r"$\chi_{\mathbf{I}}$")
    plt.plot(x, chi_tau, label=r"$\chi_\tau$")
    plt.plot(x, chi_I + chi_tau, "--", label=r"$\chi$")

    plt.xlabel("Fusion label")
    plt.ylabel("Bond dimension")
    plt.title(f"L={L}, chi={chi}, Jeff={Jeff}")
    plt.legend()
    plt.tight_layout()
    plt.show()