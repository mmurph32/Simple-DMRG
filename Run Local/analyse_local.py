import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
import pickle
from constrained_DMRG.checkpoint import load_mps
from constrained_DMRG.entanglement import entanglement_entropy
from constrained_DMRG.central_charge import (
    central_charge_fit,
    plot_entropy
)

# ========================================
# Select simulation
# ========================================

L = 103
chi = 32
Jeff = -3

x_initial = 0
x_final = 0
tol = 1e-9

# ========================================
# Analysis settings
# ========================================

TRIM = 0.2

PLOT_NORMAL = True
PLOT_LOG = True
PLOT_OCCUPATION = False
PLOT_BOND_DIMENSIONS = False

# ========================================
# Load results
# ========================================

TAG = (
    f"L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
    f"_tol={tol:.0e}"
)

OUTPUT = ROOT / "outputs" / "constrained" / TAG

mps = load_mps(OUTPUT / "mps.pkl")

with open(OUTPUT / "history.pkl", "rb") as f:
    history = pickle.load(f)

# ========================================
# Convergence
# ========================================

sweeps = history["sweeps"]

print(f"L={L}, chi={chi}, Jeff={Jeff}")
print(f"Energy: {history['energy']:.12f}")
# print(f"Polishing sweeps: {len(sweeps)}")

# if sweeps:
#     print(f"Converged: {sweeps[-1]['delta_E'] < tol}")
#     print(f"Final dE: {sweeps[-1]['delta_E']:.3e}")
#     print(f"Max discarded: {sweeps[-1]['max_discarded']:.3e}")

# ========================================
# Entanglement and central charge
# ========================================

S, n, chi_I, chi_tau = entanglement_entropy(mps)

results = central_charge_fit(S, n, trim=TRIM)

print(f"Central charge: {results['c_corrected']:.4f}")
#print(f"Correction coefficient:   {results['A']:.4f}")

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

x = np.arange(L)

if PLOT_OCCUPATION:

    plt.figure(figsize=(9, 4))
    plt.plot(x, n)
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