import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from constrained_DMRG.grow import anyon_grow_and_sweep
import matplotlib.pyplot as plt
from constrained_DMRG.entanglement import entanglement_entropy
from constrained_DMRG.central_charge import central_charge_fit, plot_entropy
import numpy as np

L = 49
chi = 32
Jeff = -1.3

TRIM = 0.2

PLOT_NORMAL = True
PLOT_LOG = True
PLOT_OCCUPATION = False
PLOT_BOND_DIMENSIONS = False

mps, E, E_before, growth_history, sweep_history = (
    anyon_grow_and_sweep(
        jeff=Jeff,
        chi_max=chi,
        max_sites=L,
        number_of_sweeps=20,
        tol=1e-9
    )
)

S, n, chi_I, chi_tau = entanglement_entropy(mps)

results = central_charge_fit(S, n, trim=TRIM)

print(f"Corrected central charge: {results['c_corrected']:.3f}")
print(f"Correction coefficient:   {results['A']:.3f}")

plot_entropy(
    results,
    chi=chi,
    Jeff=Jeff,
    plot_normal=PLOT_NORMAL,
    plot_log=PLOT_LOG
)

x = np.arange(L)

if PLOT_OCCUPATION:

    plt.figure(figsize=(9, 4))
    plt.plot(x, n)
    plt.xlabel("Fusion label")
    plt.ylabel(r"$P(\tau)$")
    plt.title(f"Occupation: L={L}, chi={chi}, Jeff={Jeff}")
    plt.tight_layout()


if PLOT_BOND_DIMENSIONS:

    plt.figure(figsize=(9, 4))

    plt.plot(x, chi_I, label=r"$\chi_{\mathbf{I}}$")
    plt.plot(x, chi_tau, label=r"$\chi_\tau$")
    plt.plot(x, chi_I + chi_tau, "--", label=r"$\chi$")

    plt.xlabel("Fusion label")
    plt.ylabel("Bond dimension")
    plt.legend()
    plt.tight_layout()


plt.show()