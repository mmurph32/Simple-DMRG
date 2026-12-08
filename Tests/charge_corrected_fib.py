import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from AGS_Anyon_Model.anyon_idmrg import anyon_grow_and_sweep
from dmrg.entanglement import entanglement_entropy
from AGS_Anyon_Model.anyon_entanglement import anyon_entanglement_entropy

# ========================================
# Parameters
# ========================================

L = 103
chi = 32
Jeff = 0.25

x_initial = 0
x_final = 0

# 0 = identity, 1 = tau
# Jeff = +1: Potts, c = 0.8, L = 3k + 1
# Jeff = -1: TCI,   c = 0.7, L = 2k + 1

# ========================================
# DMRG
# ========================================

mps, E, E_before, history = anyon_grow_and_sweep(
    jeff=Jeff,
    chi_max=chi,
    max_sites=L,
    penalty=50,
    boundary_penalty=50,
    number_of_sweeps=5,
    tol=1e-9,
    verbose=True,
    x_initial=x_initial,
    x_final=x_final
)

# ========================================
# Entropy and occupation
# ========================================

S = entanglement_entropy(mps)

S_anyon, n = anyon_entanglement_entropy(mps)

# n = probability of tau

# print(f"Ground-state energy: {E:.10f}")
# print(f"Left boundary  P(tau): {n[0]:.8f}")
# print(f"Right boundary P(tau): {n[-1]:.8f}")

# ========================================
# Save data
# ========================================

DATA = ROOT / "Data"
DATA.mkdir(exist_ok=True)

SUFFIX = (
    f"L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
)

np.save(DATA / f"anyon_entropy_{SUFFIX}.npy", S)
np.save(DATA / f"anyon_entropy_resolved_{SUFFIX}.npy", S_anyon)
np.save(DATA / f"anyon_n_{SUFFIX}.npy", n)

print("Data saved.")

# # ========================================
# # Plot 1: Compare entropy definitions
# # ========================================

# plt.figure(figsize=(12, 5))

# plt.plot(
#     np.arange(1, L) - 0.5,
#     S, ".-", label="Conventional MPS entropy"
# )

# plt.plot(
#     np.arange(L),
#     S_anyon, ".-", label="Charge-resolved entropy"
# )

# plt.xlabel("Position")
# plt.ylabel("Entanglement entropy")
# plt.title(f"L={L}, chi={chi}, Jeff={Jeff}, xi={x_initial}, xf={x_final}")
# plt.legend()
# plt.tight_layout()
# plt.show()

# # ========================================
# # Plot 2: Density profile
# # ========================================

# plt.figure(figsize=(12, 4))

# plt.plot(np.arange(L), n, "o-", markersize=3)

# plt.xlabel("Fusion label position")
# plt.ylabel(r"$\langle n_i\rangle$")
# plt.title(f"L={L}, chi={chi}, Jeff={Jeff}, xi={x_initial}, xf={x_final}")
# plt.ylim(-0.05, 1.05)

# plt.tight_layout()
# plt.show()