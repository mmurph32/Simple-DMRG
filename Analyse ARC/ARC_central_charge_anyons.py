import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dmrg.central_charge import fit_central_charge_local
# ========================================
# Parameters
# ========================================

L = 103
chi = 32
Jeff = -1.0
trim = 10

x_initial = 1
x_final = 1

tag = ""

# ========================================
# Results directory
# ========================================

OUTPUTS = Path(r"Z:\projects\AGS_Anyons\outputs")

RUN_NAME = (
    f"golden_chain_L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
)

if tag:
    RUN_NAME += f"_{tag}"

RUN = OUTPUTS / RUN_NAME

# ========================================
# Load data
# ========================================

SUFFIX = f"L={L}_chi={chi}_Jeff={Jeff}"

S = np.load(RUN / f"anyon_entropy_{SUFFIX}.npy")
nn = np.load(RUN / f"anyon_nn_{SUFFIX}.npy")

# ========================================
# Central charge fit
# ========================================

c, A, S_corrected, x = fit_central_charge_local(
    S, nn, trim=trim
)

ell = np.arange(1, L)
mask = (ell > trim) & (ell < L - trim)

slope, intercept = np.polyfit(x[mask], S_corrected[mask], 1)
S_fit = slope * x + intercept

print(f"Central charge: c = {c:.6f}")
#print(f"Correction coefficient A = {A:.6f}")

# ========================================
# Plot 1: Entropy vs bond position
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

ax[0].scatter(ell[mask], S[mask], s=15, color="blue", label="Original")
ax[0].scatter(ell[~mask], S[~mask], s=10, marker="x",
              color="grey", label="Excluded")
ax[0].set_title("Original entropy")
ax[0].set_xlabel("Bond position")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

ax[1].scatter(ell[mask], S_corrected[mask], s=15,
              color="blue", label="Corrected")
ax[1].scatter(ell[~mask], S_corrected[~mask], s=10,
              marker="x", color="grey", label="Excluded")
ax[1].plot(ell, S_fit, color="red", linewidth=2,
           label=f"Fit: c = {c:.4f}")
ax[1].set_title("Corrected entropy")
ax[1].set_xlabel("Bond position")
ax[1].legend()

plt.tight_layout()
plt.show()

# ========================================
# Plot 2: Entropy vs conformal coordinate
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

order = np.argsort(x)

ax[0].scatter(x[mask], S[mask], s=15, color="blue", label="Original")
ax[0].scatter(x[~mask], S[~mask], s=10, marker="x",
              color="grey", label="Excluded")
ax[0].set_title("Original entropy")
ax[0].set_xlabel(r"$\ln[\frac{2L}{\pi}\sin(\frac{\pi\ell}{L})]$")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

ax[1].scatter(x[mask], S_corrected[mask], s=15,
              color="blue", label="Corrected")
ax[1].scatter(x[~mask], S_corrected[~mask], s=10,
              marker="x", color="grey", label="Excluded")
ax[1].plot(x[order], S_fit[order], color="red", linewidth=2,
           label=f"Fit: c = {c:.4f}")
ax[1].set_title("Corrected entropy")
ax[1].set_xlabel(r"$\ln[\frac{2L}{\pi}\sin(\frac{\pi\ell}{L})]$")
ax[1].legend()

plt.tight_layout()
plt.show()


# ell = np.arange(1, L)

# fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# ax[0].plot(ell, S, ".-")
# ax[0].set_ylabel("Entropy")
# ax[0].set_title(f"L={L}, chi={chi}, Jeff={Jeff}")

# ax[1].plot(ell, nn, ".-")
# ax[1].set_ylabel(r"$\langle n_i n_{i+1}\rangle$")
# ax[1].set_xlabel("Bond position")

# plt.tight_layout()
# plt.show()

