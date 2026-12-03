import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from dmrg.central_charge import fit_central_charge_local

# Load data
L = 199
chi = 32
Jeff = -1.0
trim = 30


# Data directory
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data"

# Load data
S = np.load(DATA / f"anyon_entropy_L={L}_chi={chi}_Jeff={Jeff}.npy")
nn = np.load(DATA / f"anyon_nn_L={L}_chi={chi}_Jeff={Jeff}.npy")

# Fit with local observable correction
c, A, S_corrected, x = fit_central_charge_local(
    S, nn, trim=trim
)

ell = np.arange(1, L)
mask = (ell > trim) & (ell < L-trim)

# Fit corrected entropy to a straight line
slope, intercept = np.polyfit(
    x[mask], S_corrected[mask], 1
)

S_fit = slope*x + intercept

print(f"Central charge: c = {c:.6f}")
print(f"Correction coefficient A = {A:.6f}")


# Two plots vs bond position, sharing the y-axis
fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# Left: Original entropy
ax[0].scatter(ell[mask], S[mask],
              s=15, color="blue", label="Original")

ax[0].scatter(ell[~mask], S[~mask],
              s=10, marker="x", color="grey",
              label="Excluded")

ax[0].set_title("Original entropy")
ax[0].set_xlabel("Bond position")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

# Right: Corrected entropy
ax[1].scatter(ell[mask], S_corrected[mask],
              s=15, color="blue", label="Corrected")

ax[1].scatter(ell[~mask], S_corrected[~mask],
              s=10, marker="x", color="grey",
              label="Excluded")

ax[1].plot(ell, S_fit,
           color="red", linewidth=2,
           label=f"Fit: c = {c:.4f}")

ax[1].set_title("Corrected entropy")
ax[1].set_xlabel("Bond position")
ax[1].legend()

plt.tight_layout()
plt.show()



# Two plots with shared y-axis
fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

order = np.argsort(x)

# Left: Original entropy
ax[0].scatter(x[mask], S[mask],
              s=15, color="blue", label="Original")

ax[0].scatter(x[~mask], S[~mask],
              s=10, marker="x", color="grey",
              label="Excluded")

ax[0].set_title("Original entropy")
ax[0].set_xlabel(r"$\ln[\frac{2L}{\pi}\sin(\frac{\pi\ell}{L})]$")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

# Right: Corrected entropy
ax[1].scatter(x[mask], S_corrected[mask],
              s=15, color="blue", label="Corrected")

ax[1].scatter(x[~mask], S_corrected[~mask],
              s=10, marker="x", color="grey",
              label="Excluded")

ax[1].plot(x[order], S_fit[order],
           color="red", linewidth=2,
           label=f"Fit: c = {c:.4f}")

ax[1].set_title("Corrected entropy")
ax[1].set_xlabel(r"$\ln[\frac{2L}{\pi}\sin(\frac{\pi\ell}{L})]$")
ax[1].legend()

plt.tight_layout()
plt.show()
