import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dmrg.central_charge import fit_central_charge_local

# ========================================
# Parameters
# ========================================

L = 499
chi = 128
Jeff = -1.0
trim = 100

x_initial = 0
x_final = 0

shift = 0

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
proj = np.load(RUN / f"anyon_P1_{SUFFIX}.npy")

# ========================================
# Align projector with entropy cuts
# ========================================

ell = np.arange(1, L)

P = np.full(L - 1, np.nan)

for j in range(len(proj)):

    i = j + shift

    if 0 <= i < len(P):
        P[i] = proj[j]

# ========================================
# Central charge fit
# ========================================

x = np.log(
    (2 * L / np.pi) * np.sin(np.pi * ell / L)
)

mask = (
    (ell > trim)
    & (ell < L - trim)
    & np.isfinite(P)
)

# Fit S = a + (c/6)*x + A*P
X = np.column_stack([
    np.ones(mask.sum()),
    x[mask],
    P[mask] 
])

a, slope, A = np.linalg.lstsq(
    X, S[mask], rcond=None
)[0]

c = 6 * slope

S_corrected = S - A * P
S_fit = a + slope * x

c_raw = 6 * np.polyfit(x[mask], S[mask], 1)[0]

print(f"Raw central charge:       c = {c_raw:.6f}")
print(f"Projector-corrected:      c = {c:.6f}")
print(f"Correction coefficient:   A = {A:.6f}")

# ========================================
# Plot 1: Entropy vs bond position
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

ax[0].scatter(
    ell[mask], S[mask],
    s=15, color="blue", label="Original"
)

ax[0].scatter(
    ell[~mask], S[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[0].set_title("Original entropy")
ax[0].set_xlabel("Bond position")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

ax[1].scatter(
    ell[mask], S_corrected[mask],
    s=15, color="blue", label="Corrected"
)

ax[1].scatter(
    ell[~mask], S_corrected[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[1].plot(
    ell, S_fit,
    color="red", linewidth=2,
    label=f"Fit: c = {c:.4f}"
)

ax[1].set_title("Projector-corrected entropy")
ax[1].set_xlabel("Bond position")
ax[1].legend()

plt.tight_layout()
plt.show()

# ========================================
# Plot 2: Entropy vs conformal coordinate
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

order = np.argsort(x)

ax[0].scatter(
    x[mask], S[mask],
    s=15, color="blue", label="Original"
)

ax[0].scatter(
    x[~mask], S[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[0].set_title("Original entropy")
ax[0].set_xlabel(
    r"$\ln[\frac{2L}{\pi}\sin(\frac{\pi\ell}{L})]$"
)
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

ax[1].scatter(
    x[mask], S_corrected[mask],
    s=15, color="blue", label="Corrected"
)

ax[1].scatter(
    x[~mask], S_corrected[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[1].plot(
    x[order], S_fit[order],
    color="red", linewidth=2,
    label=f"Fit: c = {c:.4f}"
)

ax[1].set_title("Projector-corrected entropy")
ax[1].set_xlabel(
    r"$\ln[\frac{2L}{\pi}\sin(\frac{\pi\ell}{L})]$"
)
ax[1].legend()

plt.tight_layout()
plt.show()

# ========================================
# Optional Plot 3: Entropy and projector
# ========================================

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(ell, S, ".-")
ax[0].set_ylabel("Entropy")

ax[1].plot(ell, P, ".-")
ax[1].set_ylabel(r"$\langle P^{(1)}_{i,i+1}\rangle$")
ax[1].set_xlabel("Bond position")

plt.tight_layout()
plt.show()
