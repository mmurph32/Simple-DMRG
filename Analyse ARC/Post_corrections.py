import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ========================================
# Parameters
# ========================================

L = 499
chi = 128
Jeff = -1.0
trim = 100

x_initial = 0
x_final = 0

shift = -1
tag = ""

period = 2 if Jeff < 0 else 3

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
# Conformal distance
# ========================================

x = np.log(
    (2 * L / np.pi) * np.sin(np.pi * ell / L)
)

mask = (
    (ell > trim)
    & (ell < L - trim)
    & np.isfinite(P)
)

# ========================================
# Step 1: Raw central charge fit
# ========================================

slope_raw, a_raw = np.polyfit(x[mask], S[mask], 1)

c_raw = 6 * slope_raw
S_raw_fit = a_raw + slope_raw * x

# ========================================
# Step 2: Isolate oscillatory contributions
# ========================================

S_osc = 2*S[1:-1] - S[:-2] - S[2:]
P_osc = 2*P[1:-1] - P[:-2] - P[2:]

# Normalise the filter for the relevant period
factor = 2 - 2*np.cos(2*np.pi / period)

S_osc /= factor
P_osc /= factor

valid = (
    mask[:-2]
    & mask[1:-1]
    & mask[2:]
    & np.isfinite(P_osc)
)

# ========================================
# Step 3: Fit correction coefficient only
# ========================================

denominator = np.dot(P_osc[valid], P_osc[valid])

if denominator < 1e-20:
    raise ValueError("Projector oscillations are too small to fit A")

A = (
    np.dot(P_osc[valid], S_osc[valid])
    / denominator
)

# Remove local projector contribution
S_corrected = S - A * P

# ========================================
# Step 4: Fit central charge independently
# ========================================

slope, a = np.polyfit(
    x[mask], S_corrected[mask], 1
)

c = 6 * slope
S_fit = a + slope * x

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
    s=10, marker="x", color="grey", label="Excluded"
)

ax[0].plot(
    ell, S_raw_fit,
    color="red", linewidth=2,
    label=f"Fit: c = {c_raw:.4f}"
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
    s=10, marker="x", color="grey", label="Excluded"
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
    s=10, marker="x", color="grey", label="Excluded"
)

ax[0].plot(
    x[order], S_raw_fit[order],
    color="red", linewidth=2,
    label=f"Fit: c = {c_raw:.4f}"
)

ax[0].set_title("Original entropy")
ax[0].set_xlabel("Log conformal distance")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

ax[1].scatter(
    x[mask], S_corrected[mask],
    s=15, color="blue", label="Corrected"
)

ax[1].scatter(
    x[~mask], S_corrected[~mask],
    s=10, marker="x", color="grey", label="Excluded"
)

ax[1].plot(
    x[order], S_fit[order],
    color="red", linewidth=2,
    label=f"Fit: c = {c:.4f}"
)

ax[1].set_title("Projector-corrected entropy")
ax[1].set_xlabel("Log conformal distance")
ax[1].legend()

plt.tight_layout()
plt.show()

# ========================================
# Plot 3: Isolated oscillations
# ========================================

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(ell[1:-1], S_osc, ".-", label="Entropy")
ax[0].plot(ell[1:-1], A*P_osc, ".-", label="Scaled projector")
ax[0].set_ylabel("Oscillatory contribution")
ax[0].legend()

ax[1].plot(ell[1:-1], S_osc - A*P_osc, ".-")
ax[1].set_ylabel("Remaining oscillations")
ax[1].set_xlabel("Bond position")

plt.tight_layout()
plt.show()