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
# Conformal distance and window
# ========================================

ell = np.arange(1, L)

x = np.log(
    (2 * L / np.pi) * np.sin(np.pi * ell / L)
)

mask = (ell > trim) & (ell < L - trim)

# ========================================
# Step 1: Fit original entropy
# ========================================

slope_raw, a_raw = np.polyfit(
    x[mask], S[mask], 1
)

c_raw = 6 * slope_raw

S_raw_fit = a_raw + slope_raw * x

# ========================================
# Step 2: Calculate residual
# ========================================

residual = S - S_raw_fit

# Remove constant offset from correlator
nn_centered = nn - np.mean(nn[mask])

# ========================================
# Step 3: Fit correlator to residual
# ========================================

denominator = np.dot(
    nn_centered[mask], nn_centered[mask]
)

if denominator < 1e-20:
    raise ValueError("Correlator variation too small to fit A")

A = np.dot(
    nn_centered[mask], residual[mask]
) / denominator

correction = A * nn_centered

# ========================================
# Step 4: Correct entropy and refit
# ========================================

S_corrected = S - correction

slope, intercept = np.polyfit(
    x[mask], S_corrected[mask], 1
)

c = 6 * slope

S_fit = slope * x + intercept

print(f"Raw central charge:       c = {c_raw:.6f}")
print(f"Corrected central charge: c = {c:.6f}")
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
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[1].plot(
    ell, S_fit,
    color="red", linewidth=2,
    label=f"Fit: c = {c:.4f}"
)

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

ax[0].scatter(
    x[mask], S[mask],
    s=15, color="blue", label="Original"
)

ax[0].scatter(
    x[~mask], S[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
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
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[1].plot(
    x[order], S_fit[order],
    color="red", linewidth=2,
    label=f"Fit: c = {c:.4f}"
)

ax[1].set_title("Corrected entropy")
ax[1].set_xlabel("Log conformal distance")
ax[1].legend()

plt.tight_layout()
plt.show()

# ========================================
# Plot 3: Entropy and local correlator
# ========================================

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(ell, S, ".-")
ax[0].set_ylabel("Entropy")

ax[1].plot(ell, nn, ".-")
ax[1].set_ylabel(r"$\langle n_i n_{i+1}\rangle$")
ax[1].set_xlabel("Bond position")

plt.tight_layout()
plt.show()

# ========================================
# Plot 4: Residual and fitted correction
# Windowed region only
# ========================================

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(
    ell[mask], residual[mask],
    ".-", label="Original residual"
)

ax[0].plot(
    ell[mask], correction[mask],
    ".-", label="Fitted correction"
)

ax[0].set_ylabel("Entropy residual")
ax[0].legend()

ax[1].plot(
    ell[mask],
    (S_corrected - S_fit)[mask],
    ".-"
)

ax[1].axhline(0, color="black", linestyle="--")
ax[1].set_ylabel("Corrected residual")
ax[1].set_xlabel("Bond position")

plt.tight_layout()
plt.show()