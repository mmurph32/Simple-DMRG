import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ========================================
# Parameters
# ========================================

L = 103
chi = 32
Jeff = -1.0
trim = 20

shift = 0  # Try 0 or 1

# ========================================
# Load local data
# ========================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data"

S = np.load(DATA / f"anyon_entropy_L={L}_chi={chi}_Jeff={Jeff}.npy")
proj = np.load(DATA / f"anyon_P1_L={L}_chi={chi}_Jeff={Jeff}.npy")


# ========================================
# Align projector with entropy cuts
# ========================================

ell = np.arange(1, L)

P = np.full(L - 1, np.nan)

if shift == 0:
    P[:-1] = proj
else:
    P[1:] = proj

# ========================================
# Central charge fit
# ========================================
# ========================================
# Central charge fit
# ========================================

trim = 20

N = L - 1

j = np.arange(L)

# Exclude the two endpoints
mask = (j > trim) & (j < N - trim)

x = np.full(L, np.nan)

x[1:-1] = np.log(
    N * np.sin(np.pi * j[1:-1] / N)
)

# Fit S = a + (c/6)*x + b*n

X = np.column_stack([
    np.ones(mask.sum()),
    x[mask],
    n[mask]
])

a, slope, b = np.linalg.lstsq(
    X, S_anyon[mask], rcond=None
)[0]

c = 6 * slope

S_corrected = S_anyon - b*n
S_fit = a + slope*x

c_raw = 6 * np.polyfit(
    x[mask], S_anyon[mask], 1
)[0]

print(f"Raw central charge:       {c_raw:.6f}")
print(f"Corrected central charge: {c:.6f}")
print(f"Correction coefficient:   {b:.6f}")

# ========================================
# Plot original and corrected entropy
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

ax[0].plot(j, S_anyon, ".-", label="Original")
ax[0].set_title("Charge-resolved entropy")
ax[0].set_xlabel("Position")
ax[0].set_ylabel("Entropy")
ax[0].legend()

ax[1].scatter(
    j[mask], S_corrected[mask],
    s=15, color="blue", label="Corrected"
)

ax[1].scatter(
    j[~mask], S_corrected[~mask],
    s=10, color="grey", label="Excluded"
)

ax[1].plot(
    j, S_fit, color="red",
    label=f"Fit: c = {c:.4f}"
)

ax[1].set_title("Occupation-corrected entropy")
ax[1].set_xlabel("Position")
ax[1].legend()

plt.tight_layout()
plt.show()