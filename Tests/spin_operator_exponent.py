import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data"

L = 199
chi = 32
Jeff = -1.0
trim = 40

OUTPUTS = Path(r"Z:\projects\AGS_Anyons\outputs\8_Week_M")

RUN_NAME = f"golden_chain_L={L}_chi={chi}_Jeff={Jeff}"

RUN = OUTPUTS / RUN_NAME

# ========================================
# Load data
# ========================================

nn = np.load(RUN / f"anyon_nn_L={L}_chi={chi}_Jeff={Jeff}.npy")

# Reconstruct hard-boson occupation
n = np.zeros(L)
n[0] = 1

for i in range(L - 1):
    n[i+1] = 1 - nn[i] - n[i]

# Local dimerisation
D = np.abs(n[:-1] - n[1:])

ell = np.arange(1, L)

# Conformal distance
x = np.log(
    (L / np.pi) * np.sin(np.pi * ell / L)
)

mask = (ell > trim) & (ell < L - trim)

# Fit D = B * distance^(-d)
slope, intercept = np.polyfit(
    x[mask], np.log(D[mask]), 1
)

d = -slope
D_fit = np.exp(intercept + slope*x)

print(f"Scaling dimension: d = {d:.6f}")
print("Exact value: d = 0.075")

fig, ax = plt.subplots(2, 1, figsize=(10, 7))

ax[0].plot(np.arange(1, L+1), n, ".-")
ax[0].set_ylabel("Occupation")

ax[1].plot(ell, D, ".", label="DMRG")
ax[1].plot(ell[mask], D_fit[mask], "r-",
           label=f"Fit: d = {d:.5f}")

ax[1].set_xlabel("Position")
ax[1].set_ylabel("Dimerisation")
ax[1].legend()

plt.tight_layout()
plt.show()

