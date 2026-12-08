import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ========================================
# Parameters
# ========================================

L = 499
chi = 128
Jeff = 1.0
trim = int(0.2 * L)

x_initial = 0
x_final = 0

tag = "shared_entropy"

A_manual = None  # None = automatic fit
                 # 0 = no correction

# ========================================
# Results directory
# ========================================

OUTPUTS = Path(r"Z:\projects\AGS_Anyons\outputs\9_Week_M")

RUN_NAME = (
    f"golden_chain_L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
)

if tag:
    RUN_NAME += f"_{tag}"

RUN = OUTPUTS / RUN_NAME

print("Run directory:", RUN)
print("Directory exists:", RUN.exists())

if RUN.exists():
    for file in RUN.glob("*.npy"):
        print(file.name)

# ========================================
# Load data
# ========================================

SUFFIX = f"L={L}_chi={chi}_Jeff={Jeff}"

S = np.load(RUN / f"anyon_entropy_resolved_{SUFFIX}.npy")
n = np.load(RUN / f"anyon_n_{SUFFIX}.npy")

S_old = np.load(RUN / f"anyon_entropy_{SUFFIX}.npy")

# ========================================
# Verify boundary charges
# ========================================

# print(f"Left boundary  P(tau): {n[0]:.8f}")
# print(f"Right boundary P(tau): {n[-1]:.8f}")

# ========================================
# Physical anyon positions
# ========================================

# L fusion labels = N physical anyons
N = L - 1

j = np.arange(L)

assert len(S) == L
assert len(n) == L

# ========================================
# Conformal distance and window
# ========================================

x = np.full(L, np.nan)

x[1:-1] = np.log(
    (2 * N / np.pi) * np.sin(np.pi * j[1:-1] / N)
)

mask = (
    (j > trim)
    & (j < N - trim)
    & np.isfinite(x)
)

# ========================================
# Raw central charge fit
# ========================================

slope_raw, a_raw = np.polyfit(
    x[mask], S[mask], 1
)

c_raw = 6 * slope_raw
S_raw_fit = a_raw + slope_raw * x

# ========================================
# Occupation-corrected central charge fit
# ========================================

# Fit S = a + (c/6)*x + A*n

if A_manual is None:

    X = np.column_stack([
        np.ones(mask.sum()),
        x[mask],
        n[mask]
    ])

    a, slope, A = np.linalg.lstsq(
        X, S[mask], rcond=None
    )[0]

else:

    A = A_manual

    slope, a = np.polyfit(
        x[mask], (S - A*n)[mask], 1
    )

c = 6 * slope

S_corrected = S - A*n
S_fit = a + slope*x

# ========================================
# Results
# ========================================

c_exact = 0.7 if Jeff < 0 else 0.8

print(f"Raw central charge:       c = {c_raw:.6f}")
print(f"Corrected central charge: c = {c:.6f}")
# print(f"Expected central charge:  c = {c_exact:.6f}")
print(f"Correction coefficient:   A = {A:.6f}")

print(
    f"Relative error: "
    f"{100*abs(c-c_exact)/c_exact:.4f}%"
)

print(
    f"Correlation between x and n: "
    f"{np.corrcoef(x[mask], n[mask])[0, 1]:.8f}"
)

# ========================================
# Plot 1: Entropy vs fusion label position
# ========================================

# fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# ax[0].scatter(
#     j[mask], S[mask],
#     s=15, color="blue", label="Original"
# )

# ax[0].scatter(
#     j[~mask], S[~mask],
#     s=10, marker="x", color="grey",
#     label="Excluded"
# )

# ax[0].set_title("Charge-resolved entropy")
# ax[0].set_xlabel("Fusion label position")
# ax[0].set_ylabel("Entanglement entropy")
# ax[0].legend()

# ax[1].scatter(
#     j[mask], S_corrected[mask],
#     s=15, color="blue", label="Corrected"
# )

# ax[1].scatter(
#     j[~mask], S_corrected[~mask],
#     s=10, marker="x", color="grey",
#     label="Excluded"
# )

# ax[1].plot(
#     j, S_fit,
#     color="red", linewidth=2,
#     label=f"Fit: c = {c:.4f}"
# )

# ax[1].set_title("Occupation-corrected entropy")
# ax[1].set_xlabel("Fusion label position")
# ax[1].legend()

# fig.suptitle(
#     f"L={L}, chi={chi}, Jeff={Jeff}, "
#     f"BC=({x_initial},{x_final})"
# )

# plt.tight_layout()
# plt.show()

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

ax[0].set_title("Charge-resolved entropy")
ax[0].set_xlabel(
    r"$\ln[\frac{2N}{\pi}\sin(\frac{\pi j}{N})]$"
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

ax[1].set_title("Occupation-corrected entropy")
ax[1].set_xlabel(
    r"$\ln[\frac{2N}{\pi}\sin(\frac{\pi j}{N})]$"
)
ax[1].legend()

plt.tight_layout()
plt.show()

# # ========================================
# # Plot 3: Entropy and single-site occupation
# # ========================================

# fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# ax[0].plot(j, S, ".-")
# ax[0].set_ylabel("Charge-resolved entropy")
# ax[0].set_title(f"L={L}, chi={chi}, Jeff={Jeff}")

# ax[1].plot(j, n, ".-")
# ax[1].set_ylabel(r"$\langle n_j\rangle$")
# ax[1].set_xlabel("Fusion label position")

# plt.tight_layout()
# plt.show()

# # ========================================
# # Plot 4: Compare entropy definitions
# # ========================================

# plt.figure(figsize=(12, 5))

# plt.plot(
#     np.arange(1, L) - 0.5,
#     S_old, ".-",
#     label="Conventional MPS entropy"
# )

# plt.plot(
#     j, S, ".-",
#     label="Charge-resolved entropy"
# )

# plt.xlabel("Position")
# plt.ylabel("Entanglement entropy")
# plt.title(f"L={L}, chi={chi}, Jeff={Jeff}")
# plt.legend()

# plt.tight_layout()
# plt.show()