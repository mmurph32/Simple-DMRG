import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from pathlib import Path


L = 103
chi = 32
Jeff = 0.25
trim = int(L * 0.2)

x_initial = 0
x_final = 0

A_manual = None

SUFFIX = (
    f"L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data"

#
S = np.load(DATA / f"anyon_entropy_resolved_{SUFFIX}.npy")
n = np.load(DATA / f"anyon_n_{SUFFIX}.npy")

# ========================================
# Physical anyon positions
# ========================================

# L fusion labels correspond to N physical anyons
N = L - 1

j = np.arange(L)

assert len(S) == L
assert len(n) == L

# ========================================
# Conformal distance and window
# ========================================

x = np.full(L, np.nan)

# Exclude endpoints where conformal distance is zero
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

print(f"Raw central charge:       c = {c_raw:.6f}")
print(f"Corrected central charge: c = {c:.6f}")
print(f"Correction coefficient:   A = {A:.6f}")

print(
    f"Correlation between x and n: "
    f"{np.corrcoef(x[mask], n[mask])[0, 1]:.8f}"
)

# ========================================
# Plot 1: Entropy vs fusion label position
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

ax[0].scatter(
    j[mask], S[mask],
    s=15, color="blue", label="Original"
)

ax[0].scatter(
    j[~mask], S[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[0].plot(
    j, S_raw_fit,
    color="red", linewidth=2,
    label=f"Fit: c = {c_raw:.4f}"
)

ax[0].set_title("Charge-resolved entropy")
ax[0].set_xlabel("Fusion label position")
ax[0].set_ylabel("Entanglement entropy")
ax[0].legend()

ax[1].scatter(
    j[mask], S_corrected[mask],
    s=15, color="blue", label="Corrected"
)

ax[1].scatter(
    j[~mask], S_corrected[~mask],
    s=10, marker="x", color="grey",
    label="Excluded"
)

ax[1].plot(
    j, S_fit,
    color="red", linewidth=2,
    label=f"Fit: c = {c:.4f}"
)

ax[1].set_title("Occupation-corrected entropy")
ax[1].set_xlabel("Fusion label position")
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

# ========================================
# Plot 3: Entropy and single-site occupation
# ========================================

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(j, S, ".-")
ax[0].set_ylabel("Charge-resolved entropy")
ax[0].set_title(f"L={L}, chi={chi}, Jeff={Jeff}")

ax[1].plot(j, n, ".-")
ax[1].set_ylabel(r"$\langle n_j\rangle$")
ax[1].set_xlabel("Fusion label position")

plt.tight_layout()
plt.show()


# ========================================
# Fourier analysis of density
# ========================================

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for axis, density, title in [
    (ax[0], n, "Full density profile"),
    (ax[1], n[mask], "Bulk density profile")
]:

    # Remove average density
    density = density - np.mean(density)

    # Fourier transform
    q = 2 * np.pi * np.fft.rfftfreq(len(density))
    F = np.abs(np.fft.rfft(density)) / len(density)

    axis.plot(q / np.pi, F, ".-")

    axis.axvline(
        0.5, color="red", linestyle="--",
        label=r"$q=\pi/2$ (Period 4)"
    )

    axis.axvline(
        2/3, color="orange", linestyle="--",
        label=r"$q=2\pi/3$ (Period 3)"
    )

    axis.axvline(
        1.0, color="green", linestyle="--",
        label=r"$q=\pi$ (Period 2)"
    )

    axis.set_xlabel(r"$q/\pi$")
    axis.set_title(title)
    axis.legend()
    axis.set_xlim(0, 1.02)

ax[0].set_ylabel("Fourier amplitude")

fig.suptitle(f"L={L}, chi={chi}, Jeff={Jeff}")

plt.tight_layout()
plt.show()