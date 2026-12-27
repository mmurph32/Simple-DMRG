import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
import pickle

from constrained_DMRG.checkpoint import load_mps
from constrained_DMRG.entanglement import entanglement_entropy
from constrained_DMRG.central_charge import (
    central_charge_fit,
    plot_entropy
)
from constrained_DMRG.correlations import (
    connected_correlations,
    fit_correlations,
    fit_correlation_envelope
)

# ========================================
# Select simulation
# ========================================

L = 397
chi = 256
Jeff = -1.25

x_initial = 0
x_final = 0
tol = 1e-9

# ========================================
# Analysis settings
# ========================================

TRIM = 0.2

PLOT_NORMAL = True
PLOT_LOG = True
PLOT_OCCUPATION = False
PLOT_BOND_DIMENSIONS = False

PLOT_SPECTRUM = True
PLOT_RAW_GAPS = False
PLOT_RESCALED_GAPS = False

PLOT_CORRELATIONS = True
PLOT_OCCUPATION_ENVELOPE = True

L_min = 50

# Correlation settings

CORR_I = L // 4
CORR_R_MIN = 5
CORR_R_MAX = L // 2

DELTA_R_MIN = 5
DELTA_R_MAX = 30

# Period for envelope extraction
# TCI:      2
# Potts:    3
# Phase II: 4
# Incommensurate: None

PERIOD = 3

# ========================================
# Load results
# ========================================

TAG = (
    f"L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
    f"_tol={tol:.0e}"
)

OUTPUT = ROOT / "outputs" / "constrained" / TAG

mps = load_mps(OUTPUT / "mps.pkl")

with open(OUTPUT / "history.pkl", "rb") as f:
    history = pickle.load(f)

TITLE = f"L={L}, chi={chi}, Jeff={Jeff}"

# ========================================
# Convergence
# ========================================

sweeps = history["sweeps"]

print("=" * 50)
print(TITLE)
print("=" * 50)

print(f"Energy: {history['energy'].real:.12f}")

if sweeps:

    print(f"Polishing sweeps: {len(sweeps)}")
    print(f"Converged: {sweeps[-1]['delta_E'] < tol}")
    print(f"Final dE: {sweeps[-1]['delta_E']:.3e}")
    print(
        f"Max discarded: "
        f"{sweeps[-1]['max_discarded']:.3e}"
    )

# ========================================
# Entanglement and central charge
# ========================================

S, n, chi_I, chi_tau = entanglement_entropy(mps)

results = central_charge_fit(S, n, trim=TRIM)

c = results["c_corrected"]

print(f"\nCentral charge: c = {c:.6f}")

plot_entropy(
    results,
    chi=chi,
    Jeff=Jeff,
    plot_normal=PLOT_NORMAL,
    plot_log=PLOT_LOG
)

# ========================================
# Occupation profile
# ========================================

x = np.arange(L)
N = L - 1

if PLOT_OCCUPATION:

    plt.figure(figsize=(9, 4))

    plt.plot(x, n)

    plt.xlabel("Fusion label")
    plt.ylabel(r"$P(\tau)$")
    plt.title(TITLE)

    plt.tight_layout()
    plt.show()

# ========================================
# Bond dimensions
# ========================================

if PLOT_BOND_DIMENSIONS:

    plt.figure(figsize=(9, 4))

    plt.plot(x, chi_I, label=r"$\chi_{\mathbf{I}}$")
    plt.plot(x, chi_tau, label=r"$\chi_\tau$")
    plt.plot(x, chi_I + chi_tau, "--", label=r"$\chi$")

    plt.xlabel("Fusion label")
    plt.ylabel("Bond dimension")
    plt.title(TITLE)

    plt.legend()
    plt.tight_layout()
    plt.show()

# ========================================
# Occupation wavevector
# ========================================

trim = int(TRIM * L)

mask = (
    (x > trim)
    & (x < N - trim)
)

x_bulk = x[mask]
n_bulk = n[mask] - np.mean(n[mask])

q_grid = np.linspace(0.05, np.pi, 4000)

fourier = np.abs(
    np.exp(-1j * np.outer(q_grid, x_bulk))
    @ n_bulk
)

q_occ = q_grid[np.argmax(fourier)]

print(f"Occupation q/pi: {q_occ / np.pi:.6f}")

# ========================================
# Scaling dimension from occupation
# ========================================

Delta_occ = np.nan

if PERIOD is not None:

    weights = np.exp(
        -2j * np.pi * np.arange(PERIOD) / PERIOD
    )

    positions = []
    amplitudes = []

    for j in range(L - PERIOD + 1):

        window = n[j:j + PERIOD]

        amplitude = abs(
            np.sum(window * weights)
        ) / PERIOD

        position = j + (PERIOD - 1) / 2

        positions.append(position)
        amplitudes.append(amplitude)

    positions = np.asarray(positions)
    amplitudes = np.asarray(amplitudes)

    chord = (
        (2 * N / np.pi)
        * np.sin(np.pi * positions / N)
    )

    mask_occ = (
        (positions > trim)
        & (positions < N - trim)
        & (chord > 0)
        & (amplitudes > 1e-14)
    )

    if mask_occ.sum() >= 3:

        slope, intercept = np.polyfit(
            np.log(chord[mask_occ]),
            np.log(amplitudes[mask_occ]),
            1
        )

        Delta_occ = -slope

        print(
            f"Occupation scaling dimension: "
            f"Delta = {Delta_occ:.6f}"
        )

        occupation_fit = np.full_like(
            chord, np.nan, dtype=float
        )

        valid = chord > 0

        occupation_fit[valid] = (
            np.exp(intercept)
            * chord[valid]**(-Delta_occ)
        )

        if PLOT_OCCUPATION_ENVELOPE:

            fig, ax = plt.subplots(
                1, 2, figsize=(12, 4)
            )

            ax[0].plot(
                positions,
                amplitudes,
                ".", label="Data"
            )

            ax[0].plot(
                positions,
                occupation_fit,
                "r-",
                label=rf"$\Delta={Delta_occ:.4f}$"
            )

            ax[0].set_xlabel("Fusion label")
            ax[0].set_ylabel("Occupation amplitude")
            ax[0].set_title("Occupation envelope")
            ax[0].legend()

            ax[1].loglog(
                chord[mask_occ],
                amplitudes[mask_occ],
                ".", label="Data"
            )

            order = np.argsort(chord[mask_occ])

            ax[1].loglog(
                chord[mask_occ][order],
                occupation_fit[mask_occ][order],
                "r-",
                label=rf"$\Delta={Delta_occ:.4f}$"
            )

            ax[1].set_xlabel("Conformal distance")
            ax[1].set_ylabel("Occupation amplitude")
            ax[1].set_title("Scaling dimension")
            ax[1].legend()

            fig.suptitle(TITLE)
            plt.tight_layout()
            plt.show()

# ========================================
# Extract excitation spectra
# ========================================

growth = history["growth"]

spectra = {}

for level in range(1, 10):

    lengths = []
    gaps = []
    ratios = []

    for h in growth:

        E = np.asarray(h.get("eigenvalues", []))

        if len(E) <= level:
            continue

        gap = float(np.real(E[level] - E[0]))
        first_gap = float(np.real(E[1] - E[0]))

        if gap > 0 and first_gap > 1e-12:

            lengths.append(h["L"])
            gaps.append(gap)
            ratios.append(gap / first_gap)

    lengths = np.asarray(lengths)
    gaps = np.asarray(gaps)
    ratios = np.asarray(ratios)

    N_values = lengths - 1

    mask = N_values >= L_min

    z_level = np.nan
    intercept = np.nan

    if mask.sum() >= 3:

        slope, intercept = np.polyfit(
            np.log(N_values[mask]),
            np.log(gaps[mask]),
            1
        )

        z_level = -slope

    spectra[level] = {
        "L": lengths,
        "N": N_values,
        "gaps": gaps,
        "ratios": ratios,
        "mask": mask,
        "z": z_level,
        "intercept": intercept
    }

z = spectra[1]["z"]

print(f"Dynamical exponent: z = {z:.6f}")

# ========================================
# Excitation spectrum plots
# ========================================

if PLOT_SPECTRUM:

    fig, ax = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    colours = plt.cm.viridis(
        np.linspace(0, 0.9, 9)
    )

    if PLOT_RAW_GAPS:
        fig_raw, ax_raw = plt.subplots(figsize=(9, 5))

    if PLOT_RESCALED_GAPS:
        fig_scaled, ax_scaled = plt.subplots(figsize=(9, 5))

    for level, data in spectra.items():

        lengths = data["L"]
        N_values = data["N"]
        gaps = data["gaps"]
        ratios = data["ratios"]

        mask = data["mask"]
        z_level = data["z"]

        colour = colours[level - 1]

        # Normalised spectrum

        ax[0].plot(
            lengths,
            ratios,
            color=colour,
            label=f"Level {level}"
        )

        # Dynamical exponent

        ax[1].loglog(
            N_values,
            gaps,
            ".",
            color=colour
        )

        if np.isfinite(z_level):

            fit = (
                np.exp(data["intercept"])
                * N_values[mask]**(-z_level)
            )

            ax[1].loglog(
                N_values[mask],
                fit,
                "--",
                color=colour,
                label=f"Level {level}: z={z_level:.3f}"
            )

        if PLOT_RAW_GAPS:

            ax_raw.plot(
                lengths, gaps,
                color=colour,
                label=f"Level {level}"
            )

        if PLOT_RESCALED_GAPS:

            ax_scaled.plot(
                lengths,
                N_values * gaps,
                color=colour,
                label=f"Level {level}"
            )

    ax[0].set_title("Normalised excitation spectrum")
    ax[0].set_xlabel("L")
    ax[0].set_ylabel(r"$(E_n-E_0)/(E_1-E_0)$")
    ax[0].legend()

    ax[1].set_title("Dynamical critical exponent")
    ax[1].set_xlabel("L-1")
    ax[1].set_ylabel(r"$E_n-E_0$")
    ax[1].legend()

    fig.suptitle(TITLE)
    fig.tight_layout()

    if PLOT_RAW_GAPS:

        ax_raw.set_title("Excitation gaps")
        ax_raw.set_xlabel("L")
        ax_raw.set_ylabel(r"$E_n-E_0$")
        ax_raw.legend()

        fig_raw.suptitle(TITLE)
        fig_raw.tight_layout()

    if PLOT_RESCALED_GAPS:

        ax_scaled.set_title("Rescaled excitation spectrum")
        ax_scaled.set_xlabel("L")
        ax_scaled.set_ylabel(r"$(L-1)(E_n-E_0)$")
        ax_scaled.legend()

        fig_scaled.suptitle(TITLE)
        fig_scaled.tight_layout()

    plt.show()

# ========================================
# Connected correlation functions
# ========================================

if PLOT_CORRELATIONS:

    r, C = connected_correlations(
        mps,
        i=CORR_I,
        r_max=CORR_R_MAX
    )

    # ========================================
    # Oscillatory fits
    # ========================================

    fit = fit_correlations(
        r, C,
        r_min=CORR_R_MIN,
        r_max=CORR_R_MAX
    )

    q = fit["q_exp"]
    xi = fit["xi"]

    Delta_raw = fit["Delta"]
    Delta_corr = np.nan

    # ========================================
    # Extract correlation envelope
    # ========================================

    if PERIOD is not None:

        env = fit_correlation_envelope(
            r, C,
            period=PERIOD,
            r_min=DELTA_R_MIN,
            r_max=DELTA_R_MAX
        )

        r_env = env["r"]
        D = env["envelope"]

        mask_env = env["mask"]

        Delta_corr = env["Delta"]

        alg_envelope = env["alg_fit"]

    else:

        r_env = r.astype(float)
        D = np.abs(C)

        mask_env = fit["mask"]

        Delta_corr = Delta_raw

        alg_envelope = (
            abs(fit["alg_params"][0])
            * r_env**(-2 * Delta_corr)
        )

    # Exponential envelope

    exp_envelope = (
        abs(fit["exp_params"][0])
        * np.exp(-r / xi)
        / np.sqrt(r)
    )

    mask = fit["mask"]
    positive = np.abs(C) > 1e-15
    positive_env = D > 1e-15

    # ========================================
    # Print correlation results
    # ========================================

    print("\n" + "=" * 50)
    print("Correlation analysis")
    print("=" * 50)

    print(f"Central charge:           c = {c:.6f}")
    print(f"Dynamical exponent:       z = {z:.6f}")

    print(f"Occupation q/pi:            {q_occ/np.pi:.6f}")
    print(f"Correlation Fourier q/pi:   {fit['q_fourier']/np.pi:.6f}")
    print(f"Correlation fitted q/pi:    {q/np.pi:.6f}")

    print(f"Correlation length:      xi = {xi:.6f}")

    print(f"Occupation Delta:           {Delta_occ:.6f}")
    print(f"Raw correlation Delta:      {Delta_raw:.6f}")
    print(f"Envelope correlation Delta: {Delta_corr:.6f}")

    print(f"Algebraic RMSE:             {fit['rmse_alg']:.3e}")
    print(f"Exponential RMSE:           {fit['rmse_exp']:.3e}")

    # ========================================
    # Check fitting-window dependence
    # ========================================

    if PERIOD is not None:

        print("\nCorrelation Delta vs fitting window")

        for upper in [15, 20, 30, 40, 50, 75, 100]:

            if upper > r[-1]:
                continue

            test = fit_correlation_envelope(
                r, C,
                period=PERIOD,
                r_min=DELTA_R_MIN,
                r_max=upper
            )

            print(
                f"r_max={upper:3d} | "
                f"Delta={test['Delta']:.6f}"
            )

    # ========================================
    # Correlation plots
    # ========================================

    fig, ax = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    # ----------------------------------------
    # 1. Raw connected correlations
    # ----------------------------------------

    ax[0].plot(
        r, C,
        ".", color="royalblue",
        label="Data"
    )

    ax[0].plot(
        r[mask],
        fit["alg_fit"][mask],
        "--", color="darkorange",
        label="Algebraic fit"
    )

    ax[0].plot(
        r[mask],
        fit["exp_fit"][mask],
        "-", color="crimson",
        label=rf"$q/\pi={q/np.pi:.4f}$"
    )

    ax[0].set_xlabel("Separation r")
    ax[0].set_ylabel(r"$C(r)$")
    ax[0].set_title("Connected correlations")
    ax[0].legend()

    # ----------------------------------------
    # 2. Algebraic correlation envelope
    # ----------------------------------------

    ax[1].loglog(
        r[positive],
        np.abs(C[positive]),
        ".",
        color="lightgrey",
        label="Raw correlations"
    )

    ax[1].loglog(
        r_env[positive_env],
        D[positive_env],
        ".",
        color="royalblue",
        label="Envelope"
    )

    ax[1].loglog(
        r_env[mask_env],
        alg_envelope[mask_env],
        "-",
        color="darkorange",
        label=(
            rf"$\Delta_{{corr}}={Delta_corr:.4f}$"
            "\n"
            rf"$\Delta_{{occ}}={Delta_occ:.4f}$"
        )
    )

    ax[1].axvline(
        DELTA_R_MIN,
        color="grey",
        linestyle=":"
    )

    ax[1].axvline(
        DELTA_R_MAX,
        color="grey",
        linestyle=":"
    )

    ax[1].set_xlabel("Separation r")
    ax[1].set_ylabel("Correlation amplitude")
    ax[1].set_title("Algebraic decay")
    ax[1].legend()

    # ----------------------------------------
    # 3. Ornstein-Zernike decay
    # ----------------------------------------

    ax[2].semilogy(
        r[positive],
        np.sqrt(r[positive]) * np.abs(C[positive]),
        ".",
        color="royalblue",
        label="Data"
    )

    ax[2].semilogy(
        r[mask],
        np.sqrt(r[mask]) * exp_envelope[mask],
        "-",
        color="crimson",
        label=(
            rf"$\xi={xi:.2f}$"
            "\n"
            rf"$q/\pi={q/np.pi:.4f}$"
        )
    )

    ax[2].set_xlabel("Separation r")
    ax[2].set_ylabel(r"$\sqrt{r}|C(r)|$")
    ax[2].set_title("Ornstein-Zernike decay")
    ax[2].legend()

    for a in ax:
        a.grid(alpha=0.15)

    fig.suptitle(
        TITLE
        + f" | c={c:.4f}"
        + f" | z={z:.4f}"
    )

    plt.tight_layout()
    plt.show()