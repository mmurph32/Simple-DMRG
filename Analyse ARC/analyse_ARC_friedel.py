import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.optimize import least_squares

from constrained_DMRG.central_charge import (
    central_charge_fit,
    plot_entropy
)

# ========================================
# Select simulation
# ========================================

L = 499
chi = 256
Jeff = 0.5

x_initial = 0
x_final = 0
tol = 1e-9

# None = automatically select latest available retry
# 0    = original simulation
# 1    = retry1
# 2    = retry2

RETRY = None

# ========================================
# Analysis settings
# ========================================

TRIM = 0.2

PLOT_NORMAL = True
PLOT_LOG = True

PLOT_OCCUPATION = False
PLOT_BOND_DIMENSIONS = False

PLOT_OCCUPATION_ENVELOPE = True
PLOT_FOURIER = False

# Only available if stored in the cache

PLOT_SPECTRUM = False
PLOT_RAW_GAPS = False
PLOT_RESCALED_GAPS = False
PLOT_CORRELATIONS = False

L_min = 50

# Period for occupation-envelope extraction
#
# TCI:             2
# Phase II:        4
# Incommensurate:  None
# Potts:           3

PERIOD = None
PLOT_FRIEDEL = True

# Correlation fitting settings

CORR_R_MIN = 5
CORR_R_MAX = L // 2

DELTA_R_MIN = 5
DELTA_R_MAX = 30

# ========================================
# ARC analysis directory
# ========================================

ANALYSIS = Path(
    r"Y:\AGS_Anyons\analysis\10_week_M"
)

TAG = (
    f"constrained_chain_L={L}_chi={chi}"
    f"_Jeff={float(Jeff)}"
    f"_xi={x_initial}_xf={x_final}"
    f"_tol={tol:.0e}"
)

# ========================================
# Select original or retry cache
# ========================================

if RETRY is None:

    candidates = []

    original = ANALYSIS / f"{TAG}.npz"

    if original.is_file():
        candidates.append((0, original))

    for path in ANALYSIS.glob(f"{TAG}_retry*.npz"):

        suffix = path.stem.removeprefix(
            f"{TAG}_retry"
        )

        if suffix.isdigit():
            candidates.append((int(suffix), path))

    if not candidates:

        raise FileNotFoundError(
            f"No cached analysis found for:\n{TAG}"
        )

    retry_number, FILE = max(
        candidates,
        key=lambda item: item[0]
    )

else:

    retry_number = RETRY

    suffix = (
        "" if RETRY == 0
        else f"_retry{RETRY}"
    )

    FILE = ANALYSIS / f"{TAG}{suffix}.npz"

    if not FILE.is_file():
        raise FileNotFoundError(FILE)

# ========================================
# Load cached arrays
# ========================================

with np.load(FILE, allow_pickle=False) as data:

    cache = {
        key: data[key]
        for key in data.files
    }


def get_array(*keys):

    for key in keys:

        if key in cache:
            return cache[key]

    return None


S = get_array(
    "S",
    "entropy",
    "entropy_resolved"
)

n = get_array(
    "n",
    "occupation"
)

chi_I = get_array(
    "chi_I",
    "chi_0"
)

chi_tau = get_array(
    "chi_tau",
    "chi_1"
)

if S is None or n is None:

    raise KeyError(
        "Entropy or occupation arrays not found.\n"
        f"Available arrays: {list(cache)}"
    )

S = np.asarray(S)
n = np.asarray(n)

assert S.shape == (L,)
assert n.shape == (L,)

x = np.arange(L)
N = L - 1

TITLE = f"L={L}, chi={chi}, Jeff={Jeff}"

if retry_number:
    TITLE += f", retry={retry_number}"

# ========================================
# Print simulation information
# ========================================

print("=" * 60)
print(TITLE)
print("=" * 60)

print(f"Cache: {FILE.name}")
print(f"Available arrays: {list(cache)}")

# ========================================
# Read simulation metadata
# ========================================

SUMMARY = ANALYSIS / "summary.csv"

metadata = None

if SUMMARY.is_file():

    with open(SUMMARY, newline="") as f:

        for row in csv.DictReader(f):

            names = [
                Path(value).stem
                for value in row.values()
                if isinstance(value, str)
            ]

            if FILE.stem in names:

                metadata = row
                break

if metadata is not None:

    print("\nSimulation information")

    for key in [
        "energy",
        "converged",
        "sweeps",
        "delta_E",
        "max_discarded",
        "runtime"
    ]:

        if key in metadata:

            print(f"{key}: {metadata[key]}")

else:

    print("\nNo matching summary metadata found.")

# ========================================
# Entanglement and central charge
# ========================================

results = central_charge_fit(
    S, n,
    trim=TRIM
)

c = results["c_corrected"]

print(f"\nCentral charge: c = {c:.6f}")

if "c_raw" in results:

    print(
        f"Uncorrected central charge: "
        f"{results['c_raw']:.6f}"
    )

if "A" in results:

    print(
        f"Correction coefficient: "
        f"A = {results['A']:.6f}"
    )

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

if PLOT_OCCUPATION:

    plt.figure(figsize=(9, 4))

    plt.plot(x, n)

    plt.xlabel("Fusion label")
    plt.ylabel(r"$P(\tau)$")
    plt.title(TITLE)

    plt.tight_layout()

# ========================================
# Bond dimensions
# ========================================

if PLOT_BOND_DIMENSIONS:

    if chi_I is None or chi_tau is None:

        print("Bond dimensions not stored in cache.")

    else:

        plt.figure(figsize=(9, 4))

        plt.plot(
            x, chi_I,
            label=r"$\chi_{\mathbf{I}}$"
        )

        plt.plot(
            x, chi_tau,
            label=r"$\chi_\tau$"
        )

        plt.plot(
            x, chi_I + chi_tau,
            "--", label=r"$\chi$"
        )

        plt.xlabel("Fusion label")
        plt.ylabel("Bond dimension")
        plt.title(TITLE)

        plt.legend()
        plt.tight_layout()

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

q_occ = np.nan

if np.max(fourier) > 1e-14:

    q_occ = q_grid[np.argmax(fourier)]

print("\nOccupation analysis")

print(f"Wavevector q:    {q_occ:.6f}")
print(f"Wavevector q/pi: {q_occ / np.pi:.6f}")

if np.isfinite(q_occ):

    print(
        f"Spatial period:  "
        f"{2 * np.pi / q_occ:.6f}"
    )

# ========================================
# Fourier spectrum
# ========================================

if PLOT_FOURIER:

    plt.figure(figsize=(9, 4))

    plt.plot(
        q_grid / np.pi,
        fourier,
        label="Occupation Fourier amplitude"
    )

    if np.isfinite(q_occ):

        plt.axvline(
            q_occ / np.pi,
            color="red",
            linestyle="--",
            label=rf"$q/\pi={q_occ/np.pi:.5f}$"
        )

    for p in [2, 3, 4]:

        plt.axvline(
            2 / p,
            color="grey",
            linestyle=":",
            alpha=0.5
        )

    plt.xlabel(r"$q/\pi$")
    plt.ylabel("Fourier amplitude")
    plt.title(TITLE)

    plt.legend()
    plt.tight_layout()

# ========================================
# Scaling dimension from occupation
# ========================================

Delta_occ = np.nan

if PERIOD is not None:

    weights = np.exp(
        -2j * np.pi
        * np.arange(PERIOD) / PERIOD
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

        # ========================================
        # Occupation envelope plots
        # ========================================

        if PLOT_OCCUPATION_ENVELOPE:

            fig, ax = plt.subplots(
                1, 2, figsize=(12, 4)
            )

            ax[0].plot(
                positions[mask_occ],
                amplitudes[mask_occ],
                ".",
                color="blue",
                label="Included"
            )

            ax[0].plot(
                positions[~mask_occ],
                amplitudes[~mask_occ],
                "x",
                color="grey",
                label="Excluded"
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

            # Log-log conformal fit

            ax[1].loglog(
                chord[mask_occ],
                amplitudes[mask_occ],
                ".",
                color="blue",
                label="Data"
            )

            order = np.argsort(
                chord[mask_occ]
            )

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
            fig.tight_layout()

else:

    print(
        "Occupation Delta not fitted: "
        "PERIOD=None"
    )

# ========================================
# Excitation spectra, if cached
# ========================================

growth_L = get_array(
    "growth_L",
    "spectrum_L"
)

eigenvalues = get_array(
    "growth_eigenvalues",
    "eigenvalues"
)

z = np.nan
spectra = {}

if (
    growth_L is not None
    and eigenvalues is not None
):

    growth_L = np.asarray(growth_L)
    eigenvalues = np.asarray(eigenvalues)

    if (
        growth_L.ndim == 1
        and eigenvalues.ndim == 2
        and len(growth_L) == len(eigenvalues)
    ):

        number_of_levels = min(
            10, eigenvalues.shape[1]
        )

        for level in range(1, number_of_levels):

            gaps = np.real(
                eigenvalues[:, level]
                - eigenvalues[:, 0]
            )

            first_gaps = np.real(
                eigenvalues[:, 1]
                - eigenvalues[:, 0]
            )

            valid = (
                np.isfinite(gaps)
                & np.isfinite(first_gaps)
                & (gaps > 0)
                & (first_gaps > 1e-12)
            )

            lengths = growth_L[valid]
            gaps = gaps[valid]

            ratios = gaps / first_gaps[valid]

            N_values = lengths - 1

            mask_z = N_values >= L_min

            z_level = np.nan
            intercept = np.nan

            if mask_z.sum() >= 3:

                slope, intercept = np.polyfit(
                    np.log(N_values[mask_z]),
                    np.log(gaps[mask_z]),
                    1
                )

                z_level = -slope

            spectra[level] = {
                "L": lengths,
                "N": N_values,
                "gaps": gaps,
                "ratios": ratios,
                "mask": mask_z,
                "z": z_level,
                "intercept": intercept
            }

        if 1 in spectra:

            z = spectra[1]["z"]

            print(
                f"Dynamical exponent: "
                f"z = {z:.6f}"
            )

# ========================================
# Excitation spectrum plots
# ========================================

if (
    PLOT_SPECTRUM
    or PLOT_RAW_GAPS
    or PLOT_RESCALED_GAPS
):

    if not spectra:

        print(
            "\nExcitation spectra not available "
            "in this cache."
        )

    else:

        colours = plt.cm.viridis(
            np.linspace(0, 0.9, 9)
        )

        if PLOT_SPECTRUM:

            fig, ax = plt.subplots(
                1, 2, figsize=(13, 5)
            )

        if PLOT_RAW_GAPS:

            fig_raw, ax_raw = plt.subplots(
                figsize=(9, 5)
            )

        if PLOT_RESCALED_GAPS:

            fig_scaled, ax_scaled = plt.subplots(
                figsize=(9, 5)
            )

        for level, data in spectra.items():

            lengths = data["L"]
            N_values = data["N"]
            gaps = data["gaps"]
            ratios = data["ratios"]

            mask_z = data["mask"]
            z_level = data["z"]

            colour = colours[level - 1]

            if PLOT_SPECTRUM:

                ax[0].plot(
                    lengths,
                    ratios,
                    color=colour,
                    label=f"Level {level}"
                )

                ax[1].loglog(
                    N_values,
                    gaps,
                    ".",
                    color=colour
                )

                if np.isfinite(z_level):

                    fit_z = (
                        np.exp(data["intercept"])
                        * N_values[mask_z]**(-z_level)
                    )

                    ax[1].loglog(
                        N_values[mask_z],
                        fit_z,
                        "--",
                        color=colour,
                        label=(
                            f"Level {level}: "
                            f"z={z_level:.3f}"
                        )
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

        if PLOT_SPECTRUM:

            ax[0].set_title(
                "Normalised excitation spectrum"
            )

            ax[0].set_xlabel("L")

            ax[0].set_ylabel(
                r"$(E_n-E_0)/(E_1-E_0)$"
            )

            ax[0].legend()

            ax[1].set_title(
                "Dynamical critical exponent"
            )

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

            ax_scaled.set_title(
                "Rescaled excitation spectrum"
            )

            ax_scaled.set_xlabel("L")

            ax_scaled.set_ylabel(
                r"$(L-1)(E_n-E_0)$"
            )

            ax_scaled.legend()

            fig_scaled.suptitle(TITLE)
            fig_scaled.tight_layout()

# ========================================
# Connected correlations, if cached
# ========================================

if PLOT_CORRELATIONS:

    r = get_array(
        "r",
        "correlation_r"
    )

    C = get_array(
        "C",
        "correlations"
    )

    if r is None or C is None:

        print(
            "\nConnected correlations are not "
            "stored in this cache."
        )

    else:

        from constrained_DMRG.correlations import (
            fit_correlations,
            fit_correlation_envelope
        )

        fit = fit_correlations(
            r, C,
            r_min=CORR_R_MIN,
            r_max=CORR_R_MAX
        )

        q = fit["q_exp"]
        xi = fit["xi"]

        Delta_corr = fit["Delta"]

        print("\nConnected correlation analysis")

        print(f"Correlation q/pi: {q/np.pi:.6f}")
        print(f"Correlation xi:   {xi:.6f}")
        print(f"Correlation Delta: {Delta_corr:.6f}")

        mask_fit = fit["mask"]
        positive = np.abs(C) > 1e-15

        fig, ax = plt.subplots(
            1, 3, figsize=(16, 5)
        )

        # Raw correlations

        ax[0].plot(
            r, C, ".",
            label="Data"
        )

        ax[0].plot(
            r[mask_fit],
            fit["alg_fit"][mask_fit],
            "--",
            label="Algebraic fit"
        )

        ax[0].plot(
            r[mask_fit],
            fit["exp_fit"][mask_fit],
            "-",
            label="Exponential fit"
        )

        ax[0].set_xlabel("r")
        ax[0].set_ylabel(r"$C(r)$")
        ax[0].set_title("Connected correlations")
        ax[0].legend()

        # Algebraic decay

        ax[1].loglog(
            r[positive],
            np.abs(C[positive]),
            ".",
            color="grey",
            label="Raw correlations"
        )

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

            ax[1].loglog(
                r_env[D > 0],
                D[D > 0],
                ".",
                label="Envelope"
            )

            ax[1].loglog(
                r_env[mask_env],
                env["alg_fit"][mask_env],
                "r-",
                label=(
                    rf"$\Delta_{{corr}}="
                    rf"{Delta_corr:.4f}$"
                )
            )

        ax[1].set_xlabel("r")
        ax[1].set_ylabel("Correlation amplitude")
        ax[1].set_title("Algebraic decay")
        ax[1].legend()

        # Ornstein-Zernike decay

        ax[2].semilogy(
            r[positive],
            np.sqrt(r[positive])
            * np.abs(C[positive]),
            ".",
            label="Data"
        )

        # Plot fitted oscillatory values rather
        # than a potentially ill-defined envelope.

        exp_values = np.abs(
            fit["exp_fit"]
        )

        valid_exp = (
            mask_fit & (exp_values > 1e-15)
        )

        ax[2].semilogy(
            r[valid_exp],
            np.sqrt(r[valid_exp])
            * exp_values[valid_exp],
            "r.",
            label=(
                rf"$\xi={xi:.2f}$"
                "\n"
                rf"$q/\pi={q/np.pi:.4f}$"
            )
        )

        ax[2].set_xlabel("r")

        ax[2].set_ylabel(
            r"$\sqrt{r}|C(r)|$"
        )

        ax[2].set_title(
            "Ornstein-Zernike decay"
        )

        ax[2].legend()

        fig.suptitle(
            TITLE + f" | c={c:.4f}"
        )

        fig.tight_layout()

# ========================================
# Final results
# ========================================

print("\n" + "=" * 50)
print("FINAL RESULTS")
print("=" * 50)

print(f"L:               {L}")
print(f"chi:             {chi}")
print(f"Jeff:            {Jeff}")
print(f"Retry:           {retry_number}")
print(f"Trim:            {TRIM}")

print(f"Central charge:  {c:.6f}")
print(f"Occupation q/pi: {q_occ/np.pi:.6f}")
print(f"Occupation Delta:{Delta_occ:.6f}")

if np.isfinite(z):

    print(f"Dynamical z:     {z:.6f}")


# ========================================
# Generalised single-wavevector Friedel fit
# ========================================
def friedel_fit(x, y, trim_fraction):
    N = x[-1]
    m = (x > trim_fraction * len(x)) & (x < N - trim_fraction * len(x))
    j = x[m]
    v = y[m]
    d = np.sin(np.pi*j/N)
    # Centre the phase to improve conditioning.
    t = j - N/2
    grid = np.linspace(0.05, np.pi, 4000)
    power = abs(np.exp(-1j*np.outer(grid,t)) @ (v-v.mean()))
    q0 = grid[np.argmax(power)]
    def design(q, delta, t, d):
        return np.column_stack((np.ones(len(t)), d**(-delta)*np.cos(q*t),
                                d**(-delta)*np.sin(q*t)))
    def residual(p):
        X = design(*p,t,d)
        return X @ np.linalg.lstsq(X,v,rcond=None)[0] - v
    # Allow negative effective exponents as a diagnostic.
    width = 4*np.pi/len(j)
    lo, hi = max(0.001,q0-width), min(np.pi,q0+width)
    fit = min((least_squares(residual,[q0,delta],
                  bounds=([lo,-2],[hi,3])) for delta in [0,0.2,1]),
              key=lambda f: np.sum(f.fun**2))
    q, delta = fit.x
    X = design(q,delta,t,d)
    b = np.linalg.lstsq(X,v,rcond=None)[0]
    pred = np.full(len(x),np.nan)
    valid = (x>0)&(x<N)
    pred[valid] = design(q,delta,x[valid]-N/2,
                        np.sin(np.pi*x[valid]/N)) @ b
    rmse = np.sqrt(np.mean(fit.fun**2))
    r2 = 1-np.sum(fit.fun**2)/np.sum((v-v.mean())**2)
    return q,delta,b,pred,m,rmse,r2


if PLOT_FRIEDEL:
    q_f, delta_f, b, pred, m, rmse, r2 = friedel_fit(x,n,TRIM)
    print("\\nSingle-wavevector Friedel fit")
    print(f"q/pi = {q_f/np.pi:.6f} | Delta_eff = {delta_f:.6f}")
    print(f"RMSE = {rmse:.6g} | R^2 = {r2:.5f}")
    print("Trim sensitivity:")
    for tr in [0.1,0.2,0.3]:
        f = friedel_fit(x,n,tr)
        print(f"trim={tr:.1f}: q/pi={f[0]/np.pi:.6f}, Delta_eff={f[1]:.6f}")
    fig, ax = plt.subplots(2,2,figsize=(13,8))
    ax[0,0].plot(x,n,'.',label="Data")
    ax[0,0].plot(x[m],pred[m],'-',label=f"Fit: q/pi={q_f/np.pi:.5f}, Delta={delta_f:.4f}")
    ax[0,0].legend()
    ax[0,0].set_title("Single-wavevector occupation fit")
    ax[0,1].plot(x[m],(n-pred)[m],'.-')
    ax[0,1].set_title("Occupation residual")
    j=x[m]
    d=np.log((2*N/np.pi)*np.sin(np.pi*j/N))
    X=np.column_stack([np.ones(len(j)),d,n[m]])
    entropy_res=S[m]-X@np.linalg.lstsq(X,S[m],rcond=None)[0]
    grid=np.linspace(0.05,np.pi,4000)
    F=np.exp(-1j*np.outer(grid,j))
    for y,label in [(n[m],"Occupation"),(S[m],"Raw entropy"),(entropy_res,"Corrected entropy residual")]:
        amp=abs(F@((y-y.mean())*np.hanning(len(j))))
        if amp.max()>0:
            ax[1,0].plot(grid/np.pi,amp/amp.max(),label=label)
    ax[1,0].axvline(q_f/np.pi,color="grey",ls=":")
    ax[1,0].set_xlabel("q/pi")
    ax[1,0].set_title("Normalised Fourier amplitudes (Hann window)")
    ax[1,0].legend()
    trims=np.linspace(.1,.4,31)
    ax[1,1].plot(trims,[central_charge_fit(S,n,trim=float(t))["c_corrected"] for t in trims],".-")
    ax[1,1].set_xlabel("Trim")
    ax[1,1].set_ylabel("Fitted c")
    ax[1,1].set_title("Central charge vs trim")
    for a in ax[0]:
        a.set_xlabel("Fusion label")
    fig.suptitle(TITLE)
    fig.tight_layout()

plt.show()
