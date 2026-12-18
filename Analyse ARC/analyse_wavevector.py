import numpy as np
import matplotlib.pyplot as plt
import csv

from pathlib import Path
from scipy.optimize import minimize_scalar

# ========================================
# Settings
# ========================================

ANALYSIS = Path(
    r"Y:\AGS_Anyons\analysis\10_week_M"
)

SELECTED = (
    Path(__file__).resolve().parent
    / "selected.csv"
)

TRIM = 0.2

TRIM_VALUES = [0.1, 0.2, 0.3]

J_MIN = -np.inf
J_MAX = np.inf

ZOOM_MIN = -1.3
ZOOM_MAX = 1.0

x_initial = 0
x_final = 0
tol = 1e-9

SAVE_FIGURE = True
SAVE_CSV = True

# ========================================
# Wavevector extraction
# ========================================

def extract_q(
    n,
    trim=0.2,
    q_min=0.05,
    q_max=1.0
):

    L = len(n)
    x = np.arange(L)

    cut = int(trim * L)

    mask = (
        (x > cut)
        & (x < L - 1 - cut)
    )

    j = x[mask]

    if len(j) < 5:
        return np.nan, np.nan

    # Subtract mean occupation

    y = n[mask] - np.mean(n[mask])

    # Hann window

    y = y * np.hanning(len(y))

    # Fourier amplitude

    def F(q):

        return abs(
            np.sum(y * np.exp(-1j * q * j))
        )

    # Initial Fourier search

    q_grid = np.linspace(
        q_min * np.pi,
        q_max * np.pi,
        4000
    )

    amplitude = np.array([
        F(q) for q in q_grid
    ])

    if amplitude.max() < 1e-14:
        return np.nan, np.nan

    index = np.argmax(amplitude)

    # Refine Fourier peak

    lower = q_grid[max(0, index - 2)]

    upper = q_grid[
        min(len(q_grid) - 1, index + 2)
    ]

    fit = minimize_scalar(
        lambda q: -F(q),
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1e-12}
    )

    # Include endpoints, especially q = pi

    candidates = [
        fit.x,
        lower,
        upper,
        q_grid[index]
    ]

    q = max(candidates, key=F)

    return q / np.pi, F(q)


# ========================================
# Load selected simulations
# ========================================

with open(
    SELECTED,
    newline="",
    encoding="utf-8-sig"
) as f:

    reader = csv.DictReader(f)

    selected = [
        {
            k.strip().lower(): v
            for k, v in row.items()
        }
        for row in reader
    ]

results = []

# ========================================
# Analyse each selected simulation
# ========================================

for row in selected:

    Jeff = float(row["j"])
    L = int(float(row["l"]))
    chi = int(float(row["chi"]))

    if not J_MIN <= Jeff <= J_MAX:
        continue

    TAG = (
        f"constrained_chain_L={L}_chi={chi}"
        f"_Jeff={Jeff}"
        f"_xi={x_initial}_xf={x_final}"
        f"_tol={tol:.0e}"
    )

    # ========================================
    # Find exact selected cache
    # ========================================

    FILE = None

    for value in row.values():

        name = Path(str(value)).stem

        if name.startswith(TAG):

            candidate = ANALYSIS / f"{name}.npz"

            if candidate.is_file():

                FILE = candidate
                break

    # Fallback if exact filename not recorded

    if FILE is None:

        candidates = list(
            ANALYSIS.glob(f"{TAG}.npz")
        )

        candidates += list(
            ANALYSIS.glob(f"{TAG}_retry*.npz")
        )

        if not candidates:

            print(f"Missing: {TAG}")
            continue

        if len(candidates) > 1:

            print(f"Ambiguous run: {TAG}")
            print("Specify exact cache in selected.csv")
            continue

        FILE = candidates[0]

    # ========================================
    # Load occupation
    # ========================================

    with np.load(FILE, allow_pickle=False) as data:

        n = np.asarray(data["n"], dtype=float)

    # ========================================
    # Unrestricted Fourier peak
    # ========================================

    q_full, A_full = extract_q(
        n,
        trim=TRIM,
        q_min=0.05,
        q_max=1.0
    )

    # ========================================
    # Period-four to period-three component
    # ========================================

    q_ic, A_ic = extract_q(
        n,
        trim=TRIM,
        q_min=0.4,
        q_max=0.8
    )

    if not np.isfinite(q_full):

        print(f"No Fourier signal: {FILE.name}")
        continue

    relative_amplitude = A_ic / A_full

    # ========================================
    # Trim dependence
    # ========================================

    q_full_values = []
    q_ic_values = []

    for trim in TRIM_VALUES:

        q1, _ = extract_q(
            n,
            trim=trim,
            q_min=0.05,
            q_max=1.0
        )

        q2, _ = extract_q(
            n,
            trim=trim,
            q_min=0.4,
            q_max=0.8
        )

        q_full_values.append(q1)
        q_ic_values.append(q2)

    # ========================================
    # Store results
    # ========================================

    results.append({

        "Jeff": Jeff,
        "L": L,
        "chi": chi,

        "q_full_pi": q_full,
        "q_ic_pi": q_ic,

        "q_full_min": np.nanmin(q_full_values),
        "q_full_max": np.nanmax(q_full_values),

        "q_ic_min": np.nanmin(q_ic_values),
        "q_ic_max": np.nanmax(q_ic_values),

        "period_full": 2 / q_full,
        "period_ic": 2 / q_ic,

        "relative_amplitude": relative_amplitude,

        "file": FILE.name
    })

    print(
        f"J={Jeff:7.3f} | "
        f"L={L:4d} | "
        f"chi={chi:3d} | "
        f"q_full/pi={q_full:.6f} | "
        f"q_IC/pi={q_ic:.6f} | "
        f"A_IC/A_full={relative_amplitude:.4f}"
    )

# ========================================
# Sort results
# ========================================

results.sort(key=lambda row: row["Jeff"])

if not results:

    raise RuntimeError(
        "No selected simulations found"
    )

J = np.array([
    r["Jeff"] for r in results
])

q_full = np.array([
    r["q_full_pi"] for r in results
])

q_ic = np.array([
    r["q_ic_pi"] for r in results
])

q_full_min = np.array([
    r["q_full_min"] for r in results
])

q_full_max = np.array([
    r["q_full_max"] for r in results
])

q_ic_min = np.array([
    r["q_ic_min"] for r in results
])

q_ic_max = np.array([
    r["q_ic_max"] for r in results
])

relative_amplitude = np.array([
    r["relative_amplitude"] for r in results
])

# ========================================
# Suppress insignificant restricted peaks
# ========================================

# This is a diagnostic threshold, not
# a physical criterion for a phase.

MIN_RELATIVE_AMPLITUDE = 0.05

valid = (
    np.isfinite(q_ic)
    & (relative_amplitude >= MIN_RELATIVE_AMPLITUDE)
)

# Select fundamental ordering wavevector

q_order = np.where(valid, q_ic, q_full)

q_order_min = np.where(
    valid, q_ic_min, q_full_min
)

q_order_max = np.where(
    valid, q_ic_max, q_full_max
)

q_ic_plot = np.where(valid, q_ic, np.nan)

q_ic_min_plot = np.where(
    valid, q_ic_min, np.nan
)

q_ic_max_plot = np.where(
    valid, q_ic_max, np.nan
)

# # ========================================
# Plot ordering wavevector
# ========================================

# ========================================
# Ordering wavevector
# ========================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    J, q_order,
    "o-",
    color="royalblue"
)

# Kirchner's phase boundaries

boundaries = [-1.24, -0.18, 0.60]

for Jc in boundaries:

    ax.axvline(
        Jc,
        color="grey",
        linestyle="--",
        linewidth=1.2
    )

# Phase labels

edges = [-3.2, *boundaries, 3.2]
phases = ["I", "II", "III", "IV"]

for i, phase in enumerate(phases):

    centre = (edges[i] + edges[i+1]) / 2

    ax.text(
        centre, 0.96,
        phase,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=13
    )

ax.set_xlabel(r"$J_{\mathrm{eff}}$")
ax.set_ylabel(r"$q/\pi$")

ax.set_title("Ordering wavevector")

ax.set_xlim(-3.2, 3.2)
ax.set_ylim(0.4, 1.1)

ax.set_yticks(
    [0.5, 2/3, 1],
    labels=[r"$1/2$", r"$2/3$", r"$1$"]
)

ax.grid(alpha=0.15)

fig.tight_layout()

# ========================================
# Save results
# ========================================

OUTPUT = Path(__file__).resolve().parent

if SAVE_FIGURE:

    fig.savefig(
        OUTPUT / "selected_wavevectors.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / "selected_wavevectors.pdf",
        bbox_inches="tight"
    )

if SAVE_CSV:

    with open(
        OUTPUT / "selected_wavevectors.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

plt.show()