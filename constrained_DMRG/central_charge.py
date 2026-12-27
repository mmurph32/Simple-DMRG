import numpy as np
import matplotlib.pyplot as plt


def central_charge_fit(S, n, trim=0.2):

    L = len(S)
    x = np.arange(L)

    # Exclude boundaries
    cut = int(trim * L)

    mask = (
        (x >= cut)
        & (x < L - cut)
        & (x > 0)
        & (x < L - 1)
    )

    # Logarithmic conformal distance
    X = np.full(L, np.nan)

    X[1:-1] = np.log(
        (2 * (L - 1) / np.pi)
        * np.sin(np.pi * x[1:-1] / (L - 1))
    )

    # ========================================
    # Raw entropy fit
    # ========================================

    slope_raw, intercept_raw = np.polyfit(
        X[mask], S[mask], 1
    )

    c_raw = 6 * slope_raw

    # ========================================
    # Occupation-corrected entropy fit
    # ========================================

    M = np.column_stack([
        X[mask],
        n[mask],
        np.ones(np.sum(mask))
    ])

    slope, A, intercept = np.linalg.lstsq(
        M, S[mask], rcond=None
    )[0]

    c_corrected = 6 * slope

    S_corrected = S - A * n

    return {
        "x": x,
        "X": X,
        "mask": mask,
        "S": S,
        "S_corrected": S_corrected,
        "c_raw": c_raw,
        "c_corrected": c_corrected,
        "A": A,
        "fit_raw": slope_raw * X + intercept_raw,
        "fit_corrected": slope * X + intercept,
        "trim": trim
    }

def plot_entropy(results, chi, Jeff,
                 plot_normal=True, plot_log=True):

    x = results["x"]
    X = results["X"]
    mask = results["mask"]

    S = results["S"]
    S_corrected = results["S_corrected"]

    c = results["c_corrected"]
    fit = results["fit_corrected"]

    L = len(x)

    # ========================================
    # Create combined figure
    # ========================================

    nrows = int(plot_normal) + int(plot_log)

    if nrows == 0:
        return

    fig, axes = plt.subplots(
        nrows, 2,
        figsize=(12, 4.5 * nrows),
        sharex="row",
        squeeze=False
    )
    fig.canvas.manager.set_window_title(
    f"Entropy_L={L}_chi={chi}_Jeff={Jeff}_c={c:.2f}")

    row = 0

    # ========================================
    # Real-space entropy
    # ========================================

    if plot_normal:

        # Raw entropy
        ax = axes[row, 0]

        ax.plot(
            x, S,
            color="royalblue",
            marker="o",
            markersize=3,
            linewidth=0.7
        )

        ax.set_title("Raw entropy")
        ax.set_xlabel("Fusion label")
        ax.set_ylabel("Entropy")
        ax.grid(alpha=0.15)

        # Corrected entropy
        ax = axes[row, 1]

        ax.scatter(
            x[~mask], S_corrected[~mask],
            s=12, color="lightgrey",
            label="Excluded"
        )

        ax.scatter(
            x[mask], S_corrected[mask],
            s=14, color="royalblue",
            label="Data"
        )

        ax.plot(
            x[1:-1], fit[1:-1],
            color="crimson",
            linewidth=1.8,
            label=f"Fit: c = {c:.4f}"
        )

        ax.set_title("Corrected entropy")
        ax.set_xlabel("Fusion label")
        ax.set_ylabel("Entropy")
        ax.legend()
        ax.grid(alpha=0.15)

        row += 1

    # ========================================
    # Logarithmic conformal coordinates
    # ========================================

    if plot_log:

        valid = np.isfinite(X)
        excluded = valid & ~mask

        order = np.argsort(X[valid])

        # Raw entropy
        ax = axes[row, 0]

        ax.scatter(
            X[excluded], S[excluded],
            s=12, color="lightgrey",
            label="Excluded"
        )

        ax.scatter(
            X[mask], S[mask],
            s=14, color="royalblue",
            label="Data"
        )

        ax.set_title("Raw entropy")
        ax.set_xlabel("Log conformal distance")
        ax.set_ylabel("Entropy")
        ax.legend()
        ax.grid(alpha=0.15)

        # Corrected entropy
        ax = axes[row, 1]

        ax.scatter(
            X[excluded], S_corrected[excluded],
            s=12, color="lightgrey",
            label="Excluded"
        )

        ax.scatter(
            X[mask], S_corrected[mask],
            s=14, color="royalblue",
            label="Data"
        )

        ax.plot(
            X[valid][order],
            fit[valid][order],
            color="crimson",
            linewidth=1.8,
            label=f"Fit: c = {c:.4f}"
        )

        ax.set_title("Corrected entropy")
        ax.set_xlabel("Log conformal distance")
        ax.set_ylabel("Entropy")
        ax.legend()
        ax.grid(alpha=0.15)

    # ========================================
    # Final figure
    # ========================================

    fig.suptitle(f"L={L}, chi={chi}, Jeff={Jeff}")
    fig.tight_layout()

    plt.show(block=True)

    filename = f"Entropy_L={L}_chi={chi}_Jeff={Jeff}_c={c:.2f}"

    fig.savefig(
        filename + ".pdf",
        bbox_inches="tight"
    )

    plt.show(block=True)