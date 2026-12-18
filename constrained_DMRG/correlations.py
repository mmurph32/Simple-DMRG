import numpy as np


def left_transfer(env, A):

    result = {}

    for (qL, qR), block in A.items():

        if qL not in env:
            continue

        value = block.conj().T @ env[qL] @ block

        if qR in result:
            result[qR] += value
        else:
            result[qR] = value

    return result


def right_transfer(env, A):

    result = {}

    for (qL, qR), block in A.items():

        if qR not in env:
            continue

        value = block @ env[qR] @ block.conj().T

        if qL in result:
            result[qL] += value
        else:
            result[qL] = value

    return result


def contract_envs(left, right):

    value = 0.0j

    for q in left:

        if q in right:
            value += np.trace(left[q] @ right[q])

    return value.real


def occupation_projector(env):

    return {
        q: block.copy()
        for q, block in env.items()
        if q == 1
    }


def connected_correlations(mps, i=None, r_max=None):

    tensors = mps.tensors
    L = len(tensors) + 1

    if i is None:
        i = L // 4

    if r_max is None:
        r_max = L // 2

    r_max = min(r_max, L - 1 - i)

    # ========================================
    # Build right norm environments
    # ========================================

    right = [None] * L

    right[-1] = {
        mps.x_final: np.ones((1, 1), dtype=complex)
    }

    for j in range(L - 2, -1, -1):

        right[j] = right_transfer(
            right[j + 1],
            tensors[j]
        )

    # ========================================
    # Build left environment up to i
    # ========================================

    left = {
        mps.x_initial: np.ones((1, 1), dtype=complex)
    }

    for j in range(i):

        left = left_transfer(left, tensors[j])

    norm = contract_envs(left, right[i])

    # Insert first occupation projector

    left_n = occupation_projector(left)

    n_i = contract_envs(
        left_n, right[i]
    ) / norm

    # ========================================
    # Propagate towards the right
    # ========================================

    distances = []
    correlations = []

    for j in range(i + 1, i + r_max + 1):

        left = left_transfer(
            left, tensors[j - 1]
        )

        left_n = left_transfer(
            left_n, tensors[j - 1]
        )

        n_j = contract_envs(
            occupation_projector(left),
            right[j]
        ) / norm

        n_ij = contract_envs(
            occupation_projector(left_n),
            right[j]
        ) / norm

        C = n_ij - n_i * n_j

        distances.append(j - i)
        correlations.append(C)

    return np.array(distances), np.array(correlations)

from scipy.optimize import curve_fit


def fit_correlations(r, C, r_min=10, r_max=None):

    r = np.asarray(r, dtype=float)
    C = np.asarray(C, dtype=float)

    if r_max is None:
        r_max = r[-1]

    mask = (r >= r_min) & (r <= r_max)

    x = r[mask]
    y = C[mask]

    # ========================================
    # Initial estimate of q from Fourier peak
    # ========================================

    q_grid = np.linspace(0, np.pi, 4000)

    spectrum = np.abs(
        np.exp(-1j * np.outer(q_grid, x))
        @ (y - np.mean(y))
    )

    q0 = q_grid[np.argmax(spectrum)]

    # ========================================
    # Correlation models
    # ========================================

    def algebraic(r, A, Delta, q, phi):

        return (
            A * r**(-2 * Delta)
            * np.cos(q * r + phi)
        )

    def exponential(r, A, xi, q, phi):

        return (
            A * np.exp(-r / xi) / np.sqrt(r)
            * np.cos(q * r + phi)
        )

    A0 = np.max(np.abs(y))

    # ========================================
    # Algebraic fit
    # ========================================

    p_alg, _ = curve_fit(
        algebraic,
        x, y,
        p0=[A0, 0.15, q0, 0],
        bounds=(
            [-np.inf, 0, 0, -2*np.pi],
            [np.inf, 5, np.pi, 2*np.pi]
        ),
        maxfev=30000
    )

    # ========================================
    # Ornstein-Zernike fit
    # ========================================

    p_exp, _ = curve_fit(
        exponential,
        x, y,
        p0=[A0, 100, q0, 0],
        bounds=(
            [-np.inf, 0.1, 0, -2*np.pi],
            [np.inf, np.inf, np.pi, 2*np.pi]
        ),
        maxfev=30000
    )

    # ========================================
    # Compare fit quality
    # ========================================

    alg_fit = algebraic(r, *p_alg)
    exp_fit = exponential(r, *p_exp)

    rmse_alg = np.sqrt(np.mean(
        (C[mask] - alg_fit[mask])**2
    ))

    rmse_exp = np.sqrt(np.mean(
        (C[mask] - exp_fit[mask])**2
    ))

    return {
        "Delta": p_alg[1],
        "xi": p_exp[1],

        "q_alg": p_alg[2],
        "q_exp": p_exp[2],
        "q_fourier": q0,

        "alg_fit": alg_fit,
        "exp_fit": exp_fit,

        "rmse_alg": rmse_alg,
        "rmse_exp": rmse_exp,

        "alg_params": p_alg,
        "exp_params": p_exp,

        "mask": mask
    }

def correlation_envelope(r, C, period):

    r = np.asarray(r)
    C = np.asarray(C)

    q = 2 * np.pi / period

    weights = np.exp(
        -1j * q * np.arange(period)
    )

    distances = []
    envelope = []

    for i in range(len(C) - period + 1):

        window = C[i:i + period]

        amplitude = abs(
            np.sum(window * weights)
        ) / period

        distances.append(
            np.mean(r[i:i + period])
        )

        envelope.append(amplitude)

    return np.array(distances), np.array(envelope)

def fit_correlation_envelope(
    r, C, period,
    r_min=5, r_max=30
):

    r_env, D = correlation_envelope(
        r, C, period
    )

    mask = (
        (r_env >= r_min)
        & (r_env <= r_max)
        & (D > 1e-14)
    )

    if mask.sum() < 3:
        raise ValueError("Insufficient fitting points")

    # Algebraic fit

    slope, a = np.polyfit(
        np.log(r_env[mask]),
        np.log(D[mask]),
        1
    )

    Delta = -slope / 2

    D_alg = np.exp(a) * r_env**slope

    # Ornstein-Zernike fit

    slope_exp, b = np.polyfit(
        r_env[mask],
        np.log(
            D[mask] * np.sqrt(r_env[mask])
        ),
        1
    )

    xi = (
        -1 / slope_exp
        if slope_exp < 0
        else np.inf
    )

    D_exp = (
        np.exp(b + slope_exp * r_env)
        / np.sqrt(r_env)
    )

    return {
        "r": r_env,
        "envelope": D,
        "Delta": Delta,
        "xi": xi,
        "alg_fit": D_alg,
        "exp_fit": D_exp,
        "mask": mask
    }