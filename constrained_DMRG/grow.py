import numpy as np
from constrained_DMRG.mpo import BASIS_3
from time import perf_counter
from constrained_DMRG.mps import ConstrainedMPS
from constrained_DMRG.mpo import fibonacci_mpo, ConstrainedMPO
from constrained_DMRG.eigensolver import eigensolver
from constrained_DMRG.truncation import truncation
from constrained_DMRG.environments import (
    update_left_env,
    update_right_env
)


def initialise_theta(schmidt, left_dims=None, right_dims=None):

    if left_dims is None:
        left_dims = {
            q: len(S) for q, S in schmidt.items()
        }

    if right_dims is None:
        right_dims = {
            q: len(S) for q, S in schmidt.items()
        }

    theta = {}

    for qL, qM, qR in BASIS_3:

        if qL not in left_dims or qR not in right_dims:
            continue

        Dl = left_dims[qL]
        Dr = right_dims[qR]

        block = np.zeros((Dl, Dr), dtype=complex)

        if qL == qR and qL in schmidt:
            block = np.diag(schmidt[qL]).astype(complex)

        theta[(qL, qM, qR)] = block

    norm = np.sqrt(sum(
        np.linalg.norm(block)**2
        for block in theta.values()
    ))

    # Initial even-L window may have different outer charges
    if norm == 0:

        for block in theta.values():
            block[:] = 1.0

        norm = np.sqrt(sum(
            np.linalg.norm(block)**2
            for block in theta.values()
        ))

    if norm == 0:
        raise ValueError("No allowed initial fusion paths")

    for key in theta:
        theta[key] /= norm

    return theta

def anyon_idmrg(jeff, chi_max, max_sites,
                svd_min=1e-12, verbose=True,
                x_initial=0, x_final=0):

    if max_sites < 3:
        raise ValueError("L must be >= 3")

    if x_initial != x_final:
        raise ValueError("Growth currently requires equal boundaries")

    mpo = fibonacci_mpo(max_sites, jeff)

    left_env = {
        (0, x_initial, x_initial):
        np.ones((1, 1), dtype=complex)
    }

    right_env = {
        (1, x_final, x_final):
        np.ones((1, 1), dtype=complex)
    }

    schmidt = {x_initial: np.ones(1)}

    left_sites = []
    right_sites = []

    history = []
    previous_energy = None

    # ========================================
    # Even-L initialisation
    # ========================================

    offset = int(max_sites % 2 == 0)

    if offset:

        # Initialise one extra transition tensor
        A = {
            (x_initial, 1):
            np.ones((1, 1), dtype=complex)
        }

        left_sites.append(A)

        left_env = update_left_env(
            left_env, A, mpo.tensors[0]
        )

    # ========================================
    # Centre growth
    # ========================================

    number_of_steps = (max_sites - 1 - offset) // 2

    for step in range(number_of_steps):

        L = 2 * step + 3 + offset

        W_l = mpo.tensors[step + offset]
        W_r = mpo.tensors[-step - 1]

        window = ConstrainedMPO(
            [W_l, W_r], D=mpo.D
        )

        # First even-L optimisation has different
        # left and right outer charge sectors
        if offset and step == 0:

            theta = initialise_theta(
                schmidt,
                left_dims={1: 1},
                right_dims={x_final: 1}
            )

        else:

            theta = initialise_theta(schmidt)

        # k = 10 if step % 5 == 0 or L == max_sites else 1   # Save Excitation Spectrum every 5 grow steps (10 L steps)
        # ncv = 24 if k == 10 else 12

        k = 10 if (L - 1) % 12 == 0 else 1
        ncv = 24 if k == 10 else 12

        E_local, theta_new, eigenvalues, calls = eigensolver(
            window, 0, theta,
            left_env, right_env,
            k=k,
            ncv=ncv
        )

        A, B, discarded, schmidt = truncation(
            theta_new,
            chi_max,
            direction="centre",
            svd_min=svd_min
        )

        left_env = update_left_env(
            left_env, A, W_l
        )

        right_env = update_right_env(
            right_env, B, W_r
        )

        left_sites.append(A)
        right_sites.insert(0, B)

        chi_I = len(schmidt.get(0, []))
        chi_tau = len(schmidt.get(1, []))

        chi = chi_I + chi_tau

        # Energy after truncation
        E = 0.0j

        for key, block_L in left_env.items():

            a, q_bra, q_ket = key

            if key not in right_env:
                continue

            if q_bra not in schmidt or q_ket not in schmidt:
                continue

            E += np.einsum(
                "ij,ij,i,j->",
                block_L,
                right_env[key],
                schmidt[q_bra],
                schmidt[q_ket]
            )

        E = float(E.real)

        history.append({
            "L": L,
            "E": E,
            "chi": chi,
            "chi_I": chi_I,
            "chi_tau": chi_tau,
            "discarded_weight": discarded,
            "matvec_calls": calls,
            "eigenvalues": eigenvalues.copy(),
            "e_bulk": None if previous_energy is None
                    else (E - previous_energy) / 2
        })

        previous_energy = E

        if verbose:
            print(
                f"\rGrowth: L={L:4d}/{max_sites} "
                f"chi={chi:4d}    ",
                end="", flush=True
            )

    # Absorb final Schmidt values
    for (qL, qR), block in left_sites[-1].items():

        left_sites[-1][(qL, qR)] = (
            block * schmidt[qR][None, :]
        )

    mps = ConstrainedMPS(
        left_sites + right_sites,
        x_initial=x_initial,
        x_final=x_final
    )

    return mps, history

from constrained_DMRG.sweep import sweep
from constrained_DMRG.energy import energy


def anyon_grow_and_sweep(
    jeff, chi_max, max_sites,
    number_of_sweeps=20, tol=1e-9,
    verbose=True, x_initial=0, x_final=0
):

    total_start = perf_counter()

    mps, growth_history = anyon_idmrg(
        jeff, chi_max, max_sites,
        verbose=verbose,
        x_initial=x_initial,
        x_final=x_final
    )

    mpo = fibonacci_mpo(max_sites, jeff)

    E_before = energy(mps, mpo)

    if verbose:
        print("\nGrowth complete, now polishing...\n")

    mps, E_after, sweep_history = sweep(
        mps, mpo,
        bond_dim=chi_max,
        number_of_sweeps=number_of_sweeps,
        tol=tol,
        verbose=verbose
    )

    if verbose:
        print(
            f"Total time: "
            f"{perf_counter() - total_start:.2f} s"
        )

    return mps, E_after, E_before, growth_history, sweep_history