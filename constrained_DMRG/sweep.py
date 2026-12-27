import numpy as np
from time import perf_counter

from constrained_DMRG.canonical import right_canonicalise
from constrained_DMRG.eigensolver import eigensolver
from constrained_DMRG.truncation import truncation
from constrained_DMRG.energy import energy
from constrained_DMRG.effective_hamiltonian import build_theta

from constrained_DMRG.environments import (
    update_left_env,
    update_right_env,
    left_boundary,
    right_boundary
)


def sweep(mps, mpo, bond_dim, number_of_sweeps=20,
          tol=1e-9, verbose=True, sweep_offset=0,
          checkpoint_callback=None):

    total_start = perf_counter()

    mps = right_canonicalise(mps)

    N = len(mps.tensors)

    E_prev = energy(mps, mpo)

    history = []

    # ========================================
    # Initialise right environments
    # ========================================

    right_envs = [None] * (N + 1)
    right_envs[N] = right_boundary(mps)

    for i in range(N - 1, -1, -1):

        right_envs[i] = update_right_env(
            right_envs[i + 1],
            mps.tensors[i],
            mpo.tensors[i]
        )

    # ========================================
    # DMRG sweeps
    # ========================================

    for n in range(number_of_sweeps):

        start = perf_counter()

        discarded_weights = []
        matvec_calls = []

        left_envs = [None] * (N + 1)
        left_envs[0] = left_boundary(mps)

        # ====================================
        # Left -> Right
        # ====================================

        for i in range(N - 1):

            if verbose:
                print(
                    f"\rSweep {n+1}/{number_of_sweeps} "
                    f"[L -> R] Sites ({i}, {i+1})    ",
                    end="", flush=True
                )

            theta = build_theta(
                mps.tensors[i],
                mps.tensors[i + 1]
            )

            E_local, theta_new, eigenvalues, calls = eigensolver(
                mpo, i, theta,
                left_envs[i],
                right_envs[i + 2]
            )

            A, B, discarded, S = truncation(
                theta_new, bond_dim, "right"
            )

            mps.tensors[i] = A
            mps.tensors[i + 1] = B

            discarded_weights.append(discarded)
            matvec_calls.append(calls)

            left_envs[i + 1] = update_left_env(
                left_envs[i],
                A,
                mpo.tensors[i]
            )

        # ====================================
        # Right -> Left
        # ====================================

        right_envs[N] = right_boundary(mps)

        for i in range(N - 2, -1, -1):

            if verbose:
                print(
                    f"\rSweep {n+1}/{number_of_sweeps} "
                    f"[R -> L] Sites ({i}, {i+1})    ",
                    end="", flush=True
                )

            theta = build_theta(
                mps.tensors[i],
                mps.tensors[i + 1]
            )

            E_local, theta_new, eigenvalues, calls = eigensolver(
                mpo, i, theta,
                left_envs[i],
                right_envs[i + 2]
            )

            A, B, discarded, S = truncation(
                theta_new, bond_dim, "left"
            )

            mps.tensors[i] = A
            mps.tensors[i + 1] = B

            discarded_weights.append(discarded)
            matvec_calls.append(calls)

            right_envs[i + 1] = update_right_env(
                right_envs[i + 2],
                B,
                mpo.tensors[i + 1]
            )

        # ====================================
        # Convergence diagnostics
        # ====================================

        E_new = energy(mps, mpo)

        delta_E = abs(E_new - E_prev)

        elapsed = perf_counter() - start

        history.append({
            "sweep": sweep_offset + n + 1,
            "energy": E_new,
            "delta_E": delta_E,
            "max_discarded": max(discarded_weights),
            "mean_discarded": np.mean(discarded_weights),
            "matvec_calls": sum(matvec_calls),
            "runtime": elapsed
        })

        if checkpoint_callback is not None:
            checkpoint_callback(mps, [history[-1]])

        if verbose:

            print(
                #f"\nE = {E_new:.12f} | "
                f"dE = {delta_E:.1e} | "
                f"Max discarded = {max(discarded_weights):.1e}"
                #f"Time = {elapsed:.2f}s"
            )

        if delta_E < tol:

            if verbose:
                print(
                    f"Energy tolerance reached after {n+1} sweeps. "
                    #f"Total time: {perf_counter() - total_start:.2f} s"
                )
            break

        E_prev = E_new

    return mps, E_new, history