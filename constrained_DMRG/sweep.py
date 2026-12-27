import numpy as np
from time import perf_counter

from constrained_DMRG.canonical import right_canonicalise
from constrained_DMRG.eigensolver import eigensolver
from constrained_DMRG.truncation import truncation
from constrained_DMRG.energy import energy
from constrained_DMRG.effective_hamiltonian import build_theta
from constrained_DMRG.environments import (
    update_left_env, update_right_env, left_boundary, right_boundary
)


def _all_right_envs(mps, mpo):
    """Build right environments for the current MPS."""
    N = len(mps.tensors)
    envs = [None] * (N + 1)
    envs[N] = right_boundary(mps)
    for j in range(N - 1, -1, -1):
        envs[j] = update_right_env(envs[j + 1], mps.tensors[j], mpo.tensors[j])
    return envs


def _left_envs_to(mps, mpo, stop):
    """Build left environments through sites [0, stop)."""
    envs = [None] * (len(mps.tensors) + 1)
    envs[0] = left_boundary(mps)
    for j in range(stop):
        envs[j + 1] = update_left_env(envs[j], mps.tensors[j], mpo.tensors[j])
    return envs


def sweep(mps, mpo, bond_dim, number_of_sweeps=20, tol=1e-9,
          verbose=True, sweep_offset=0, checkpoint_callback=None,
          checkpoint_interval=1800, resume_state=None):
    """Two-site DMRG with timed, restartable checkpoints inside each half-sweep.

    Checkpoints are made only after a complete two-site update. On restart,
    environments are rebuilt from the saved MPS and the next bond is resumed.
    """
    total_start = perf_counter()
    N = len(mps.tensors)

    if resume_state is None:
        mps = right_canonicalise(mps)
        E_prev = energy(mps, mpo)
        n = 0
        direction = "LR"
        next_i = 0
        discarded_weights = []
        matvec_calls = []
        sweep_start = perf_counter()
    else:
        n = int(resume_state["sweep_index"])
        direction = resume_state["direction"]
        next_i = int(resume_state["next_i"])
        E_prev = float(resume_state["E_prev"])
        discarded_weights = list(resume_state["discarded_weights"])
        matvec_calls = list(resume_state["matvec_calls"])
        sweep_start = perf_counter()
        if verbose:
            print(
                f"Resuming polishing sweep {sweep_offset + n + 1}, "
                f"direction={direction}, next bond={next_i}", flush=True
            )

    history = []
    last_save = perf_counter()

    # Reconstruct environments from the checkpointed MPS. This avoids storing
    # large environment arrays and is safe because the checkpoint is after a
    # completed two-site update.
    right_envs = _all_right_envs(mps, mpo)
    left_envs = _left_envs_to(mps, mpo, next_i if direction == "LR" else N - 1)

    while n < number_of_sweeps:
        if direction == "LR":
            # Continue left-to-right from the next unprocessed bond.
            for i in range(next_i, N - 1):
                if verbose:
                    print(f"\rSweep {sweep_offset+n+1}/{sweep_offset+number_of_sweeps} [L -> R] Sites ({i}, {i+1})    ", end="", flush=True)
                theta = build_theta(mps.tensors[i], mps.tensors[i + 1])
                _, theta_new, _, calls = eigensolver(mpo, i, theta, left_envs[i], right_envs[i + 2])
                A, B, discarded, _ = truncation(theta_new, bond_dim, "right")
                mps.tensors[i], mps.tensors[i + 1] = A, B
                discarded_weights.append(discarded)
                matvec_calls.append(calls)
                left_envs[i + 1] = update_left_env(left_envs[i], A, mpo.tensors[i])

                next_i = i + 1
                now = perf_counter()
                if checkpoint_callback is not None and now - last_save >= checkpoint_interval:
                    progress = {
                        "sweep_index": n, "direction": "LR", "next_i": next_i,
                        "E_prev": E_prev, "discarded_weights": discarded_weights,
                        "matvec_calls": matvec_calls
                    }
                    checkpoint_callback(mps, [], progress)
                    last_save = now

            # The LR pass is complete. Start RL with fresh right environments.
            direction = "RL"
            next_i = N - 2
            right_envs = _all_right_envs(mps, mpo)

        if direction == "RL":
            # left_envs contains the completed LR prefix. On a restart it was
            # rebuilt above from the checkpointed MPS.
            for i in range(next_i, -1, -1):
                if verbose:
                    print(f"\rSweep {sweep_offset+n+1}/{sweep_offset+number_of_sweeps} [R -> L] Sites ({i}, {i+1})    ", end="", flush=True)
                theta = build_theta(mps.tensors[i], mps.tensors[i + 1])
                _, theta_new, _, calls = eigensolver(mpo, i, theta, left_envs[i], right_envs[i + 2])
                A, B, discarded, _ = truncation(theta_new, bond_dim, "left")
                mps.tensors[i], mps.tensors[i + 1] = A, B
                discarded_weights.append(discarded)
                matvec_calls.append(calls)
                right_envs[i + 1] = update_right_env(right_envs[i + 2], B, mpo.tensors[i + 1])

                next_i = i - 1
                now = perf_counter()
                if checkpoint_callback is not None and now - last_save >= checkpoint_interval:
                    progress = {
                        "sweep_index": n, "direction": "RL", "next_i": next_i,
                        "E_prev": E_prev, "discarded_weights": discarded_weights,
                        "matvec_calls": matvec_calls
                    }
                    checkpoint_callback(mps, [], progress)
                    last_save = now

            # A full sweep (both directions) is complete.
            E_new = energy(mps, mpo)
            delta_E = abs(E_new - E_prev)
            elapsed = perf_counter() - sweep_start
            record = {
                "sweep": sweep_offset + n + 1,
                "energy": E_new,
                "delta_E": delta_E,
                "max_discarded": max(discarded_weights) if discarded_weights else 0.0,
                "mean_discarded": float(np.mean(discarded_weights)) if discarded_weights else 0.0,
                "matvec_calls": sum(matvec_calls),
                "runtime": elapsed
            }
            history.append(record)
            if checkpoint_callback is not None:
                checkpoint_callback(mps, [record], None)
            if verbose:
                print(f"\ndE = {delta_E:.1e} | Max discarded = {record['max_discarded']:.1e}", flush=True)
            if delta_E < tol:
                if verbose:
                    print(f"Energy tolerance reached after {n+1} sweeps.", flush=True)
                return mps, E_new, history

            E_prev = E_new
            n += 1
            direction = "LR"
            next_i = 0
            discarded_weights = []
            matvec_calls = []
            sweep_start = perf_counter()
            left_envs = [None] * (N + 1)
            left_envs[0] = left_boundary(mps)
            # right_envs already contains the right environments after RL.

    return mps, energy(mps, mpo), history
