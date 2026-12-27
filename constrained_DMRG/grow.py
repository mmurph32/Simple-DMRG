import numpy as np
from time import perf_counter

from constrained_DMRG.mpo import BASIS_3, fibonacci_mpo, ConstrainedMPO
from constrained_DMRG.mps import ConstrainedMPS
from constrained_DMRG.eigensolver import eigensolver
from constrained_DMRG.truncation import truncation
from constrained_DMRG.environments import update_left_env, update_right_env
from constrained_DMRG.checkpoint import save_checkpoint, load_checkpoint


def initialise_theta(schmidt, left_dims=None, right_dims=None):
    if left_dims is None:
        left_dims = {q: len(S) for q, S in schmidt.items()}
    if right_dims is None:
        right_dims = {q: len(S) for q, S in schmidt.items()}

    theta = {}
    for qL, qM, qR in BASIS_3:
        if qL not in left_dims or qR not in right_dims:
            continue
        block = np.zeros((left_dims[qL], right_dims[qR]), dtype=complex)
        if qL == qR and qL in schmidt:
            block = np.diag(schmidt[qL]).astype(complex)
        theta[(qL, qM, qR)] = block

    norm = np.sqrt(sum(np.linalg.norm(block)**2 for block in theta.values()))
    if norm == 0:
        for block in theta.values():
            block[:] = 1.0
        norm = np.sqrt(sum(np.linalg.norm(block)**2 for block in theta.values()))
    if norm == 0:
        raise ValueError("No allowed initial fusion paths")
    for key in theta:
        theta[key] /= norm
    return theta


def anyon_idmrg(jeff, chi_max, max_sites,
                svd_min=1e-12, verbose=True,
                x_initial=0, x_final=0,
                checkpoint_path=None, checkpoint_interval=1800,
                resume_state=None):
    """Run growth; optionally checkpoint and resume at completed growth steps."""
    if max_sites < 3:
        raise ValueError("L must be >= 3")
    if x_initial != x_final:
        raise ValueError("Growth currently requires equal boundaries")

    mpo = fibonacci_mpo(max_sites, jeff)
    offset = int(max_sites % 2 == 0)

    if resume_state is None:
        left_env = {
            (0, x_initial, x_initial): np.ones((1, 1), dtype=complex)
        }
        right_env = {
            (1, x_final, x_final): np.ones((1, 1), dtype=complex)
        }
        schmidt = {x_initial: np.ones(1)}
        left_sites, right_sites = [], []
        history = []
        previous_energy = None
        start_step = 0

        if offset:
            A = {(x_initial, 1): np.ones((1, 1), dtype=complex)}
            left_sites.append(A)
            left_env = update_left_env(left_env, A, mpo.tensors[0])
    else:
        expected = (float(jeff), int(chi_max), int(max_sites),
                    int(x_initial), int(x_final))
        stored = tuple(resume_state["parameters"][k] for k in
                       ("Jeff", "chi", "L", "x_initial", "x_final"))
        if stored != expected:
            raise ValueError(f"Checkpoint parameters {stored} do not match requested {expected}")
        if resume_state.get("stage") != "growth":
            raise ValueError("Checkpoint is not at the growth stage")
        left_env = resume_state["left_env"]
        right_env = resume_state["right_env"]
        schmidt = resume_state["schmidt"]
        left_sites = resume_state["left_sites"]
        right_sites = resume_state["right_sites"]
        history = resume_state["growth_history"]
        previous_energy = resume_state["previous_energy"]
        start_step = resume_state["next_step"]

    number_of_steps = (max_sites - 1 - offset) // 2
    last_save = perf_counter()

    # Write an initial safe restart point before expensive growth begins.
    if checkpoint_path is not None and resume_state is None:
        initial_state = {
            "version": 1, "stage": "growth",
            "parameters": {
                "Jeff": float(jeff), "chi": int(chi_max),
                "L": int(max_sites), "x_initial": int(x_initial),
                "x_final": int(x_final)
            },
            "next_step": 0,
            "left_env": left_env, "right_env": right_env,
            "schmidt": schmidt,
            "left_sites": left_sites, "right_sites": right_sites,
            "growth_history": history,
            "previous_energy": previous_energy
        }
        save_checkpoint(initial_state, checkpoint_path)

    for step in range(start_step, number_of_steps):
        L = 2 * step + 3 + offset
        W_l = mpo.tensors[step + offset]
        W_r = mpo.tensors[-step - 1]
        window = ConstrainedMPO([W_l, W_r], D=mpo.D)

        if offset and step == 0:
            theta = initialise_theta(
                schmidt, left_dims={1: 1}, right_dims={x_final: 1}
            )
        else:
            theta = initialise_theta(schmidt)

        # Ten lowest eigenvalues at L = 12k+1; ground state otherwise.
        k = 10 if (L - 1) % 24 == 0 else 1
        ncv = 24 if k == 10 else 12

        E_local, theta_new, eigenvalues, calls = eigensolver(
            window, 0, theta, left_env, right_env, k=k, ncv=ncv
        )
        A, B, discarded, schmidt = truncation(
            theta_new, chi_max, direction="centre", svd_min=svd_min
        )
        left_env = update_left_env(left_env, A, W_l)
        right_env = update_right_env(right_env, B, W_r)
        left_sites.append(A)
        right_sites.insert(0, B)

        chi_I = len(schmidt.get(0, []))
        chi_tau = len(schmidt.get(1, []))
        chi = chi_I + chi_tau

        E = 0.0j
        for key, block_L in left_env.items():
            if key not in right_env:
                continue
            _, q_bra, q_ket = key
            if q_bra not in schmidt or q_ket not in schmidt:
                continue
            E += np.einsum(
                "ij,ij,i,j->", block_L, right_env[key],
                schmidt[q_bra], schmidt[q_ket]
            )
        E = float(E.real)

        history.append({
            "L": L, "E": E, "chi": chi,
            "chi_I": chi_I, "chi_tau": chi_tau,
            "discarded_weight": discarded,
            "matvec_calls": calls,
            "eigenvalues": eigenvalues.copy(),
            "e_bulk": None if previous_energy is None
                      else (E - previous_energy) / 2
        })
        previous_energy = E

        if verbose:
            print(f"\rGrowth: L={L:4d}/{max_sites} chi={chi:4d}    ",
                  end="", flush=True)

        # Save only at a completed two-site growth step.
        now = perf_counter()
        if checkpoint_path is not None and now - last_save >= checkpoint_interval:
            state = {
                "version": 1, "stage": "growth",
                "parameters": {
                    "Jeff": float(jeff), "chi": int(chi_max),
                    "L": int(max_sites), "x_initial": int(x_initial),
                    "x_final": int(x_final)
                },
                "next_step": step + 1,
                "left_env": left_env, "right_env": right_env,
                "schmidt": schmidt,
                "left_sites": left_sites, "right_sites": right_sites,
                "growth_history": history,
                "previous_energy": previous_energy
            }
            save_checkpoint(state, checkpoint_path)
            last_save = now
            print(f"\nGrowth checkpoint saved at L={L}.", flush=True)

    # Absorb final Schmidt values exactly once, after growth is complete.
    for (qL, qR), block in left_sites[-1].items():
        left_sites[-1][(qL, qR)] = block * schmidt[qR][None, :]

    mps = ConstrainedMPS(
        left_sites + right_sites,
        x_initial=x_initial, x_final=x_final
    )
    return mps, history


from constrained_DMRG.sweep import sweep
from constrained_DMRG.energy import energy


def anyon_grow_and_sweep(
    jeff, chi_max, max_sites,
    number_of_sweeps=20, tol=1e-9,
    verbose=True, x_initial=0, x_final=0,
    checkpoint_path=None, checkpoint_interval=1800,
    resume=True
):
    """Normal growth + polishing, with restartable checkpoints at safe boundaries."""
    total_start = perf_counter()
    params = {
        "Jeff": float(jeff), "chi": int(chi_max), "L": int(max_sites),
        "x_initial": int(x_initial), "x_final": int(x_final),
        "tol": float(tol), "number_of_sweeps": int(number_of_sweeps)
    }

    state = None
    if resume and checkpoint_path is not None and checkpoint_path.exists():
        state = load_checkpoint(checkpoint_path)
        stored_params = state.get("parameters", {})
        keys_to_check = (
            ("Jeff", "chi", "L", "x_initial", "x_final")
            if state.get("stage") == "growth" else tuple(params)
        )
        if any(stored_params.get(k) != params[k] for k in keys_to_check):
            raise ValueError(
                "Existing checkpoint parameters do not match this run. "
                "Use a separate output directory rather than overwriting it."
            )
        if verbose:
            print(f"Resuming checkpoint stage: {state['stage']}", flush=True)

    if state is None or state.get("stage") == "growth":
        growth_resume = state if state is not None else None
        mps, growth_history = anyon_idmrg(
            jeff, chi_max, max_sites, verbose=verbose,
            x_initial=x_initial, x_final=x_final,
            checkpoint_path=checkpoint_path,
            checkpoint_interval=checkpoint_interval,
            resume_state=growth_resume
        )
        mpo = fibonacci_mpo(max_sites, jeff)
        E_before = energy(mps, mpo)
        sweep_history = []
        completed_sweeps = 0
        sweep_progress = None
        state = {
            "version": 1, "stage": "polishing", "parameters": params,
            "mps": mps, "growth_history": growth_history,
            "sweep_history": sweep_history,
            "energy_before_polishing": E_before,
            "completed_sweeps": completed_sweeps,
            "sweep_progress": None
        }
        if checkpoint_path is not None:
            save_checkpoint(state, checkpoint_path)
    elif state.get("stage") == "polishing":
        mps = state["mps"]
        growth_history = state["growth_history"]
        sweep_history = state["sweep_history"]
        E_before = state["energy_before_polishing"]
        completed_sweeps = state["completed_sweeps"]
        sweep_progress = state.get("sweep_progress")
        mpo = fibonacci_mpo(max_sites, jeff)
    elif state.get("stage") == "complete":
        mps = state["mps"]
        return (mps, state["energy"], state["energy_before_polishing"],
                state["growth_history"], state["sweep_history"])
    else:
        raise ValueError(f"Unknown checkpoint stage: {state.get('stage')}")

    if verbose:
        print("\nGrowth complete, now polishing...\n", flush=True)

    remaining = max(0, number_of_sweeps - completed_sweeps)

    def after_sweep(current_mps, new_history, progress):
        nonlocal sweep_history, completed_sweeps, state, sweep_progress
        if new_history:
            sweep_history.extend(new_history)
            completed_sweeps = len(sweep_history)
        sweep_progress = progress
        state = {
            "version": 2, "stage": "polishing", "parameters": params,
            "mps": current_mps, "growth_history": growth_history,
            "sweep_history": sweep_history,
            "energy_before_polishing": E_before,
            "completed_sweeps": completed_sweeps,
            "sweep_progress": sweep_progress
        }
        if checkpoint_path is not None:
            save_checkpoint(state, checkpoint_path)
            if progress is None:
                print(f"\nPolishing checkpoint saved after sweep {completed_sweeps}.", flush=True)
            else:
                print(
                    f"\nPolishing checkpoint saved: sweep {completed_sweeps + 1}, "
                    f"{progress['direction']} next bond={progress['next_i']}.", flush=True
                )

    if remaining:
        mps, E_after, new_history = sweep(
            mps, mpo, bond_dim=chi_max,
            number_of_sweeps=remaining, tol=tol, verbose=verbose,
            sweep_offset=completed_sweeps,
            checkpoint_callback=after_sweep,
            checkpoint_interval=checkpoint_interval,
            resume_state=sweep_progress
        )
    else:
        E_after = energy(mps, mpo)

    final_state = {
        "version": 1, "stage": "complete", "parameters": params,
        "mps": mps, "growth_history": growth_history,
        "sweep_history": sweep_history,
        "energy_before_polishing": E_before,
        "energy": E_after,
        "completed_sweeps": len(sweep_history)
    }
    if checkpoint_path is not None:
        save_checkpoint(final_state, checkpoint_path)

    if verbose:
        print(f"Total time: {perf_counter() - total_start:.2f} s", flush=True)
    return mps, E_after, E_before, growth_history, sweep_history
