import numpy as np


def update_left_env(L, A, W):

    L_new = {}

    for (a, b, bra, ket), coefficient in W.items():

        if bra not in A or ket not in A:
            continue

        env_key = (a, bra[0], ket[0])

        if env_key not in L:
            continue

        block = coefficient * (
            A[bra].conj().T @ L[env_key] @ A[ket]
        )

        new_key = (b, bra[1], ket[1])

        if new_key in L_new:
            L_new[new_key] += block
        else:
            L_new[new_key] = block

    return L_new


def update_right_env(R, A, W):

    R_new = {}

    for (a, b, bra, ket), coefficient in W.items():

        if bra not in A or ket not in A:
            continue

        env_key = (b, bra[1], ket[1])

        if env_key not in R:
            continue

        block = coefficient * (
            A[bra].conj() @ R[env_key] @ A[ket].T
        )

        new_key = (a, bra[0], ket[0])

        if new_key in R_new:
            R_new[new_key] += block
        else:
            R_new[new_key] = block

    return R_new


def left_boundary(mps):

    q = mps.x_initial

    return {
        (0, q, q): np.ones((1, 1), dtype=complex)
    }


def right_boundary(mps):

    q = mps.x_final

    return {
        (1, q, q): np.ones((1, 1), dtype=complex)
    }


def build_environments(mps, mpo, centre):

    N = len(mps.tensors)

    if not 0 <= centre < N - 1:
        raise ValueError("Invalid two-site centre")

    L = left_boundary(mps)
    R = right_boundary(mps)

    for i in range(centre):

        L = update_left_env(
            L,
            mps.tensors[i],
            mpo.tensors[i]
        )

    for i in range(N - 1, centre + 1, -1):

        R = update_right_env(
            R,
            mps.tensors[i],
            mpo.tensors[i]
        )

    return L, R