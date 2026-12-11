import numpy as np

from constrained_DMRG.truncation import combine_tensors
from constrained_DMRG.mpo import BASIS_3


def build_theta(A, B):

    theta = combine_tensors(A, B)

    # Dimensions of the outer virtual sectors
    left_dims = {
        qL: block.shape[0]
        for (qL, qM), block in A.items()
    }

    right_dims = {
        qR: block.shape[1]
        for (qM, qR), block in B.items()
    }

    # Include every compatible fusion path
    for qL, qM, qR in BASIS_3:

        if qL not in left_dims or qR not in right_dims:
            continue

        key = (qL, qM, qR)

        if key not in theta:

            theta[key] = np.zeros(
                (left_dims[qL], right_dims[qR]),
                dtype=complex
            )

    return theta

def effective_action_matrix_free(
    mpo, centre, theta, L_env, R_env
):

    W1 = mpo.tensors[centre]
    W2 = mpo.tensors[centre + 1]

    result = {
        key: np.zeros(block.shape, dtype=complex)
        for key, block in theta.items()
    }

    for (a, b, bra1, ket1), w1 in W1.items():

        for (b_next, c, bra2, ket2), w2 in W2.items():

            # Match MPO channels
            if b != b_next:
                continue

            # Match shared fusion charges
            if bra1[1] != bra2[0]:
                continue

            if ket1[1] != ket2[0]:
                continue

            # Three-label fusion paths
            bra = (bra1[0], bra1[1], bra2[1])
            ket = (ket1[0], ket1[1], ket2[1])

            if bra not in result or ket not in theta:
                continue

            # Compatible environments
            L_key = (a, bra[0], ket[0])
            R_key = (c, bra[2], ket[2])

            if L_key not in L_env:
                continue

            if R_key not in R_env:
                continue

            result[bra] += w1 * w2 * (
                L_env[L_key]
                @ theta[ket]
                @ R_env[R_key].T
            )

    return result

def build_contraction_paths(mpo, centre, theta, L_env, R_env):

    W1 = mpo.tensors[centre]
    W2 = mpo.tensors[centre + 1]

    coefficients = {}

    for (a, b, bra1, ket1), w1 in W1.items():

        for (b_next, c, bra2, ket2), w2 in W2.items():

            if b != b_next:
                continue

            if bra1[1] != bra2[0]:
                continue

            if ket1[1] != ket2[0]:
                continue

            bra = (bra1[0], bra1[1], bra2[1])
            ket = (ket1[0], ket1[1], ket2[1])

            if bra not in theta or ket not in theta:
                continue

            L_key = (a, bra[0], ket[0])
            R_key = (c, bra[2], ket[2])

            if L_key not in L_env:
                continue

            if R_key not in R_env:
                continue

            # Merge identical contraction paths
            key = (bra, ket, L_key, R_key)

            coefficients[key] = (
                coefficients.get(key, 0.0) + w1 * w2
            )

    paths = []

    for (bra, ket, L_key, R_key), coefficient in coefficients.items():

        if coefficient == 0:
            continue

        paths.append((
            bra,
            ket,
            coefficient,
            L_env[L_key],
            R_env[R_key].T
        ))

    return paths


def effective_action_fast(theta, paths):

    result = {
        key: np.zeros(block.shape, dtype=complex)
        for key, block in theta.items()
    }

    for bra, ket, coefficient, L, R_T in paths:

        result[bra] += coefficient * (
            L @ theta[ket] @ R_T
        )

    return result