import numpy as np
from copy import deepcopy

from constrained_DMRG.canonical import right_canonicalise


def entanglement_entropy(mps):

    # Preserve the original MPS
    mps = deepcopy(mps)
    mps = right_canonicalise(mps)

    L = mps.L
    N = len(mps.tensors)

    entropy = np.zeros(L)
    occupation = np.zeros(L)

    chi_I = np.zeros(L, dtype=int)
    chi_tau = np.zeros(L, dtype=int)

    # Fixed boundary charges
    occupation[0] = mps.x_initial
    occupation[-1] = mps.x_final

    chi_I[0] = int(mps.x_initial == 0)
    chi_I[-1] = int(mps.x_final == 0)

    chi_tau[0] = int(mps.x_initial == 1)
    chi_tau[-1] = int(mps.x_final == 1)

    for i in range(N - 1):

        A = mps.tensors[i]
        B = mps.tensors[i + 1]

        new_A = {}
        R_blocks = {}
        schmidt = {}

        # SVD separately for each outgoing charge
        for qR in (0, 1):

            keys = [
                key for key in A
                if key[1] == qR
            ]

            if not keys:
                continue

            heights = [
                A[key].shape[0]
                for key in keys
            ]

            M = np.concatenate(
                [A[key] for key in keys],
                axis=0
            )

            U, S, Vh = np.linalg.svd(
                M, full_matrices=False
            )

            schmidt[qR] = S

            # Split U back into charge blocks
            start = 0

            for key, height in zip(keys, heights):

                new_A[key] = U[start:start + height, :]
                start += height

            R_blocks[qR] = S[:, None] * Vh

        # Collective Schmidt probabilities
        norm_squared = sum(
            np.sum(S**2)
            for S in schmidt.values()
        )

        # Bond corresponds to fusion label x_(i+1)
        j = i + 1

        for q, S in schmidt.items():

            p = S**2 / norm_squared

            nonzero = p[p > 0]

            entropy[j] -= np.sum(
                nonzero * np.log(nonzero)
            )

            if q == 0:
                chi_I[j] = len(S)

            else:
                chi_tau[j] = len(S)
                occupation[j] = np.sum(p)

        # Move orthogonality centre to the right
        mps.tensors[i] = new_A

        for (qL, qR), block in B.items():

            B[(qL, qR)] = R_blocks[qL] @ block

    return entropy, occupation, chi_I, chi_tau