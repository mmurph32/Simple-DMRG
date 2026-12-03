import numpy as np
from AGS_Anyon_Model.anyon_idmrg import anyon_grow_and_sweep


def local_correlators(mps):
    # Calculate <n_i n_(i+1)> from the final MPS
    A = mps.tensors
    L = len(A)

    # Right environments
    right = [None] * (L + 1)
    right[L] = np.ones((1, 1), dtype=complex)

    for j in range(L - 1, -1, -1):
        right[j] = np.einsum(
            'asr,bsu,ru->ab',
            A[j].conj(), A[j], right[j+1],
            optimize=True
        )
        right[j] /= np.trace(right[j]).real

    # Left environment
    left = np.ones((1, 1), dtype=complex)
    nn = np.zeros(L - 1)

    for j in range(L - 1):

        # Project both sites onto tau (physical index 1)
        B = A[j][:, 1, :] @ A[j+1][:, 1, :]

        numerator = np.einsum(
            'ab,ar,bs,rs->',
            left, B.conj(), B, right[j+2],
            optimize=True
        ).real

        # Norm of the two-site reduced state
        denominator = 0.0

        for s in (0, 1):
            for t in (0, 1):
                C = A[j][:, s, :] @ A[j+1][:, t, :]

                denominator += np.einsum(
                    'ab,ar,bs,rs->',
                    left, C.conj(), C, right[j+2],
                    optimize=True
                ).real

        nn[j] = numerator / denominator

        # Update left environment
        left = np.einsum(
            'ab,asr,bsu->ru',
            left, A[j].conj(), A[j],
            optimize=True
        )
        left /= np.trace(left).real

    return nn

def local_occupation(mps):

    A = mps.tensors
    L = len(A)

    # Right environments
    right = [None] * (L + 1)
    right[L] = np.ones((1, 1), dtype=complex)

    for j in range(L - 1, -1, -1):

        right[j] = np.einsum(
            'asr,bsu,ru->ab',
            A[j].conj(), A[j], right[j+1],
            optimize=True
        )

        right[j] /= np.trace(right[j]).real

    # Left environment
    left = np.ones((1, 1), dtype=complex)
    n = np.zeros(L)

    for j in range(L):

        # Project onto identity fusion label (index 0)
        B = A[j][:, 0, :]

        numerator = np.einsum(
            'ab,ar,bs,rs->',
            left, B.conj(), B, right[j+1],
            optimize=True
        ).real

        denominator = np.einsum(
            'ab,apr,bps,rs->',
            left, A[j].conj(), A[j], right[j+1],
            optimize=True
        ).real

        n[j] = numerator / denominator

        # Update left environment
        left = np.einsum(
            'ab,asr,bsu->ru',
            left, A[j].conj(), A[j],
            optimize=True
        )

        left /= np.trace(left).real

    return n