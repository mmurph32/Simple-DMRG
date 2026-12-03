
import numpy as np


def identity_projector():

    phi = (1 + np.sqrt(5)) / 2

    P = np.zeros((8, 8))

    # 0 = identity, 1 = tau
    # |010> = |1 tau 1>
    # |101> = |tau 1 tau>
    # |111> = |tau tau tau>

    P[2, 2] = 1.0

    P[5, 5] = phi**(-2)
    P[7, 7] = phi**(-1)

    P[5, 7] = phi**(-1.5)
    P[7, 5] = phi**(-1.5)

    return P


def local_projectors(mps):

    A = mps.tensors
    L = len(A)

    P = identity_projector()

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

    proj = np.zeros(L - 2)

    for j in range(L - 2):

        # Combine three neighbouring MPS tensors
        B = np.einsum(
            'asb,btc,cud->astud',
            A[j], A[j+1], A[j+2],
            optimize=True
        )

        B = B.reshape(B.shape[0], 8, B.shape[-1])

        # Expectation value of identity fusion projector
        numerator = np.einsum(
            'ab,apr,pq,bqs,rs->',
            left, B.conj(), P, B, right[j+3],
            optimize=True
        ).real

        # Normalisation
        denominator = np.einsum(
            'ab,apr,bps,rs->',
            left, B.conj(), B, right[j+3],
            optimize=True
        ).real

        proj[j] = numerator / denominator

        # Update left environment
        left = np.einsum(
            'ab,asr,bsu->ru',
            left, A[j].conj(), A[j],
            optimize=True
        )

        left /= np.trace(left).real

    return proj
