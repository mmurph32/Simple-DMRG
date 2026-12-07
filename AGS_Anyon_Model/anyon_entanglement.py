import numpy as np


def anyon_entanglement_entropy(mps):

    A = [T.copy() for T in mps.tensors]
    L = len(A)

    S = np.zeros(L)
    n = np.zeros(L)

    # ========================================
    # Right canonicalisation
    # ========================================

    for j in range(L - 1, 0, -1):

        Dl, d, Dr = A[j].shape

        Q, R = np.linalg.qr(
            A[j].reshape(Dl, d*Dr).T
        )

        A[j] = Q.T.reshape(Q.shape[1], d, Dr)

        A[j-1] = A[j-1] @ R.T

    # ========================================
    # Sweep through fusion labels
    # ========================================

    for j in range(L):

        # Separate Schmidt decomposition
        # for each possible fusion charge

        s_id = np.linalg.svd(
            A[j][:, 0, :],
            compute_uv=False
        )

        s_tau = np.linalg.svd(
            A[j][:, 1, :],
            compute_uv=False
        )

        p_id = s_id**2
        p_tau = s_tau**2

        # Normalise both sectors together
        norm = np.sum(p_id) + np.sum(p_tau)

        p_id /= norm
        p_tau /= norm

        # Probability of tau at the shared link
        n[j] = np.sum(p_tau)

        # Combine charge-resolved probabilities
        p = np.concatenate([p_id, p_tau])

        p = p[p > 1e-15]

        S[j] = -np.sum(p * np.log(p))

        # Move orthogonality centre one site right
        if j < L - 1:

            Dl, d, Dr = A[j].shape

            Q, R = np.linalg.qr(
                A[j].reshape(Dl*d, Dr)
            )

            A[j] = Q.reshape(Dl, d, Q.shape[1])

            A[j+1] = np.einsum(
                'ab,bsr->asr',
                R, A[j+1]
            )

    return S, n