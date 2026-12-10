import numpy as np



PHI = (1 + np.sqrt(5.0)) / 2

TRANSITIONS = [
    (0, 1),
    (1, 0),
    (1, 1)
]

BASIS_3 = [
    (0, 1, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0),
    (1, 1, 1)
]


def local_projector():

    P = np.zeros((5, 5))

    P[0, 0] = 1.0

    P[2, 2] = PHI**(-2)
    P[4, 4] = PHI**(-1)

    P[2, 4] = PHI**(-1.5)
    P[4, 2] = PHI**(-1.5)

    return P

BASIS_4 = [
    (0, 1, 0, 1),
    (0, 1, 1, 0),
    (0, 1, 1, 1),
    (1, 0, 1, 0),
    (1, 0, 1, 1),
    (1, 1, 0, 1),
    (1, 1, 1, 0),
    (1, 1, 1, 1)
]


def overlapping_projectors():

    P = local_projector()

    P0 = np.zeros((8, 8))
    P1 = np.zeros((8, 8))

    for i, bra in enumerate(BASIS_4):

        for j, ket in enumerate(BASIS_4):

            # P0 acts on the first three labels
            if bra[3] == ket[3]:

                a = BASIS_3.index(bra[:3])
                b = BASIS_3.index(ket[:3])

                P0[i, j] = P[a, b]

            # P1 acts on the last three labels
            if bra[0] == ket[0]:

                a = BASIS_3.index(bra[1:])
                b = BASIS_3.index(ket[1:])

                P1[i, j] = P[a, b]

    return P0, P1

def local_ring(parity, theta=6*np.pi/5):

    P0, P1 = overlapping_projectors()

    alpha = np.exp(
        (-1)**(parity + 1) * 1j * theta
    )

    product = P0 @ P1

    ring = -(
        alpha * product
        + alpha.conjugate() * product.conj().T
    )

    return ring

def operator_terms(operator, basis, tol=1e-14):

    terms = []

    for i, bra in enumerate(basis):

        for j, ket in enumerate(basis):

            coefficient = operator[i, j]

            if abs(coefficient) < tol:
                continue

            operators = []

            for k in range(len(bra) - 1):

                bra_transition = (bra[k], bra[k + 1])
                ket_transition = (ket[k], ket[k + 1])

                operators.append(
                    (bra_transition, ket_transition)
                )

            terms.append((coefficient, operators))

    return terms

def add_entry(W, a, b, bra, ket, coefficient):

    key = (a, b, bra, ket)

    W[key] = W.get(key, 0.0) + coefficient

def add_identity(W, channel):

    for transition in TRANSITIONS:

        add_entry(
            W,
            channel,
            channel,
            transition,
            transition,
            1.0
        )

class ConstrainedMPO:

    def __init__(self, tensors, D):

        self.tensors = tensors
        self.N = len(tensors)
        self.L = self.N + 1
        self.D = D

def fibonacci_mpo(L, jeff, theta=6*np.pi/5):

    N = L - 1

    P_terms = operator_terms(
        jeff * local_projector(), BASIS_3
    )

    R_even = operator_terms(
        local_ring(0, theta), BASIS_4
    )

    R_odd = operator_terms(
        local_ring(1, theta), BASIS_4
    )

    even = {}
    odd = {}

    for W in (even, odd):
        add_identity(W, 0)
        add_identity(W, 1)

    # Shared intermediate channels
    channels = {}

    def get_channel(suffix):

        suffix = tuple(suffix)

        if suffix not in channels:
            channels[suffix] = len(channels) + 2

        return channels[suffix]

    # Start Hamiltonian terms
    for W, ring_terms in [
        (even, R_even),
        (odd, R_odd)
    ]:

        for coefficient, ops in P_terms + ring_terms:

            channel = get_channel(ops[1:])

            add_entry(
                W, 0, channel,
                *ops[0], coefficient
            )

    # Complete all remaining operator sequences
    pending = list(channels)

    while pending:

        suffix = pending.pop()

        a = channels[suffix]

        if len(suffix) == 1:

            b = 1

        else:

            remaining = suffix[1:]

            if remaining not in channels:
                get_channel(remaining)
                pending.append(remaining)

            b = channels[remaining]

        for W in (even, odd):

            add_entry(
                W, a, b,
                *suffix[0], 1.0
            )

    # Construct open chain
    tensors = []

    for i in range(N):

        W = (even if i % 2 == 0 else odd).copy()

        if i == 0:
            W = {
                key: value for key, value in W.items()
                if key[0] == 0
            }

        if i == N - 1:
            W = {
                key: value for key, value in W.items()
                if key[1] == 1
            }

        tensors.append(W)

    return ConstrainedMPO(
        tensors,
        D=len(channels) + 2
    )


def compress_mpo(mpo, tol=1e-12):

    D = mpo.D

    transition_index = {
        t: i for i, t in enumerate(TRANSITIONS)
    }

    # Convert sparse MPO tensors to dense arrays
    tensors = []

    for W in mpo.tensors:

        M = np.zeros((D, 3, 3, D), dtype=complex)

        for (a, b, bra, ket), coefficient in W.items():

            s = transition_index[bra]
            t = transition_index[ket]

            M[a, s, t, b] = coefficient

        tensors.append(M)

    # Select open boundaries
    tensors[0] = tensors[0][0:1, :, :, :]
    tensors[-1] = tensors[-1][:, :, :, 1:2]

    # Left-to-right SVD compression
    for i in range(len(tensors) - 1):

        W = tensors[i]

        Dl, d1, d2, Dr = W.shape

        M = W.reshape(Dl * d1 * d2, Dr)

        U, S, Vh = np.linalg.svd(
            M, full_matrices=False
        )

        keep = np.count_nonzero(S > tol * S[0])

        tensors[i] = U[:, :keep].reshape(
            Dl, d1, d2, keep
        )

        R = S[:keep, None] * Vh[:keep]

        tensors[i + 1] = np.tensordot(
            R, tensors[i + 1], axes=(1, 0)
        )

    # Right-to-left SVD compression
    for i in range(len(tensors) - 1, 0, -1):

        W = tensors[i]

        Dl, d1, d2, Dr = W.shape

        M = W.reshape(Dl, d1 * d2 * Dr)

        U, S, Vh = np.linalg.svd(
            M, full_matrices=False
        )

        keep = np.count_nonzero(S > tol * S[0])

        tensors[i] = Vh[:keep].reshape(
            keep, d1, d2, Dr
        )

        R = U[:, :keep] * S[:keep]

        tensors[i - 1] = np.tensordot(
            tensors[i - 1], R, axes=(-1, 0)
        )

    return tensors