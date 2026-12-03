import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from AGS_Anyon_Model.anyon_idmrg import anyon_grow_and_sweep
from dmrg.entanglement import entanglement_entropy
from AGS_Anyon_Model.local_correlators import local_correlators

L = 199
chi = 32
Jeff = 1.0 

# Jeff = +1 -> c = 0.8 -> L -> 3k + 1;        Jeff = -1 -> c = 0.7 -> L -> 2k + 1

mps, E, E_before, history = anyon_grow_and_sweep(
    jeff=Jeff,
    chi_max=chi,
    max_sites=L,
    penalty=100,
    number_of_sweeps=5,
    tol=1e-9,
    verbose=True,
    x_final=0 # (0, 1) = (1, tau)
)

# Entanglement entropy
S = entanglement_entropy(mps)


DATA = ROOT / "Data"

np.save(DATA / f"anyon_entropy_L={L}_chi={chi}_Jeff={Jeff}.npy", S)
print("Entropy saved.")


# Local Correlators
nn = local_correlators(mps)

np.save(DATA / f"anyon_nn_L={L}_chi={chi}_Jeff={Jeff}.npy", nn)
print("Nearest-neighbour occupation saved.")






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


proj = local_projectors(mps)

print("Entropy length:", len(S))
print("Projector length:", len(proj))
print("Minimum projector:", np.min(proj))
print("Maximum projector:", np.max(proj))

np.save(
    DATA / f"anyon_P1_L={L}_chi={chi}_Jeff={Jeff}.npy",
    proj
)

plt.plot(np.arange(2, L), proj, ".-")
plt.xlabel("Central fusion label position")
plt.ylabel(r"$\langle P^{(1)}_{i,i+1}\rangle$")
plt.tight_layout()
plt.show()

np.save(
    DATA / f"anyon_P1_L={L}_chi={chi}_Jeff={Jeff}.npy",
    proj
)

print("Identity fusion projector saved.")