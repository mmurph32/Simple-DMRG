import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

print(ROOT)
from constrained_DMRG.mps import ConstrainedMPS, product_state

# Simple Product State

# mps = product_state([0, 1, 0, 1, 0])

# print("L:", mps.L)
# print("Number of tensors:", len(mps.tensors))

# for i, A in enumerate(mps.tensors):
#     print(f"A{i}:", A)

# print("Correct path:", mps.amplitude([0, 1, 0, 1, 0]))
# print("Forbidden path:", mps.amplitude([0, 1, 0, 0, 0]))
# print("Wrong boundary:", mps.amplitude([1, 1, 0, 1, 0]))
# print("Other allowed path:", mps.amplitude([0, 1, 1, 1, 0]))

# # Superposition

tensors = [
    {
        (0, 1): np.ones((1, 1))
    },
    {
        (1, 0): np.ones((1, 1)) / np.sqrt(2),
        (1, 1): np.ones((1, 1)) / np.sqrt(2)
    },
    {
        (0, 1): np.ones((1, 1)),
        (1, 1): np.ones((1, 1))
    },
    {
        (1, 0): np.ones((1, 1))
    }
]

mps = ConstrainedMPS(tensors, x_initial=0, x_final=0)

print(mps.amplitude([0, 1, 0, 1, 0]))
print(mps.amplitude([0, 1, 1, 1, 0]))
print(mps.amplitude([0, 1, 0, 0, 0]))


# Contract

# psi = mps.contract()

# print("Wavefunction:", psi)
# print("Norm:", np.linalg.norm(psi))
# print("Nonzero amplitudes:", np.count_nonzero(psi))

mps.check_valid()

# Canonicalise

from constrained_DMRG.canonical import right_canonicalise

# psi_before = mps.contract()

# mps = right_canonicalise(mps)

# # psi_after = mps.contract()

# # mps.check_valid()

# # print("Norm before:", np.linalg.norm(psi_before))
# # print("Norm after: ", np.linalg.norm(psi_after))

# # print(
# #     "Wavefunction difference:",
# #     np.linalg.norm(psi_before - psi_after)
# # )

# for i, A in enumerate(mps.tensors[1:], start=1):

#     for qL in (0, 1):

#         blocks = [
#             block for (left, right), block in A.items()
#             if left == qL
#         ]

#         if not blocks:
#             continue

#         M = np.concatenate(blocks, axis=1)

#         error = np.linalg.norm(
#             M @ M.conj().T - np.eye(M.shape[0])
#         )

#         print(f"Tensor {i}, sector {qL}: error = {error:.3e}")

import numpy as np

from constrained_DMRG.mps import ConstrainedMPS
from constrained_DMRG.canonical import (
    left_canonicalise,
    right_canonicalise
)

rng = np.random.default_rng(42)

def random_block(Dl, Dr):
    return (
        rng.standard_normal((Dl, Dr))
        + 1j * rng.standard_normal((Dl, Dr))
    )

# Sector dimensions at each fusion label
dims = [
    {0: 1},
    {1: 1},
    {0: 2, 1: 3},
    {0: 3, 1: 4},
    {0: 2, 1: 3},
    {1: 1},
    {0: 1}
]

allowed = [(0, 1), (1, 0), (1, 1)]

tensors = []

for left, right in zip(dims[:-1], dims[1:]):

    A = {}

    for qL, qR in allowed:

        if qL in left and qR in right:

            A[(qL, qR)] = random_block(
                left[qL], right[qR]
            )

    tensors.append(A)

mps = ConstrainedMPS(
    tensors,
    x_initial=0,
    x_final=0
)

#mps.check_valid()

# Reference normalised wavefunction
psi = mps.contract()
psi /= np.linalg.norm(psi)

# Right canonicalisation
mps = right_canonicalise(mps)
#mps.check_valid()

# print(
#     "Right canonicalisation error:",
#     np.linalg.norm(psi - mps.contract())
# )

# Left canonicalisation
mps = left_canonicalise(mps)
#mps.check_valid()

# print(
#     "Left canonicalisation error:",
#     np.linalg.norm(psi - mps.contract())
# )

# # Inspect resulting block dimensions
# for i, A in enumerate(mps.tensors):

#     print(f"\nTensor {i}")

#     for key, block in A.items():
#         print(key, block.shape)

print("combining")
from constrained_DMRG.truncation import combine_tensors

A = mps.tensors[2]
B = mps.tensors[3]

theta = combine_tensors(A, B)

for key, block in theta.items():
    print(key, block.shape)