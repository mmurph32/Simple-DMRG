import sys
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from constrained_DMRG.mpo import (
    fibonacci_mpo,
    compress_mpo
)

mpo = fibonacci_mpo(L=103, jeff=-1.3)

compressed = compress_mpo(mpo)

print("Original D:", mpo.D)

print("Compressed bulk shapes:")
print(compressed[50].shape)
print(compressed[51].shape)

print("Maximum compressed D:",
      max(W.shape[-1] for W in compressed))

print("Nonzero bulk elements:",
      np.count_nonzero(abs(compressed[50]) > 1e-12))