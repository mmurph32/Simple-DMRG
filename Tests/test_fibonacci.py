import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from AGS_Anyon_Model.anyon_idmrg import anyon_grow_and_sweep
from dmrg.entanglement import entanglement_entropy
from AGS_Anyon_Model.local_correlators import local_correlators

L = 199
chi = 64
Jeff = -1.0 # Jeff = 1 -> c = 0.8 -> L -> 3k + 1;        Jeff = -1 -> c = 0.7 -> L -> 2k + 1

mps, E, E_before, history = anyon_grow_and_sweep(
    jeff=Jeff,
    chi_max=chi,
    max_sites=L,
    penalty=50,
    number_of_sweeps=5,
    tol=1e-9,
    verbose=True,
    x_final=0 # (0, 1) = (1, tau)
)

# Entanglement entropy
S = entanglement_entropy(mps)

np.save(f"anyon_entropy_L={L}_chi={chi}_Jeff={Jeff}.npy", S)
print("Entropy saved.")


# Local Correlators
nn = local_correlators(mps)

np.save(f"anyon_nn_L={L}_chi={chi}_Jeff={Jeff}.npy", nn)
print("Nearest-neighbour occupation saved.")
