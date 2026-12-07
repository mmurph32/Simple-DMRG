import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from AGS_Anyon_Model.anyon_idmrg import anyon_grow_and_sweep
from dmrg.entanglement import entanglement_entropy
from AGS_Anyon_Model.local_correlators import local_correlators

L = 103
chi = 32
Jeff = -10

# Jeff = +1 -> c = 0.8 -> L -> 3k + 1;        Jeff = -1 -> c = 0.7 -> L -> 2k + 1

mps, E, E_before, history = anyon_grow_and_sweep(
    jeff=Jeff,
    chi_max=chi,
    max_sites=L,
    penalty=50, # Blockade Constraint
    boundary_penalty=50,
    number_of_sweeps=5,
    tol=1e-9,
    verbose=True,
    x_initial=0,
    x_final=0 # (0, 1) = (1, tau)
)




from AGS_Anyon_Model.local_correlators import local_occupation

n = local_occupation(mps)

print(f"Ground-state energy: {E:.10f}")

print(f"Left boundary  P(1):   {n[0]:.8f}")
print(f"Left boundary  P(tau): {1-n[0]:.8f}")

print(f"Right boundary P(1):   {n[-1]:.8f}")
print(f"Right boundary P(tau): {1-n[-1]:.8f}")


n = 1 - local_occupation(mps)

plt.figure(figsize=(12, 4))
plt.plot(np.arange(1, L+1), n, "o-", markersize=3)
plt.xlabel("Site position")
plt.ylabel(r"$\langle n_i \rangle$")
plt.title(f"L={L}, chi={chi}, Jeff={Jeff}")
plt.ylim(-0.05, 1.05)
plt.tight_layout()
plt.show()


print(f"i = 50 P(1):   {n[49]:.8f}")
print(f"i = 51 P(1):   {n[50]:.8f}")
