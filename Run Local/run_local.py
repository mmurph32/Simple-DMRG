import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pickle

from constrained_DMRG.grow import anyon_grow_and_sweep
from constrained_DMRG.checkpoint import save_mps


L = 103
chi = 32
Jeff = 0.25

x_initial = 0
x_final = 0

number_of_sweeps = 20
tol = 1e-9

# Output directory

TAG = (
    f"L={L}_chi={chi}_Jeff={Jeff}"
    f"_xi={x_initial}_xf={x_final}"
    f"_tol={tol:.0e}"
)

OUTPUT = ROOT / "outputs" / "constrained" / TAG
OUTPUT.mkdir(parents=True, exist_ok=True)


mps, E, E_before, growth_history, sweep_history = (
    anyon_grow_and_sweep(
        jeff=Jeff,
        chi_max=chi,
        max_sites=L,
        number_of_sweeps=number_of_sweeps,
        tol=tol,
        verbose=True,
        x_initial=x_initial,
        x_final=x_final
    )
)

# Save results

save_mps(mps, OUTPUT / "mps.pkl")

with open(OUTPUT / "history.pkl", "wb") as f:
    pickle.dump({
        "growth": growth_history,
        "sweeps": sweep_history,
        "energy": E,
        "energy_before_polishing": E_before,
        "tol": tol,
        "max_sweeps": number_of_sweeps
    }, f, protocol=pickle.HIGHEST_PROTOCOL)

print(f"\nResults saved.")