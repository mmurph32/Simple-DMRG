import pickle
from pathlib import Path

from constrained_DMRG.mps import ConstrainedMPS


def save_mps(mps, filename):

    data = {
        "tensors": mps.tensors,
        "L": mps.L,
        "x_initial": mps.x_initial,
        "x_final": mps.x_final
    }

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    with open(filename, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_mps(filename):

    with open(filename, "rb") as f:
        data = pickle.load(f)

    return ConstrainedMPS(
        data["tensors"],
        x_initial=data["x_initial"],
        x_final=data["x_final"]
    )