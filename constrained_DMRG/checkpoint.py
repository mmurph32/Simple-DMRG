"""Atomic checkpoint and MPS persistence helpers."""

import os
import pickle
import tempfile
from pathlib import Path

from constrained_DMRG.mps import ConstrainedMPS


def save_checkpoint(state, filename):
    """Atomically save an arbitrary pickleable DMRG state."""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary = tempfile.mkstemp(
        prefix=filename.name + ".tmp.",
        dir=str(filename.parent)
    )
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, filename)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_checkpoint(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)


def save_mps(mps, filename):
    data = {
        "tensors": mps.tensors,
        "L": mps.L,
        "x_initial": mps.x_initial,
        "x_final": mps.x_final
    }

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(data, filename)


def load_mps(filename):
    data = load_checkpoint(filename)
    return ConstrainedMPS(
        data["tensors"],
        x_initial=data["x_initial"],
        x_final=data["x_final"]
    )
