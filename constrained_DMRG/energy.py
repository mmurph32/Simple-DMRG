import numpy as np

from constrained_DMRG.environments import (
    left_boundary,
    update_left_env
)


def energy(mps, mpo):

    if len(mps.tensors) != len(mpo.tensors):
        raise ValueError("MPS and MPO lengths differ")

    env = left_boundary(mps)

    for A, W in zip(mps.tensors, mpo.tensors):

        env = update_left_env(env, A, W)

    q = mps.x_final

    E = env.get(
        (1, q, q),
        np.zeros((1, 1))
    ).item()

    return np.real_if_close(E).item()