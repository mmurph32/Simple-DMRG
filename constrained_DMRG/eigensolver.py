import numpy as np

from scipy.sparse.linalg import LinearOperator, eigsh

from constrained_DMRG.effective_hamiltonian import (
    build_contraction_paths,
    effective_action_fast
)


def eigensolver(mpo, centre, theta, L_env, R_env,
                tol=1e-9, ncv=24, k=1):

    # Record the structure of theta
    keys = list(theta.keys())

    shapes = {
        key: theta[key].shape
        for key in keys
    }

    sizes = {
        key: theta[key].size
        for key in keys
    }

    dim = sum(sizes.values())

    # if not 1 <= k <= dim:
    #     raise ValueError("Invalid number of eigenvalues")  (for k = 1)

    k = min(k, dim)

    # Convert dictionary into vector
    def pack(blocks):

        return np.concatenate([
            blocks[key].reshape(-1)
            for key in keys
        ])

    # Convert vector back into dictionary
    def unpack(vector):

        blocks = {}
        start = 0

        for key in keys:

            size = sizes[key]

            blocks[key] = vector[
                start:start + size
            ].reshape(shapes[key])

            start += size

        return blocks

    # Precompute compatible contraction paths
    paths = build_contraction_paths(
        mpo, centre, theta, L_env, R_env
    )

    n_matvec = 0

    def apply_H(vector):

        nonlocal n_matvec
        n_matvec += 1

        theta_trial = unpack(vector)

        result = effective_action_fast(
            theta_trial, paths
        )

        return pack(result)

    H = LinearOperator(
        shape=(dim, dim),
        matvec=apply_H,
        dtype=np.complex128
    )

    # Small variational spaces:
    # ARPACK is unsuitable when k >= dim - 1
    if dim <= max(16, k + 1):

        identity = np.eye(dim, dtype=complex)

        H_dense = np.column_stack([
            apply_H(identity[:, i])
            for i in range(dim)
        ])

        eigenvalues, eigenvectors = np.linalg.eigh(H_dense)

        eigenvalues = eigenvalues[:k]
        eigenvectors = eigenvectors[:, :k]

    else:

        eigenvalues, eigenvectors = eigsh(
            H,
            k=k,
            which="SA",
            v0=pack(theta),
            tol=tol,
            ncv=min(dim, max(ncv, k + 2))
        )

    # Sort eigenvalues
    order = np.argsort(eigenvalues)

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Reconstruct optimised ground-state tensor
    theta_new = unpack(eigenvectors[:, 0])

    return eigenvalues[0], theta_new, eigenvalues, n_matvec