import numpy as np


def combine_tensors(A, B):

    theta = {}

    for (qL, qM), block_A in A.items():

        for (qM_next, qR), block_B in B.items():

            if qM != qM_next:
                continue

            theta[(qL, qM, qR)] = block_A @ block_B

    return theta

def sector_svd(theta):

    sectors = {}

    for qM in (0, 1):

        keys = [
            key for key in theta
            if key[1] == qM
        ]

        if not keys:
            continue

        # Incoming and outgoing charge sectors
        left_charges = sorted(set(
            key[0] for key in keys
        ))

        right_charges = sorted(set(
            key[2] for key in keys
        ))

        # Construct the sector matrix
        M = np.block([
            [
                theta[(qL, qM, qR)]
                for qR in right_charges
            ]
            for qL in left_charges
        ])

        # SVD
        U, S, Vh = np.linalg.svd(
            M, full_matrices=False
        )

        sectors[qM] = {
            "U": U,
            "S": S,
            "Vh": Vh,
            "left_charges": left_charges,
            "right_charges": right_charges
        }

    return sectors

def truncate_sectors(sectors, bond_dim, svd_min=1e-12):

    # Collective norm of both sectors
    norm = np.sqrt(sum(
        np.sum(data["S"]**2)
        for data in sectors.values()
    ))

    if norm == 0:
        raise ValueError("Zero two-site tensor")

    # Collect all normalised singular values
    values = []

    for qM, data in sectors.items():

        for s in data["S"]:

            values.append((s / norm, qM))

    # Sort from largest to smallest
    values.sort(key=lambda x: x[0], reverse=True)

    # Determine total number of retained states
    chi = min(
        bond_dim,
        max(1, sum(s >= svd_min for s, q in values))
    )

    kept = values[:chi]
    discarded = values[chi:]

    # Number of retained states in each sector
    chi_sectors = {
        0: 0,
        1: 0
    }

    for s, qM in kept:

        chi_sectors[qM] += 1

    # Discarded weight
    discarded_weight = sum(
        s**2 for s, qM in discarded
    )

    return chi_sectors, discarded_weight

def truncation(theta, bond_dim, direction, svd_min=1e-12):

    if direction not in ("left", "right", "centre"):
        raise ValueError("Invalid direction")
    
    if bond_dim < 1:
        raise ValueError("bond_dim must be positive")

    # Sector-wise SVD
    sectors = sector_svd(theta)

    # Allocate bond dimensions
    chi_sectors, discarded_weight = truncate_sectors(
        sectors, bond_dim, svd_min
    )

    # Collective norm of retained singular values
    norm = np.sqrt(sum(
        np.sum(data["S"][:chi_sectors[qM]]**2)
        for qM, data in sectors.items()
    ))

    A = {}
    B = {}
    singular_values = {}

    for qM, data in sectors.items():

        chi = chi_sectors[qM]

        if chi == 0:
            continue

        U = data["U"][:, :chi]
        S = data["S"][:chi] / norm
        Vh = data["Vh"][:chi, :]

        singular_values[qM] = S

        left_charges = data["left_charges"]
        right_charges = data["right_charges"]

        # Absorb singular values
        if direction == "right":

            M_left = U
            M_right = S[:, None] * Vh

        elif direction == "left":

            M_left = U * S[None, :]
            M_right = Vh

        else:

            M_left = U
            M_right = Vh

        # Reconstruct left tensor
        start = 0

        for qL in left_charges:

            height = theta[
                (qL, qM, right_charges[0])
            ].shape[0]

            A[(qL, qM)] = M_left[
                start:start + height, :
            ]

            start += height

        # Reconstruct right tensor
        start = 0

        for qR in right_charges:

            width = theta[
                (left_charges[0], qM, qR)
            ].shape[1]

            B[(qM, qR)] = M_right[
                :, start:start + width
            ]

            start += width

    return A, B, discarded_weight, singular_values