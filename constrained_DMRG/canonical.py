import numpy as np


def right_canonicalise(mps):

    for i in range(len(mps.tensors) - 1, 0, -1):

        A = mps.tensors[i]

        new_A = {}
        R_blocks = {}

        # Loop over incoming charge sectors
        for qL in (0, 1):

            keys = [
                key for key in A
                if key[0] == qL
            ]

            if not keys:
                continue

            # Record outgoing sector dimensions
            widths = [
                A[key].shape[1]
                for key in keys
            ]

            # Combine blocks horizontally (Tau Sector)
            M = np.concatenate(
                [A[key] for key in keys],
                axis=1
            )

            # QR decomposition
            Q, R = np.linalg.qr(
                M.conj().T,
                mode="reduced"
            )

            Q = Q.conj().T

            # Split Q back into its original blocks
            start = 0

            for key, width in zip(keys, widths):

                new_A[key] = Q[:, start:start + width]

                start += width

            R_blocks[qL] = R.conj().T

        mps.tensors[i] = new_A

        # Absorb R into the previous tensor
        B = mps.tensors[i - 1]

        for (qL, qR), block in B.items():

            B[(qL, qR)] = block @ R_blocks[qR]

    # Normalise the first tensor
    norm = np.sqrt(sum(
        np.linalg.norm(block)**2
        for block in mps.tensors[0].values()
    ))

    if norm == 0:
        raise ValueError("Cannot normalise a zero MPS")

    for key in mps.tensors[0]:

        mps.tensors[0][key] /= norm

    return mps


def left_canonicalise(mps):

    for i in range(len(mps.tensors) - 1):

        A = mps.tensors[i]

        new_A = {}
        R_blocks = {}

        # Loop over outgoing charge sectors
        for qR in (0, 1):

            keys = [
                key for key in A
                if key[1] == qR
            ]

            if not keys:
                continue

            # Record incoming sector dimensions
            heights = [
                A[key].shape[0]
                for key in keys
            ]

            # Combine blocks vertically
            M = np.concatenate(
                [A[key] for key in keys],
                axis=0
            )

            # QR decomposition
            Q, R = np.linalg.qr(
                M,
                mode="reduced"
            )

            # Split Q back into its original blocks
            start = 0

            for key, height in zip(keys, heights):

                new_A[key] = Q[start:start + height, :]

                start += height

            R_blocks[qR] = R

        mps.tensors[i] = new_A

        # Absorb R into the next tensor
        B = mps.tensors[i + 1]

        for (qL, qR), block in B.items():

            B[(qL, qR)] = R_blocks[qL] @ block

    # Normalise the final tensor
    norm = np.sqrt(sum(
        np.linalg.norm(block)**2
        for block in mps.tensors[-1].values()
    ))

    if norm == 0:
        raise ValueError("Cannot normalise a zero MPS")

    for key in mps.tensors[-1]:

        mps.tensors[-1][key] /= norm

    return mps