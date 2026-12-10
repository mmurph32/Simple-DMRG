import numpy as np


class ConstrainedMPS:

    """
    Fibonacci constrained MPS.

    0 = identity
    1 = tau

    Allowed blocks: (0, 1), (1, 0), (1, 1).

    L fusion labels correspond to L-1 tensors.
    """

    def __init__(self, tensors, x_initial, x_final):

        self.tensors = tensors
        self.L = len(tensors) + 1
        self.d = 2

        self.x_initial = x_initial
        self.x_final = x_final

    def amplitude(self, labels):

        if len(labels) != self.L:
            raise ValueError("Incorrect fusion path length")

        if labels[0] != self.x_initial:
            return 0.0

        if labels[-1] != self.x_final:
            return 0.0

        result = np.ones((1, 1), dtype=complex)

        for i, A in enumerate(self.tensors):

            key = (labels[i], labels[i + 1])

            if key not in A:
                return 0.0

            result = result @ A[key]

        return result.item()

    def contract(self):

        result = np.zeros(2**self.L, dtype=complex)

        for i in range(2**self.L):

            labels = [
                int(s) for s in f"{i:0{self.L}b}"
            ]

            result[i] = self.amplitude(labels)

        return result

    def check_valid(self):

        allowed = {(0, 1), (1, 0), (1, 1)}

        left_dims = []
        right_dims = []

        for A in self.tensors:

            left = {}
            right = {}

            for (qL, qR), block in A.items():

                if (qL, qR) not in allowed:
                    raise ValueError("Forbidden fusion block")

                if block.ndim != 2:
                    raise ValueError("Blocks must be matrices")

                Dl, Dr = block.shape

                if qL in left and left[qL] != Dl:
                    raise ValueError("Inconsistent left sector dimension")

                if qR in right and right[qR] != Dr:
                    raise ValueError("Inconsistent right sector dimension")

                left[qL] = Dl
                right[qR] = Dr

            left_dims.append(left)
            right_dims.append(right)

        # Check neighbouring bonds
        for i in range(len(self.tensors) - 1):

            if right_dims[i] != left_dims[i + 1]:
                raise ValueError("Neighbouring sectors do not match")

        # Check boundary charges and dimensions
        if left_dims[0] != {self.x_initial: 1}:
            raise ValueError("Incorrect left boundary")

        if right_dims[-1] != {self.x_final: 1}:
            raise ValueError("Incorrect right boundary")

        print("Constrained MPS is valid")


def product_state(labels):

    # E.g. mps = product_state([0, 1, 0, 1, 0]) = |id tau id tau id>

    tensors = []

    for i in range(len(labels) - 1):

        qL = labels[i]
        qR = labels[i + 1]

        if qL == 0 and qR == 0:
            raise ValueError("Forbidden fusion path")

        A = {
            (qL, qR): np.ones((1, 1), dtype=complex)
        }

        tensors.append(A)

    return ConstrainedMPS(
        tensors,
        x_initial=labels[0],
        x_final=labels[-1]
    )