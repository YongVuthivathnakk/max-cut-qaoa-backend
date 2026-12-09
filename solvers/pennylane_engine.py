"""PennyLane circuit simulator for the ideal (noise-free) QAOA run.

Same circuit as the numpy engine: H on every qubit, then p x [IsingZZ(-gamma) per edge, RX(2 beta) per qubit].
IsingZZ(-gamma) = exp(-i gamma (1 - ZZ)/2) up to a global phase, i.e. the cost layer e^{-i gamma C}.

Bit order: PennyLane puts the first device wire in the most significant bit. The device's wires are listed
as [n-1, ..., 0], so node i lands on bit i of the basis index, matching the rest of the backend.
"""
from functools import lru_cache

import numpy as np
import pennylane as qml

DEVICE = "lightning.qubit"  # PennyLane's compiled C++ statevector simulator


@lru_cache(maxsize=32)
def _qnode(n: int, edges: tuple, p: int):
    dev = qml.device(DEVICE, wires=list(range(n - 1, -1, -1)))

    # diff_method=None: COBYLA is gradient-free, so skip PennyLane's gradient bookkeeping (~25% faster per call)
    @qml.qnode(dev, diff_method=None)
    def circuit(gammas, betas):
        for q in range(n):
            qml.Hadamard(wires=q)
        for layer in range(p):
            for i, j in edges:
                qml.IsingZZ(-gammas[layer], wires=[i, j])
            for q in range(n):
                qml.RX(2 * betas[layer], wires=q)
        return qml.state()

    return circuit


def qaoa_state(params, p: int, n: int, edges: list) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    circuit = _qnode(n, tuple(tuple(e) for e in edges), p)
    return np.asarray(circuit(params[:p], params[p:]), dtype=complex)
