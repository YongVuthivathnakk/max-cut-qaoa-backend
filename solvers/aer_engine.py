"""Qiskit Aer noise simulator for the noisy QAOA run.

The circuit is a Qiskit QuantumCircuit (H, RZZ, RX) simulated by AerSimulator's density-matrix method with an
Aer NoiseModel equal to the numpy engine's model:
  - depolarizing_error(p1, 1) after every H and RX
  - depolarizing_error(p2, 2) after every RZZ
  - readout error with P(read 1|0) = r01 and P(read 0|1) = r10
Aer's depolarizing_error(l) is rho -> (1-l) rho + l I/2^k, the same definition as solvers/noise_model.py.

Exact probabilities come from save_probabilities. Aer applies ReadoutError only to `measure`, so readout is
modelled as the equivalent channel on a labelled identity gate placed just before the probabilities are saved.
For ZNE, every gate G is folded into G (G^dag G)^((s-1)/2); circuits run without transpiling, so Aer keeps
every folded gate and applies the noise after each one.
"""
from functools import lru_cache

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Kraus
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, QuantumError, depolarizing_error

_SIM = AerSimulator(method="density_matrix")
_READOUT_GATE = UnitaryGate(np.eye(2), label="readout")


@lru_cache(maxsize=64)
def noise_model(p1: float, p2: float, r01: float, r10: float) -> NoiseModel:
    nm = NoiseModel(basis_gates=["h", "rx", "rzz", "unitary"])
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["h", "rx"])
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["rzz"])
    if r01 > 0 or r10 > 0:
        flip = QuantumError(Kraus([
            np.array([[np.sqrt(1 - r01), 0], [0, 0]]),
            np.array([[0, 0], [np.sqrt(r01), 0]]),
            np.array([[0, 0], [0, np.sqrt(1 - r10)]]),
            np.array([[0, np.sqrt(r10)], [0, 0]]),
        ]))
        nm.add_all_qubit_quantum_error(flip, ["readout"])
    return nm


def build_circuit(params, p: int, n: int, edges: list, scale: int = 1, readout: bool = False) -> QuantumCircuit:
    gammas, betas = params[:p], params[p:]
    qc = QuantumCircuit(n)

    def folded(add, inverse):
        for m in range(scale):
            (add if m % 2 == 0 else inverse)()

    for q in range(n):
        folded(lambda: qc.h(q), lambda: qc.h(q))
    for g, b in zip(gammas, betas):
        for i, j in edges:
            folded(lambda: qc.rzz(-float(g), i, j), lambda: qc.rzz(float(g), i, j))
        for q in range(n):
            folded(lambda: qc.rx(2 * float(b), q), lambda: qc.rx(-2 * float(b), q))
    if readout:
        for q in range(n):
            qc.append(_READOUT_GATE, [q])
    qc.save_probabilities()
    return qc


def measured_probs(params, p, n, edges, p1, p2, r01, r10, scale=1) -> np.ndarray:
    """Noisy circuit + readout error on Aer; exact measurement probabilities (bit i = node i)."""
    readout = r01 > 0 or r10 > 0
    qc = build_circuit(params, p, n, edges, scale, readout)
    nm = noise_model(float(p1), float(p2), float(r01), float(r10))
    result = _SIM.run(qc, noise_model=nm, shots=1).result()
    return np.clip(np.asarray(result.data(0)["probabilities"], dtype=float), 0, None)
