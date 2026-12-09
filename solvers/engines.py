"""Simulator choice. All options run the same circuit and noise model; only the simulator differs.

Circuit simulator (ideal, noise-free run):
  numpy      hand-written statevector code (the notebook's math, the default)
  pennylane  PennyLane QNode on the lightning.qubit device
Noise simulator (noisy run, ZNE folding, readout error):
  numpy      hand-written density-matrix code (the default)
  qiskit_aer Qiskit circuit on AerSimulator(method="density_matrix") with an Aer NoiseModel

The optimizer (COBYLA), finite-shot sampling, readout mitigation and ZNE fitting are shared.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from solvers.noise_model import sample_counts


@dataclass(frozen=True)
class Engine:
    simulator: str
    noise_simulator: str
    ideal_state: Callable     # (params, p, n, edges, costs) -> statevector
    measured_probs: Callable  # (params, p, n, edges, p1, p2, r01, r10, scale=1) -> probabilities
    sample_counts: Callable = sample_counts  # (probs, shots, seed) -> counts per basis state

    def ideal_probs(self, params, p, n, edges, costs) -> np.ndarray:
        return np.abs(self.ideal_state(params, p, n, edges, costs)) ** 2


def _ideal(name: str) -> Callable:
    if name == "pennylane":
        from solvers import pennylane_engine as pl
        return lambda x, p, n, edges, costs: pl.qaoa_state(x, p, n, edges)
    from solvers.qaoa_solver import qaoa_state
    return lambda x, p, n, edges, costs: qaoa_state(x, p, costs)


def _noisy(name: str) -> Callable:
    if name == "qiskit_aer":
        from solvers import aer_engine
        return aer_engine.measured_probs
    from solvers.qaoa_density import measured_probs
    return measured_probs


_CACHE: dict[tuple[str, str], Engine] = {}


def get_engine(simulator: str = "numpy", noise_simulator: str = "numpy") -> Engine:
    key = (simulator, noise_simulator)
    if key not in _CACHE:
        _CACHE[key] = Engine(simulator, noise_simulator, _ideal(simulator), _noisy(noise_simulator))
    return _CACHE[key]


def warm_up() -> None:
    """Import PennyLane and Qiskit Aer on the main thread at startup.

    Qiskit's Rust extension crashed (mimalloc segfault) when first imported inside a server worker thread.
    """
    get_engine("pennylane", "qiskit_aer")
