# max-cut-qaoa-backend

FastAPI service that solves Max-Cut with QAOA (ideal statevector, or a toy noise model simulated as a density
matrix) and with Goemans-Williamson and other classical solvers. Pure NumPy/SciPy, no quantum SDK.

## Run

```bash
../.venv/bin/uvicorn main:app --reload --port 8000   # from max-cut-backend/
```

Swagger UI at http://localhost:8000/docs. CORS allows only `http://localhost:3000`.

## Endpoints

- `GET /api/health` → `{"status": "ok"}`
- `POST /api/solve` → QAOA plus the requested classical algorithms. Add `noise` (and optionally `mitigation`,
  `objective`) to get a `qaoa.noise` block with ideal, noisy and mitigated results for the same angles.
- `POST /api/noise-sweep` → approximation ratio against depth `p` or 2-qubit error `p2` (n ≤ 6).

The full contract, limits and validation rules are in `../CLAUDE.md`.

## Noise model (toy)

1-qubit depolarizing after every H and RX, 2-qubit depolarizing after every RZZ, readout bit flips, optional
finite shots. Limits with noise: n ≤ 8, p ≤ 3, restarts ≤ 10. Mitigation: readout-matrix inversion and zero-noise
extrapolation by local gate folding (1×/3×/5×). The optimizer is COBYLA; the objective is the mean cut or CVaR.

## Layout

```
main.py                 endpoints
models/                 Pydantic request/response models (the API contract)
solvers/qaoa_solver.py  ideal QAOA (math from maxcut_qaoa_k4.ipynb, unchanged)
solvers/classical.py    goemans_williamson, greedy, local_search, random_sampling
solvers/noise_model.py  density-matrix gates and channels
solvers/qaoa_density.py noisy QAOA circuit, gate folding, CVaR
solvers/mitigation.py   readout mitigation, ZNE
solvers/engines.py      simulator choice: circuit (numpy | pennylane) x noise (numpy | qiskit_aer)
solvers/pennylane_engine.py  ideal circuit on PennyLane lightning.qubit
solvers/aer_engine.py   noisy circuit on Qiskit AerSimulator (density matrix + NoiseModel)
```

## Tests

From the parent `Project/` folder: `.venv/bin/pytest tests/ -v` (needs `pytest` and `httpx`, both in the shared
`.venv`).
