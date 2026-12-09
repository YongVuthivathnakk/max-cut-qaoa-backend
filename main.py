"""FastAPI application for the QAOA Max-Cut solver."""
import os

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models.request import SolveRequest, NoiseSweepRequest, NoiseConfig, MitigationConfig, ObjectiveConfig
from models.response import (
    SolveResponse, SweepResponse, SweepPoint,
    GraphInfo, QAOAResult, ClassicalResult,
    NoiseResult, NoisePoint, MitigatedPoint, ZneDetail, GateCount, CvarResult,
)
from solvers.graph_utils import compute_costs, bitstr
from solvers.qaoa_solver import run_qaoa
from solvers.qaoa_density import run_qaoa_noisy, cvar
from solvers.mitigation import readout_mitigate, run_zne
from solvers import classical as classical_solvers
from solvers.engines import get_engine, warm_up
from limits import solve_slot

app = FastAPI(title="QAOA Max-Cut API", version="2.0.0")
warm_up()  # import PennyLane / Qiskit Aer on the main thread, not inside a request

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


# exclude_unset keeps the noiseless response identical to v1 (no "noise" key on qaoa)
@app.post("/api/solve", response_model=SolveResponse, response_model_exclude_unset=True)
def solve(request: SolveRequest) -> SolveResponse:
    with solve_slot() as deadline:
        return _solve(request, deadline)


def _solve(request: SolveRequest, deadline) -> SolveResponse:
    n = len(request.nodes)
    edges = [tuple(e) for e in request.edges]
    costs = compute_costs(n, edges)
    max_cut = float(costs.max())
    engine = get_engine(request.simulator, request.noise.simulator if request.noise else "numpy")

    graph_info = GraphInfo(nodes=request.nodes, edges=request.edges, max_cut=max_cut)

    qaoa_result = None
    if "qaoa" in request.algorithms:
        raw = run_qaoa(n=n, edges=edges, p=request.p, restarts=request.restarts, seed=request.seed, deadline=deadline,
                       engine=None if request.simulator == "numpy" else engine)
        fields = dict(
            expected_cut=raw["exp_cut"],
            approximation_ratio=raw["ratio"],
            optimal_bitstrings=[bitstr(z, n) for z in range(2 ** n) if costs[z] == max_cut],
            probabilities={bitstr(z, n): float(raw["probs"][z]) for z in range(2 ** n)},
            params={"gamma": raw["params"][:request.p].tolist(), "beta": raw["params"][request.p:].tolist()},
            p=raw["p"],
            evaluations=raw["evals"],
            time_seconds=raw["time"],
        )
        if request.noise is not None:
            fields["noise"] = _noise_result(
                n, edges, costs, request.p, request.restarts, request.seed,
                request.noise, request.mitigation, request.objective, deadline, engine,
            )
        qaoa_result = QAOAResult(**fields)

    classical_results = {}
    algo_map = {
        "greedy": lambda: classical_solvers.greedy(n, edges, costs, request.seed),
        "local_search": lambda: classical_solvers.local_search(n, costs, request.restarts, request.seed),
        "random_sampling": lambda: classical_solvers.random_sampling(n, costs, 100, request.seed),
        "goemans_williamson": lambda: classical_solvers.goemans_williamson(n, edges, costs, request.seed),
    }
    for algo in request.algorithms:
        if algo == "qaoa" or algo not in algo_map:
            continue
        raw = algo_map[algo]()
        classical_results[algo] = ClassicalResult(
            cut=float(raw["cut"]),
            bitstring=bitstr(raw["z"], n) if "z" in raw else None,
            ratio=float(raw["cut"]) / max_cut if max_cut > 0 else 0.0,
            evaluations=int(raw["evals"]),
            time_seconds=float(raw.get("time", 0.0)),
        )

    return SolveResponse(graph=graph_info, qaoa=qaoa_result, classical=classical_results)


# ── Noise helpers ─────────────────────────────────────────────────────────────

def _optimize_noisy(n, edges, costs, p, restarts, seed, nc: NoiseConfig, oc: ObjectiveConfig | None,
                    p2=None, warm_start=None, deadline=None, engine=None):
    r01, r10 = nc.flip_probs
    return run_qaoa_noisy(
        n=n, edges=edges, costs=costs, p=p, restarts=restarts, seed=seed,
        p1=nc.p1, p2=nc.p2 if p2 is None else p2, r01=r01, r10=r10,
        shots=nc.shots, train_on=nc.train_on, shot_noise_in_optimizer=nc.shot_noise_in_optimizer,
        objective=oc.type if oc else "mean", alpha=oc.alpha if oc else 1.0,
        warm_start=warm_start, deadline=deadline, engine=engine,
    )


def _evaluate(params, n, edges, costs, p, nc: NoiseConfig, mc: MitigationConfig | None, p2=None, deadline=None,
              engine=None) -> dict:
    """Evaluate the same final angles ideal, noisy and mitigated. Values are expected cuts."""
    r01, r10 = nc.flip_probs
    p2 = nc.p2 if p2 is None else p2
    engine = engine or get_engine("numpy")
    ideal = engine.ideal_probs(params, p, n, edges, costs)
    noisy = engine.measured_probs(params, p, n, edges, nc.p1, p2, r01, r10)
    out = {"ideal": ideal, "noisy": noisy}
    if mc is not None and mc.readout:
        out["readout"] = readout_mitigate(noisy, r01, r10, n)
    if mc is not None and mc.zne:
        out["zne"] = run_zne(params, p, n, edges, costs, nc.p1, p2, r01, r10, mc.zne_factors, mc.zne_method,
                             deadline=deadline, engine=engine)
        if mc.readout:
            out["readout+zne"] = run_zne(params, p, n, edges, costs, nc.p1, p2, r01, r10,
                                         mc.zne_factors, mc.zne_method, readout_fix=True, deadline=deadline,
                                         engine=engine)
    return out


def _noise_result(n, edges, costs, p, restarts, seed, nc, mc, oc, deadline=None, engine=None) -> NoiseResult:
    max_cut = float(costs.max())
    optimal = costs == max_cut
    ratio = lambda v: v / max_cut if max_cut > 0 else 0.0
    as_dict = lambda probs: {bitstr(z, n): float(probs[z]) for z in range(2 ** n)}

    engine = engine or get_engine("numpy")
    params = _optimize_noisy(n, edges, costs, p, restarts, seed, nc, oc, deadline=deadline, engine=engine)["params"]
    ev = _evaluate(params, n, edges, costs, p, nc, mc, deadline=deadline, engine=engine)

    def point(probs, sampled=False) -> NoisePoint:
        best_of_shots, most_frequent = None, int(np.argmax(probs))
        if sampled and nc.shots:
            counts = engine.sample_counts(probs, nc.shots, seed)
            best_of_shots = float(costs[counts > 0].max())
            most_frequent = int(np.argmax(counts))
        exp = float(probs @ costs)
        return NoisePoint(
            expected_cut=exp, approximation_ratio=ratio(exp), p_optimal=float(probs[optimal].sum()),
            probabilities=as_dict(probs), most_frequent_bitstring=bitstr(most_frequent, n),
            best_of_shots=best_of_shots,
        )

    mitigated: list[MitigatedPoint] = []
    if "readout" in ev:
        probs = ev["readout"]
        exp = float(probs @ costs)
        mitigated.append(MitigatedPoint(
            name="readout", expected_cut=exp, approximation_ratio=ratio(exp),
            p_optimal=float(probs[optimal].sum()), probabilities=as_dict(probs), zne=None,
        ))
    for name, base in (("zne", ev["noisy"]), ("readout+zne", ev.get("readout"))):
        if name not in ev:
            continue
        z = ev[name]
        mitigated.append(MitigatedPoint(
            name=name, expected_cut=z["extrapolated"], approximation_ratio=ratio(z["extrapolated"]),
            p_optimal=None, probabilities=as_dict(base),
            zne=ZneDetail(factors=z["factors"], values=z["values"], method=z["method"], fit=z["fit"]),
        ))

    cvar_result = None
    if oc is not None and oc.type == "cvar":
        cvar_result = CvarResult(alpha=oc.alpha, value=cvar(ev["noisy"], costs, oc.alpha))

    n_edges = len(edges)
    return NoiseResult(
        # re-validate from a full dump so defaults count as set and survive exclude_unset
        model=NoiseConfig.model_validate(nc.model_dump()),
        random_guess_ratio=ratio(n_edges / 2),
        gate_counts=GateCount(h=n, rx=n * p, rzz=n_edges * p, cnot_equivalent=2 * n_edges * p),
        ideal=point(ev["ideal"]),
        noisy=point(ev["noisy"], sampled=True),
        mitigated=mitigated,
        cvar=cvar_result,
    )


# ── /api/noise-sweep ──────────────────────────────────────────────────────────

@app.post("/api/noise-sweep", response_model=SweepResponse)
def noise_sweep(request: NoiseSweepRequest) -> SweepResponse:
    with solve_slot() as deadline:
        return _noise_sweep(request, deadline)


def _noise_sweep(request: NoiseSweepRequest, deadline) -> SweepResponse:
    n = len(request.nodes)
    edges = [tuple(e) for e in request.edges]
    costs = compute_costs(n, edges)
    max_cut = float(costs.max())
    nc, mc, oc = request.noise, request.mitigation, request.objective
    ratio = lambda v: v / max_cut if max_cut > 0 else 0.0
    engine = get_engine(request.simulator, nc.simulator)

    points: list[SweepPoint] = []
    prev_params, prev_p = None, None
    for x in sorted(request.sweep.values):
        if request.sweep.kind == "p":
            p, p2 = int(x), nc.p2
            warm = prev_params if prev_p is not None and prev_p < p else None
        else:
            p, p2, warm = 1, float(x), None
        params = _optimize_noisy(n, edges, costs, p, request.restarts, request.seed, nc, oc,
                                 p2=p2, warm_start=warm, deadline=deadline, engine=engine)["params"]
        prev_params, prev_p = params, p
        ev = _evaluate(params, n, edges, costs, p, nc, mc, p2=p2, deadline=deadline, engine=engine)
        points.append(SweepPoint(
            x=float(x),
            ideal=ratio(float(ev["ideal"] @ costs)),
            noisy=ratio(float(ev["noisy"] @ costs)),
            readout=ratio(float(ev["readout"] @ costs)) if "readout" in ev else None,
            zne=ratio(ev["zne"]["extrapolated"]) if "zne" in ev else None,
            readout_zne=ratio(ev["readout+zne"]["extrapolated"]) if "readout+zne" in ev else None,
        ))

    return SweepResponse(random_guess_ratio=ratio(len(edges) / 2), points=points)
