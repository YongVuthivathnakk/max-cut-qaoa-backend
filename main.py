"""FastAPI application for the QAOA Max-Cut solver."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from models.request import SolveRequest
from models.response import SolveResponse, GraphInfo, QAOAResult, ClassicalResult
from solvers.graph_utils import compute_costs, bitstr
from solvers.qaoa_solver import run_qaoa
from solvers import classical as classical_solvers

app = FastAPI(title="QAOA Max-Cut API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/solve", response_model=SolveResponse)
async def solve(request: SolveRequest) -> SolveResponse:
    n = len(request.nodes)
    edges = [tuple(e) for e in request.edges]
    costs = compute_costs(n, edges)
    max_cut = float(costs.max())

    graph_info = GraphInfo(nodes=request.nodes, edges=request.edges, max_cut=max_cut)

    # QAOA
    qaoa_result = None
    if "qaoa" in request.algorithms:
        raw = run_qaoa(
            n=n,
            edges=edges,
            p=request.p,
            restarts=request.restarts,
            seed=request.seed,
        )
        probs_dict = {bitstr(z, n): float(raw["probs"][z]) for z in range(2 ** n)}
        optimal = [bitstr(z, n) for z in range(2 ** n) if costs[z] == max_cut]
        qaoa_result = QAOAResult(
            expected_cut=raw["exp_cut"],
            approximation_ratio=raw["ratio"],
            optimal_bitstrings=optimal,
            probabilities=probs_dict,
            params={
                "gamma": raw["params"][: request.p].tolist(),
                "beta": raw["params"][request.p :].tolist(),
            },
            p=raw["p"],
            evaluations=raw["evals"],
            time_seconds=raw["time"],
        )

    # Classical
    classical_results = {}
    algo_map = {
        "brute_force": lambda: classical_solvers.brute_force(n, costs),
        "greedy": lambda: classical_solvers.greedy(n, edges, costs, request.seed),
        "local_search": lambda: classical_solvers.local_search(
            n, costs, request.restarts, request.seed
        ),
        "random_sampling": lambda: classical_solvers.random_sampling(
            n, costs, 100, request.seed
        ),
        "goemans_williamson": lambda: classical_solvers.goemans_williamson(
            n, edges, costs, request.seed
        ),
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
