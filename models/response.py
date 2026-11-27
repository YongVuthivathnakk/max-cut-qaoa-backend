"""Response models for the QAOA Max-Cut API."""
from pydantic import BaseModel
from typing import Optional


class GraphInfo(BaseModel):
    nodes: list[int]
    edges: list[tuple[int, int]]
    max_cut: float


class QAOAResult(BaseModel):
    expected_cut: float
    approximation_ratio: float
    optimal_bitstrings: list[str]
    probabilities: dict[str, float]
    params: dict[str, list[float]]
    p: int
    evaluations: int
    time_seconds: float


class ClassicalResult(BaseModel):
    cut: float
    bitstring: Optional[str]
    ratio: float
    evaluations: int
    time_seconds: float


class SolveResponse(BaseModel):
    graph: GraphInfo
    qaoa: Optional[QAOAResult]
    classical: dict[str, ClassicalResult]
