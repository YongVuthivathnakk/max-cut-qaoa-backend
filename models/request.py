"""Request models for the QAOA Max-Cut API."""
from pydantic import BaseModel, Field, model_validator

VALID_ALGORITHMS = {
    "qaoa",
    "brute_force",
    "greedy",
    "local_search",
    "random_sampling",
    "goemans_williamson",
}


class SolveRequest(BaseModel):
    nodes: list[int] = Field(..., min_length=2, max_length=20)
    edges: list[tuple[int, int]] = Field(..., min_length=1)
    p: int = Field(default=1, ge=1, le=5)
    restarts: int = Field(default=10, ge=1, le=100)
    seed: int = Field(default=42, ge=0)
    algorithms: list[str] = Field(
        default=["qaoa", "brute_force", "greedy", "local_search"]
    )

    @model_validator(mode="after")
    def validate_algorithms(self) -> "SolveRequest":
        invalid = set(self.algorithms) - VALID_ALGORITHMS
        if invalid:
            raise ValueError(f"Unknown algorithms: {invalid}")
        return self
