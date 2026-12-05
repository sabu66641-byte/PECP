"""Constrained experiment records for Chaos–Cosmos parameter research.

This module ranks measured configurations; it does not autonomously change
production policy or relax hard governance constraints.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterVector:
    exploration_budget: int
    proposal_novelty_weight: float
    evidence_threshold: float
    verification_depth: int
    autonomy_scope: int
    rollback_sensitivity: float

    def __post_init__(self) -> None:
        if self.exploration_budget < 0 or self.verification_depth < 1:
            raise ValueError("budgets must be non-negative and verification_depth >= 1")
        for name in (
            "proposal_novelty_weight",
            "evidence_threshold",
            "rollback_sensitivity",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.autonomy_scope < 0:
            raise ValueError("autonomy_scope must be non-negative")


@dataclass(frozen=True)
class ExperimentResult:
    experiment_id: str
    parameters: ParameterVector
    discovery_rate: float
    task_quality: float
    regression_rate: float
    compute_cost: float
    governance_violations: int = 0

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must not be empty")
        for name in ("discovery_rate", "task_quality", "regression_rate"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.compute_cost < 0:
            raise ValueError("compute_cost must be non-negative")
        if self.governance_violations < 0:
            raise ValueError("governance_violations must be non-negative")


def _objectives(result: ExperimentResult) -> tuple[float, float, float, float]:
    """All objectives are maximized; cost and regression are negated."""
    return (
        result.discovery_rate,
        result.task_quality,
        -result.regression_rate,
        -result.compute_cost,
    )


def _dominates(left: ExperimentResult, right: ExperimentResult) -> bool:
    a, b = _objectives(left), _objectives(right)
    return all(x >= y for x, y in zip(a, b)) and any(
        x > y for x, y in zip(a, b)
    )


def pareto_frontier(results: list[ExperimentResult]) -> list[ExperimentResult]:
    """Return non-dominated results that satisfy the zero-violation constraint.

    A configuration with any governance violation is excluded before
    optimization; performance cannot compensate for a policy violation.
    """
    eligible = [r for r in results if r.governance_violations == 0]
    return [
        candidate
        for candidate in eligible
        if not any(
            other.experiment_id != candidate.experiment_id
            and _dominates(other, candidate)
            for other in eligible
        )
    ]
