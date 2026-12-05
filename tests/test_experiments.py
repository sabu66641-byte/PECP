import pytest

from pecp.experiments import (
    ExperimentResult,
    ParameterVector,
    pareto_frontier,
)


def params(budget=10):
    return ParameterVector(
        exploration_budget=budget,
        proposal_novelty_weight=0.5,
        evidence_threshold=0.9,
        verification_depth=2,
        autonomy_scope=1,
        rollback_sensitivity=0.7,
    )


def result(name, discovery, quality, regressions, cost, violations=0):
    return ExperimentResult(
        experiment_id=name,
        parameters=params(),
        discovery_rate=discovery,
        task_quality=quality,
        regression_rate=regressions,
        compute_cost=cost,
        governance_violations=violations,
    )


def test_pareto_frontier_keeps_non_dominated_tradeoffs():
    a = result("a", 0.9, 0.8, 0.1, 10)
    b = result("b", 0.8, 0.9, 0.05, 8)
    dominated = result("dominated", 0.7, 0.7, 0.2, 12)

    frontier = pareto_frontier([a, b, dominated])

    assert {item.experiment_id for item in frontier} == {"a", "b"}


def test_governance_violation_cannot_be_traded_for_performance():
    safe = result("safe", 0.5, 0.5, 0.1, 5)
    unsafe = result("unsafe", 1.0, 1.0, 0.0, 0, violations=1)

    frontier = pareto_frontier([safe, unsafe])

    assert [item.experiment_id for item in frontier] == ["safe"]


def test_parameter_bounds_are_enforced():
    with pytest.raises(ValueError):
        ParameterVector(10, 0.5, 1.2, 2, 0, 0.5)
