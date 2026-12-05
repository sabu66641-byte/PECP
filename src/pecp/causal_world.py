"""Interventional causal/world models with explicit identification limits.

This module implements small linear structural causal models. A causal coefficient
is emitted only when the declared graph has enough randomized intervention
observations for every parent. Observational fit alone is never called causal.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence
from pathlib import Path


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class CausalObservation:
    observation_id: str
    values: Mapping[str, float]
    interventions: Mapping[str, float]
    source_ref: str
    environment_id: str
    randomized: bool = False

    def __post_init__(self) -> None:
        for name in ("observation_id", "source_ref", "environment_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        if not isinstance(self.values, Mapping) or not self.values:
            raise ValueError("values must be a non-empty mapping")
        if not isinstance(self.interventions, Mapping):
            raise ValueError("interventions must be a mapping")
        for name, value in self.values.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("variable names must be non-empty strings")
            _finite(value, f"value[{name}]")
        for name, value in self.interventions.items():
            if name not in self.values:
                raise ValueError("intervened variable must be present in values")
            if float(self.values[name]) != _finite(value, f"intervention[{name}]"):
                raise ValueError("intervention value must match the observed variable value")
        if type(self.randomized) is not bool:
            raise ValueError("randomized must be a boolean")


@dataclass(frozen=True)
class StructuralEquation:
    target: str
    parents: tuple[str, ...]
    intercept: float
    coefficients: Mapping[str, float]
    rmse: float
    r_squared: float
    sample_count: int
    intervention_counts: Mapping[str, int]
    identification: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "coefficients": dict(self.coefficients),
            "intervention_counts": dict(self.intervention_counts),
        }


@dataclass(frozen=True)
class CausalEffect:
    cause: str
    target: str
    baseline: float
    counterfactual: float
    effect: float
    evidence_class: str
    assumptions: tuple[str, ...]


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(vector)
    augmented = [list(matrix[i]) + [vector[i]] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("causal regression is singular; collect more varied interventions")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        for j in range(column, n + 1):
            augmented[column][j] /= scale
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            for j in range(column, n + 1):
                augmented[row][j] -= factor * augmented[column][j]
    return [augmented[i][n] for i in range(n)]


class CausalWorldModel:
    """Learn and query an explicitly declared linear SCM from intervention data."""

    def __init__(
        self,
        parent_graph: Mapping[str, Sequence[str]],
        *,
        minimum_interventions_per_parent: int = 3,
        ridge: float = 1e-8,
    ) -> None:
        if not isinstance(parent_graph, Mapping) or not parent_graph:
            raise ValueError("parent_graph must be a non-empty mapping")
        self.parent_graph = {str(node): tuple(parents) for node, parents in parent_graph.items()}
        nodes = set(self.parent_graph)
        if any(not node.strip() for node in nodes):
            raise ValueError("node names must be non-empty")
        if any(parent not in nodes for parents in self.parent_graph.values() for parent in parents):
            raise ValueError("every parent must be declared as a graph node")
        if any(node in parents for node, parents in self.parent_graph.items()):
            raise ValueError("self-causation is not permitted")
        for node, parents in self.parent_graph.items():
            if len(parents) != len(set(parents)):
                raise ValueError(f"duplicate parent for {node}")
        if isinstance(minimum_interventions_per_parent, bool) or not isinstance(minimum_interventions_per_parent, int) or minimum_interventions_per_parent < 2:
            raise ValueError("minimum_interventions_per_parent must be at least 2")
        if isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and non-negative")
        self.minimum_interventions_per_parent = minimum_interventions_per_parent
        self.ridge = float(ridge)
        self.observations: list[CausalObservation] = []
        self.equations: dict[str, StructuralEquation] = {}
        self.topological_order = self._topological_sort()

    def _topological_sort(self) -> tuple[str, ...]:
        visiting: set[str] = set()
        visited: set[str] = set()
        order: list[str] = []
        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("causal graph must be acyclic")
            if node in visited:
                return
            visiting.add(node)
            for parent in self.parent_graph[node]:
                visit(parent)
            visiting.remove(node)
            visited.add(node)
            order.append(node)
        for node in self.parent_graph:
            visit(node)
        return tuple(order)

    def add_observation(self, observation: CausalObservation) -> None:
        if not isinstance(observation, CausalObservation):
            raise ValueError("observation must be a CausalObservation")
        if set(observation.values) != set(self.parent_graph):
            raise ValueError("each observation must include every graph variable")
        if not set(observation.interventions).issubset(self.parent_graph):
            raise ValueError("intervention references an unknown graph variable")
        old = next((x for x in self.observations if x.observation_id == observation.observation_id), None)
        if old is not None:
            if old != observation:
                raise ValueError("observation_id already exists with different content")
            return
        self.observations.append(observation)

    def fit(self, *, targets: Sequence[str] | None = None) -> dict[str, StructuralEquation]:
        selected = tuple(targets) if targets is not None else tuple(self.parent_graph)
        if any(target not in self.parent_graph for target in selected):
            raise ValueError("unknown target variable")
        fitted: dict[str, StructuralEquation] = {}
        for target in selected:
            parents = self.parent_graph[target]
            if not parents:
                continue
            rows = [
                item for item in self.observations
                if item.randomized and any(parent in item.interventions for parent in parents)
            ]
            counts = {
                parent: sum(parent in item.interventions for item in rows)
                for parent in parents
            }
            if any(count < self.minimum_interventions_per_parent for count in counts.values()):
                raise ValueError(
                    f"insufficient randomized interventions for {target}: {counts}"
                )
            if len(rows) <= len(parents) + 1:
                raise ValueError(f"insufficient intervention samples to fit {target}")
            x_rows = [[1.0] + [item.values[parent] for parent in parents] for item in rows]
            y = [item.values[target] for item in rows]
            width = len(parents) + 1
            xtx = [[sum(row[i] * row[j] for row in x_rows) for j in range(width)] for i in range(width)]
            for index in range(1, width):
                xtx[index][index] += self.ridge
            xty = [sum(row[i] * outcome for row, outcome in zip(x_rows, y)) for i in range(width)]
            coefficients = _solve(xtx, xty)
            predictions = [sum(a * b for a, b in zip(row, coefficients)) for row in x_rows]
            residuals = [actual - predicted for actual, predicted in zip(y, predictions)]
            mse = sum(error * error for error in residuals) / len(residuals)
            mean = sum(y) / len(y)
            total = sum((actual - mean) ** 2 for actual in y)
            r2 = 1.0 - sum(error * error for error in residuals) / total if total > 1e-12 else 0.0
            fitted[target] = StructuralEquation(
                target=target,
                parents=parents,
                intercept=coefficients[0],
                coefficients={parent: coefficients[i + 1] for i, parent in enumerate(parents)},
                rmse=math.sqrt(mse),
                r_squared=r2,
                sample_count=len(rows),
                intervention_counts=counts,
                identification="randomized_interventional_regression_under_declared_dag",
            )
        self.equations.update(fitted)
        return fitted

    def predict(
        self,
        inputs: Mapping[str, float],
        *,
        interventions: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        state = {name: _finite(value, f"input[{name}]") for name, value in inputs.items()}
        interventions = dict(interventions or {})
        if any(name not in self.parent_graph for name in interventions):
            raise ValueError("unknown intervention variable")
        for name, value in interventions.items():
            state[name] = _finite(value, f"intervention[{name}]")
        for node in self.topological_order:
            if node in interventions:
                continue
            equation = self.equations.get(node)
            if equation is None:
                if node not in state:
                    raise ValueError(f"missing exogenous value for {node}")
                continue
            state[node] = equation.intercept + sum(
                equation.coefficients[parent] * state[parent]
                for parent in equation.parents
            )
        return state

    def counterfactual(
        self,
        inputs: Mapping[str, float],
        *,
        cause: str,
        value: float,
        target: str,
    ) -> CausalEffect:
        if cause not in self.parent_graph or target not in self.equations:
            raise ValueError("cause or target has no fitted structural equation")
        equation = self.equations[target]
        if cause not in equation.parents:
            raise ValueError("counterfactual cause must be a direct parent of target")
        baseline = self.predict(inputs)[target]
        alternative = self.predict(inputs, interventions={cause: value})[target]
        return CausalEffect(
            cause=cause, target=target, baseline=baseline, counterfactual=alternative,
            effect=alternative - baseline,
            evidence_class="interventional_model_based_counterfactual",
            assumptions=(
                "The declared parent graph is correctly specified.",
                "Interventions were randomized and consistently recorded.",
                "The fitted linear structural equation is adequate in the tested range.",
                "Unmeasured confounding and distribution shift may invalidate transport.",
            ),
        )

    def evaluate(self, observations: Sequence[CausalObservation], *, target: str) -> dict[str, float]:
        if target not in self.equations or not observations:
            raise ValueError("a fitted target and holdout observations are required")
        errors: list[float] = []
        for item in observations:
            prediction = self.predict({k: v for k, v in item.values.items() if k not in self.equations})[target]
            errors.append(item.values[target] - prediction)
        mse = sum(error * error for error in errors) / len(errors)
        mean = sum(item.values[target] for item in observations) / len(observations)
        total = sum((item.values[target] - mean) ** 2 for item in observations)
        return {"sample_count": len(errors), "rmse": math.sqrt(mse),
                "r_squared": 1.0 - sum(x*x for x in errors)/total if total > 1e-12 else 0.0}

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_graph": {node: list(parents) for node, parents in self.parent_graph.items()},
            "minimum_interventions_per_parent": self.minimum_interventions_per_parent,
            "ridge": self.ridge,
            "observations": [
                {
                    "observation_id": item.observation_id,
                    "values": dict(item.values),
                    "interventions": dict(item.interventions),
                    "source_ref": item.source_ref,
                    "environment_id": item.environment_id,
                    "randomized": item.randomized,
                }
                for item in self.observations
            ],
            "report": self.report(),
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CausalWorldModel":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            raw["parent_graph"],
            minimum_interventions_per_parent=raw.get("minimum_interventions_per_parent", 3),
            ridge=raw.get("ridge", 1e-8),
        )
        for item in raw.get("observations", []):
            model.add_observation(CausalObservation(
                observation_id=item["observation_id"],
                values=item["values"],
                interventions=item.get("interventions", {}),
                source_ref=item["source_ref"],
                environment_id=item["environment_id"],
                randomized=item.get("randomized", False),
            ))
        model.fit()
        return model

    def report(self) -> dict[str, Any]:
        return {
            "graph": {node: list(parents) for node, parents in self.parent_graph.items()},
            "observation_count": len(self.observations),
            "fitted_equations": {name: equation.to_dict() for name, equation in self.equations.items()},
            "causal_claims_require_interventions": True,
            "model_limits": [
                "Linear equations only.",
                "Causal conclusions are conditional on the supplied graph and randomized intervention protocol.",
                "Observational correlations are not treated as causal effects.",
                "No consciousness conclusion follows from world-model performance.",
            ],
        }
