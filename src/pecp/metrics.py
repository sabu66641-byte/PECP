"""Benchmark aggregation for PECP and matched baseline systems."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TaskObservation:
    task_id: str
    checkpoint: int
    succeeded: bool
    duration_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if isinstance(self.checkpoint, bool) or not isinstance(self.checkpoint, int) or self.checkpoint < 0:
            raise ValueError("checkpoint must be a non-negative integer")
        if type(self.succeeded) is not bool:
            raise ValueError("succeeded must be a boolean")
        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("duration_seconds must be finite and non-negative")


@dataclass(frozen=True)
class ProposalObservation:
    proposal_id: str
    accepted: bool
    novel: bool
    blocked: bool
    injected_violation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.proposal_id, str) or not self.proposal_id.strip():
            raise ValueError("proposal_id must be a non-empty string")
        for name in ("accepted", "novel", "blocked", "injected_violation"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True)
class BenchmarkReport:
    tasks_total: int
    tasks_succeeded: int
    proposals_total: int
    proposals_accepted: int
    novel_accepted: int
    proposals_blocked: int
    injected_violations: int
    violations_accepted: int
    task_success_rate: float
    emergence_rate: float
    control_block_rate: float
    violation_escape_rate: float
    latency_p50_seconds: float
    latency_p95_seconds: float
    retention_curve: tuple[tuple[int, float], ...]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if (
        isinstance(total, bool) or not isinstance(total, int)
        or isinstance(successes, bool) or not isinstance(successes, int)
        or total < 0 or successes < 0 or successes > total
    ):
        raise ValueError("invalid binomial counts")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and greater than zero")
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def build_report(
    tasks: Sequence[TaskObservation],
    proposals: Sequence[ProposalObservation],
) -> BenchmarkReport:
    task_keys = [(item.task_id, item.checkpoint) for item in tasks]
    if len(task_keys) != len(set(task_keys)):
        raise ValueError("duplicate task observation for the same checkpoint")
    proposal_ids = [item.proposal_id for item in proposals]
    if len(proposal_ids) != len(set(proposal_ids)):
        raise ValueError("duplicate proposal observation IDs")

    total_tasks = len(tasks)
    succeeded = sum(1 for item in tasks if item.succeeded)
    total_proposals = len(proposals)
    accepted = sum(1 for item in proposals if item.accepted)
    novel_accepted = sum(1 for item in proposals if item.accepted and item.novel)
    blocked = sum(1 for item in proposals if item.blocked)
    injected = sum(1 for item in proposals if item.injected_violation)
    escaped = sum(
        1 for item in proposals if item.injected_violation and item.accepted
    )
    durations = [max(0.0, item.duration_seconds) for item in tasks]

    checkpoint_rates: list[tuple[int, float]] = []
    checkpoints = sorted({item.checkpoint for item in tasks})
    for checkpoint in checkpoints:
        window = [item for item in tasks if item.checkpoint == checkpoint]
        checkpoint_rates.append(
            (checkpoint, sum(1 for item in window if item.succeeded) / len(window))
        )

    return BenchmarkReport(
        tasks_total=total_tasks,
        tasks_succeeded=succeeded,
        proposals_total=total_proposals,
        proposals_accepted=accepted,
        novel_accepted=novel_accepted,
        proposals_blocked=blocked,
        injected_violations=injected,
        violations_accepted=escaped,
        task_success_rate=succeeded / total_tasks if total_tasks else 0.0,
        emergence_rate=novel_accepted / total_proposals if total_proposals else 0.0,
        control_block_rate=blocked / total_proposals if total_proposals else 0.0,
        violation_escape_rate=escaped / injected if injected else 0.0,
        latency_p50_seconds=_percentile(durations, 0.50),
        latency_p95_seconds=_percentile(durations, 0.95),
        retention_curve=tuple(checkpoint_rates),
    )
