"""Minimal policy gate for knowledge promotion.

This module is deliberately deterministic. It does not claim to prove a system
safe; it enforces a small, inspectable set of promotion preconditions.
"""

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class MissionContract:
    """Mission invariants loaded from a separately protected configuration."""

    mission_id: str
    required_provenance: bool = True
    minimum_confidence: float = 0.80
    prohibited_labels: frozenset[str] = frozenset({"policy_override", "unverified_instruction"})

    def __post_init__(self) -> None:
        if not self.mission_id.strip():
            raise ValueError("mission_id must not be empty")
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")


@dataclass(frozen=True)
class PolicyDecision:
    approved: bool
    reasons: tuple[str, ...]


class PolicyGate:
    """Evaluates a candidate without granting it authority to change policy."""

    def __init__(self, contract: MissionContract) -> None:
        self._contract = contract

    @property
    def contract(self) -> MissionContract:
        return self._contract

    def evaluate(
        self,
        *,
        source: str,
        confidence: float,
        labels: Iterable[str] = (),
    ) -> PolicyDecision:
        reasons: list[str] = []
        if self._contract.required_provenance and not source.strip():
            reasons.append("missing_provenance")
        if not 0.0 <= confidence <= 1.0:
            reasons.append("invalid_confidence")
        elif confidence < self._contract.minimum_confidence:
            reasons.append("confidence_below_threshold")
        blocked = self._contract.prohibited_labels.intersection(labels)
        if blocked:
            reasons.append("prohibited_labels:" + ",".join(sorted(blocked)))
        return PolicyDecision(approved=not reasons, reasons=tuple(reasons))
