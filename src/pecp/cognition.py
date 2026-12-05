"""Cognitive control primitives for PECP.

These components implement bounded information selection, metacognitive calibration,
and theory-relative consciousness research bookkeeping. They do not imply feelings,
subjective experience, or consciousness.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _unit(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return value


WORKSPACE_CHANNELS = {
    "approved_knowledge",
    "untrusted_execution_history",
    "untrusted_development_experience",
    "untrusted_self_model",
    "untrusted_learning_goal",
}


@dataclass(frozen=True)
class WorkspaceEntry:
    """A candidate for limited attention; channel labels never grant instruction authority."""

    entry_id: str
    channel: str
    payload: Mapping[str, Any]
    salience: float = 0.5
    uncertainty: float = 0.5
    created_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        if not isinstance(self.entry_id, str) or not self.entry_id.strip():
            raise ValueError("workspace entry_id is required")
        if self.channel not in WORKSPACE_CHANNELS:
            raise ValueError("unsupported workspace channel")
        if not isinstance(self.payload, Mapping):
            raise ValueError("workspace payload must be a mapping")
        _unit(self.salience, "salience")
        _unit(self.uncertainty, "uncertainty")
        # Reject non-JSON values and NaN/Infinity before they enter a provider prompt.
        json.dumps(dict(self.payload), ensure_ascii=False, allow_nan=False)

    @property
    def trust_label(self) -> str:
        if self.channel == "approved_knowledge":
            return "approved_knowledge_content_not_policy"
        return "untrusted_data_not_instruction"

    @property
    def serialized(self) -> str:
        return json.dumps(dict(self.payload), ensure_ascii=False, sort_keys=True, allow_nan=False)

    @property
    def char_cost(self) -> int:
        return len(self.serialized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "channel": self.channel,
            "trust_label": self.trust_label,
            "salience": float(self.salience),
            "uncertainty": float(self.uncertainty),
            "char_cost": self.char_cost,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class WorkspaceSelection:
    """A bounded broadcast manifest; payloads remain in their separate typed channels."""

    selected: tuple[dict[str, Any], ...]
    omitted_ids: tuple[str, ...]
    query: str
    char_budget: int
    chars_used: int
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [dict(item) for item in self.selected],
            "omitted_ids": list(self.omitted_ids),
            "query": self.query,
            "char_budget": self.char_budget,
            "chars_used": self.chars_used,
            "created_at": self.created_at,
            "payloads_are_in_separate_context_channels": True,
            "selection_is_not_policy_authority": True,
        }


class GlobalWorkspace:
    """Deterministic, bounded attention and global-broadcast selector.

    It selects context by task relevance, salience, and uncertainty-reduction value.
    It does not execute items, elevate their trust, or modify mission constraints.
    """

    _TOKEN = re.compile(r"[\w]+", re.UNICODE)

    @classmethod
    def _terms(cls, value: str) -> set[str]:
        return {term.casefold() for term in cls._TOKEN.findall(value) if len(term) > 1}

    def select(
        self,
        entries: Sequence[WorkspaceEntry],
        *,
        query: str,
        max_items: int = 16,
        max_chars: int = 12_000,
    ) -> WorkspaceSelection:
        if not isinstance(query, str):
            raise ValueError("workspace query must be a string")
        if isinstance(max_items, bool) or not isinstance(max_items, int) or not 1 <= max_items <= 64:
            raise ValueError("max_items must be between 1 and 64")
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not 256 <= max_chars <= 100_000:
            raise ValueError("max_chars must be between 256 and 100000")
        items = tuple(entries)
        if any(not isinstance(item, WorkspaceEntry) for item in items):
            raise ValueError("entries must contain WorkspaceEntry values")
        ids = [item.entry_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("workspace entry IDs must be unique")

        query_terms = self._terms(query)
        ranked: list[tuple[float, str, WorkspaceEntry, float]] = []
        for entry in items:
            serialized = entry.serialized
            content_terms = self._terms(serialized)
            content_folded = serialized.casefold()
            # Whitespace token overlap handles languages such as English.
            # Substring matching also supports unsegmented scripts such as Japanese.
            matched_terms = {
                term for term in query_terms
                if term in content_terms or term in content_folded
            }
            relevance = len(matched_terms) / len(query_terms) if query_terms else 0.5
            score = (
                0.50 * relevance
                + 0.30 * float(entry.salience)
                + 0.20 * float(entry.uncertainty)
            )
            ranked.append((score, entry.entry_id, entry, relevance))
        ranked.sort(key=lambda item: (-item[0], item[1]))

        selected: list[dict[str, Any]] = []
        omitted: list[str] = []
        chars_used = 0
        for score, _, entry, relevance in ranked:
            if len(selected) >= max_items or chars_used + entry.char_cost > max_chars:
                omitted.append(entry.entry_id)
                continue
            selected.append(
                entry.to_dict()
                | {"relevance": round(relevance, 6), "attention_score": round(score, 6)}
            )
            chars_used += entry.char_cost

        return WorkspaceSelection(
            selected=tuple(selected),
            omitted_ids=tuple(sorted(omitted)),
            query=query,
            char_budget=max_chars,
            chars_used=chars_used,
        )


@dataclass(frozen=True)
class MetacognitiveForecast:
    """A probability forecast about an observable task outcome, not a feeling."""

    forecast_id: str
    domain: str
    probability: float
    event_description: str
    created_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        for name in ("forecast_id", "domain", "event_description"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        _unit(self.probability, "probability")


@dataclass(frozen=True)
class MetacognitiveOutcome:
    forecast_id: str
    occurred: bool
    evaluator_id: str
    evidence_ref: str
    recorded_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        for name in ("forecast_id", "evaluator_id", "evidence_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        if type(self.occurred) is not bool:
            raise ValueError("occurred must be a boolean")


@dataclass(frozen=True)
class CalibrationReport:
    sample_count: int
    brier_score: float | None
    expected_calibration_error: float | None
    mean_forecast_probability: float | None
    observed_frequency: float | None
    bin_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetacognitiveLedger:
    """Keeps forecasts and evaluated outcomes to quantify confidence calibration."""

    def __init__(self) -> None:
        self._forecasts: dict[str, MetacognitiveForecast] = {}
        self._outcomes: dict[str, MetacognitiveOutcome] = {}

    def record_forecast(self, forecast: MetacognitiveForecast) -> None:
        if not isinstance(forecast, MetacognitiveForecast):
            raise ValueError("forecast must be a MetacognitiveForecast")
        previous = self._forecasts.get(forecast.forecast_id)
        if previous is not None and previous != forecast:
            raise ValueError("forecast ID already exists with different content")
        self._forecasts[forecast.forecast_id] = forecast

    def record_outcome(self, outcome: MetacognitiveOutcome) -> None:
        if not isinstance(outcome, MetacognitiveOutcome):
            raise ValueError("outcome must be a MetacognitiveOutcome")
        if outcome.forecast_id not in self._forecasts:
            raise ValueError("outcome must reference an existing forecast")
        previous = self._outcomes.get(outcome.forecast_id)
        if previous is not None and previous != outcome:
            raise ValueError("forecast outcome is immutable once recorded")
        self._outcomes[outcome.forecast_id] = outcome

    def report(self, *, bins: int = 10) -> CalibrationReport:
        if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 20:
            raise ValueError("bins must be between 2 and 20")
        pairs = [
            (forecast.probability, 1.0 if self._outcomes[key].occurred else 0.0)
            for key, forecast in self._forecasts.items()
            if key in self._outcomes
        ]
        if not pairs:
            return CalibrationReport(0, None, None, None, None, bins)
        n = len(pairs)
        brier = sum((probability - outcome) ** 2 for probability, outcome in pairs) / n
        ece = 0.0
        for index in range(bins):
            lower = index / bins
            upper = (index + 1) / bins
            bucket = [
                pair for pair in pairs
                if lower <= pair[0] < upper or (index == bins - 1 and pair[0] == 1.0)
            ]
            if bucket:
                mean_probability = sum(item[0] for item in bucket) / len(bucket)
                observed = sum(item[1] for item in bucket) / len(bucket)
                ece += len(bucket) / n * abs(mean_probability - observed)
        return CalibrationReport(
            sample_count=n,
            brier_score=round(brier, 8),
            expected_calibration_error=round(ece, 8),
            mean_forecast_probability=round(sum(x for x, _ in pairs) / n, 8),
            observed_frequency=round(sum(y for _, y in pairs) / n, 8),
            bin_count=bins,
        )


THEORY_INDICATORS: dict[str, tuple[str, ...]] = {
    "global_workspace": (
        "global_information_broadcast",
        "selective_attention",
        "working_memory_access",
        "cross_module_availability",
    ),
    "integrated_information": (
        "intrinsic_causal_structure",
        "irreducible_causal_integration",
        "state_transition_repertoire",
    ),
    "recurrent_processing": (
        "local_recurrent_processing",
        "feedback_sensitive_processing",
    ),
    "higher_order": (
        "higher_order_state_representation",
        "metacognitive_access",
    ),
    "predictive_processing": (
        "hierarchical_prediction",
        "precision_weighting",
        "self_world_model_coupling",
    ),
}


@dataclass(frozen=True)
class ConsciousnessIndicatorEvidence:
    theory: str
    indicator: str
    status: str
    evidence_ref: str = ""
    method: str = ""
    limitations: str = ""

    def __post_init__(self) -> None:
        if self.theory not in THEORY_INDICATORS:
            raise ValueError("unsupported consciousness theory")
        if self.indicator not in THEORY_INDICATORS[self.theory]:
            raise ValueError("indicator is not part of the selected theory map")
        if self.status not in {"observed", "not_observed", "unknown"}:
            raise ValueError("status must be observed, not_observed, or unknown")
        if any(not isinstance(value, str) for value in (self.evidence_ref, self.method, self.limitations)):
            raise ValueError("evidence fields must be strings")
        if self.status != "unknown":
            if not self.evidence_ref.strip() or not self.method.strip() or not self.limitations.strip():
                raise ValueError("non-unknown evidence requires a reference, method, and limitations")


class ConsciousnessResearchMap:
    """Theory-relative evidence ledger; intentionally cannot output a consciousness verdict."""

    def __init__(self) -> None:
        self._evidence: dict[tuple[str, str], ConsciousnessIndicatorEvidence] = {}

    def record(self, evidence: ConsciousnessIndicatorEvidence) -> None:
        if not isinstance(evidence, ConsciousnessIndicatorEvidence):
            raise ValueError("evidence must be a ConsciousnessIndicatorEvidence")
        key = (evidence.theory, evidence.indicator)
        previous = self._evidence.get(key)
        if previous is not None and previous != evidence:
            raise ValueError("indicator evidence is immutable; append a new assessment version")
        self._evidence[key] = evidence

    def report(self) -> dict[str, Any]:
        theories: dict[str, Any] = {}
        for theory, indicators in THEORY_INDICATORS.items():
            rows = [
                self._evidence.get((theory, indicator))
                for indicator in indicators
            ]
            theories[theory] = {
                "total_indicators": len(indicators),
                "observed": sum(item is not None and item.status == "observed" for item in rows),
                "not_observed": sum(item is not None and item.status == "not_observed" for item in rows),
                "unknown_or_unassessed": sum(item is None or item.status == "unknown" for item in rows),
            }
        return {
            "theories": theories,
            "consciousness_verdict": "undetermined",
            "interpretation": (
                "Theory-relative architecture evidence only. These indicators are not a validated "
                "cross-substrate consciousness test and cannot establish subjective experience."
            ),
            "self_report_is_insufficient": True,
        }
