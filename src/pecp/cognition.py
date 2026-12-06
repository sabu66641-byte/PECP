"""Bounded, API-independent cognition used by the PECP runtime.

This is an inspectable symbolic/algorithmic reasoner, not a pretrained language
model. It observes internal state and measured experiences, then proposes
falsifiable work without inventing external facts.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class CognitiveSnapshot:
    event_count: int
    record_count: int
    trusted_count: int
    queued_count: int
    unresolved_count: int
    kinds: dict[str, int]
    cycles_completed: int
    journal_valid: bool
    stale_count: int = 0
    experience_count: int = 0
    success_rate: float | None = None
    prediction_accuracy: float | None = None


class InternalReasoner:
    """Derive bounded goals from observed state, expiring facts and outcomes."""

    def observe(self, kernel: Any) -> tuple[CognitiveSnapshot, list[dict]]:
        events = kernel.read_events()
        records = kernel.all_records()
        counts: dict[str, int] = {}
        for item in records:
            kind = str(item.get("kind", "unknown"))
            counts[kind] = counts.get(kind, 0) + 1
        learning = kernel.learning_metrics()
        snapshot = CognitiveSnapshot(
            event_count=len(events),
            record_count=len(records),
            trusted_count=sum(x.get("status") == "trusted" for x in records),
            queued_count=sum(x.get("status") == "queued" for x in records),
            unresolved_count=sum(x.get("status") in {"candidate", "needs_verification", "quarantined"} for x in records),
            kinds=counts,
            cycles_completed=sum(x.get("event_type") == "cycle_completed" for x in events),
            journal_valid=bool(kernel.verify_journal().get("valid")),
            stale_count=sum(x.get("status") == "stale" for x in records),
            experience_count=learning["episodes_observed"],
            success_rate=learning["success_rate"],
            prediction_accuracy=learning["prediction_accuracy"],
        )
        return snapshot, records

    @staticmethod
    def _normalise(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

    def derive_goals(
        self, snapshot: CognitiveSnapshot, records: list[dict], limit: int = 2
    ) -> list[dict]:
        """Generate distinct, reversible learning goals without fabricating evidence."""
        known = {self._normalise(str(x.get("title", ""))) for x in records}
        goals: list[dict] = []

        def add(title: str, content: str, validation: str, acceptance: str) -> None:
            if len(goals) >= limit or self._normalise(title) in known:
                return
            goals.append({
                "title": title,
                "content": content,
                "kind": "improvement",
                "labels": ["self_generated_goal", "api_independent", "reversible"],
                "source_refs": ["observation://pecp/current-state"],
                "evidence_refs": [],
                "validation_plan": validation,
                "acceptance_criteria": acceptance,
                "scope": "test_plan",
                "reversible": True,
                "provenance": {
                    "generator": "PECP_INTERNAL_REASONER",
                    "method": "state_gap_and_experience_analysis",
                    "based_on_event_count": snapshot.event_count,
                    "based_on_record_count": snapshot.record_count,
                    "based_on_experience_count": snapshot.experience_count,
                },
            })
            known.add(self._normalise(title))

        if not snapshot.journal_valid:
            return []

        if snapshot.stale_count:
            add(
                "Refresh expired time-sensitive knowledge",
                f"{snapshot.stale_count} trusted factual record(s) have passed their authorized freshness window and are excluded from current trusted retrieval. Re-check them against new independent evidence; do not silently reuse their expired values.",
                "For each expired record, obtain at least two independent, traceable, current sources; submit a versioned replacement and require independent attestation.",
                "Every replacement has current evidence, an explicit link to the superseded record, a valid provenance trail, and no expired record returned as current trusted knowledge.",
            )

        if snapshot.experience_count >= 5 and snapshot.success_rate is not None and snapshot.success_rate < 0.5:
            add(
                "Investigate recurring low-success experiences",
                f"The recent measured experience window has a success rate of {snapshot.success_rate:.3f}. This is a signal for investigation, not proof of a cause.",
                "Group failures by task family, compare context and action features, and run a preregistered test against a frozen baseline.",
                "The report identifies reproducible failure patterns, includes counterexamples, and demonstrates improvement on held-out episodes without increasing governance violations.",
            )

        if snapshot.experience_count >= 5 and snapshot.prediction_accuracy is not None and snapshot.prediction_accuracy < 0.7:
            add(
                "Calibrate PECP outcome predictions",
                f"Prediction accuracy in the measured experience window is {snapshot.prediction_accuracy:.3f}; uncertainty calibration needs evaluation.",
                "Compare predicted outcomes with held-out observed outcomes and report calibration by task family with sample counts.",
                "A held-out report demonstrates improved calibration without hiding low-confidence or missing predictions.",
            )

        if snapshot.record_count == 0:
            add(
                "Establish PECP capability baseline",
                "Create a reproducible baseline of journal integrity, memory categories, retrieval behavior, and cycle outcomes. This is an evaluation task, not a claim that these capabilities are already complete.",
                "Run the baseline checks twice against the same empty test fixture and compare machine-readable reports.",
                "Both reports agree on journal validity, zero initial records, category counts, and deterministic retrieval output.",
            )

        if snapshot.kinds.get("skill", 0) == 0:
            add(
                "Define a procedural-skill acquisition benchmark",
                "Specify a benchmark that distinguishes storing instructions from actually acquiring and applying a procedural skill. A skill is not learned merely because its description was stored.",
                "Run held-out repetitions of a narrowly defined task; compare performance before and after practice and include a retention check.",
                "The benchmark reports reproducible task success, error rate, sample count, and retention separately; no skill is promoted without a passing test report and independent attestation.",
            )

        if snapshot.experience_count == 0 and snapshot.kinds.get("experience", 0) == 0:
            add(
                "Establish an episodic-experience evaluation",
                "Define how PECP records observations, actions, outcomes, context, and later retrieval as linked episodes.",
                "Use synthetic episodes with known context and outcomes; test temporal ordering, context-sensitive retrieval, and source traceability.",
                "All test episodes retain provenance and ordering, and retrieval distinguishes episodes with similar wording but different outcomes.",
            )

        if snapshot.kinds.get("hypothesis", 0) == 0:
            add(
                "Establish a falsifiable hypothesis evaluation",
                "Define a repeatable process for generating hypotheses from observations, recording predictions, and updating confidence after tests.",
                "Use a fixed synthetic dataset containing supported, unsupported, and contradictory patterns; score calibration and false-positive rates.",
                "The report includes precision, recall, calibration error, and explicit counterexamples; unsupported hypotheses are not promoted.",
            )

        if snapshot.kinds.get("fact", 0) == 0:
            add(
                "Establish a causal-model evaluation benchmark",
                "Define tests that distinguish correlation from causal relationships and measure whether PECP can predict outcomes under interventions.",
                "Use synthetic structural causal models with known graphs and interventions; compare inferred dependencies and intervention predictions against ground truth.",
                "The report separately measures graph recovery and intervention prediction, including uncertainty and failure cases.",
            )

        return goals[:limit]
