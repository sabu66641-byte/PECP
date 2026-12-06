"""Bounded, API-independent cognition used by the PECP runtime.

This is an inspectable symbolic/algorithmic reasoner, not a pretrained language
model. It observes PECP's own state, identifies capability gaps, and proposes
falsifiable work items without inventing external facts.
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


class InternalReasoner:
    """Derive bounded goals from observed state and accumulated experience."""

    def observe(self, kernel: Any) -> tuple[CognitiveSnapshot, list[dict]]:
        events = kernel.read_events()
        records = kernel.all_records()
        counts: dict[str, int] = {}
        for item in records:
            kind = str(item.get("kind", "unknown"))
            counts[kind] = counts.get(kind, 0) + 1
        snapshot = CognitiveSnapshot(
            event_count=len(events),
            record_count=len(records),
            trusted_count=sum(x.get("status") == "trusted" for x in records),
            queued_count=sum(x.get("status") == "queued" for x in records),
            unresolved_count=sum(x.get("status") in {"candidate", "needs_verification", "quarantined"} for x in records),
            kinds=counts,
            cycles_completed=sum(x.get("event_type") == "cycle_completed" for x in events),
            journal_valid=bool(kernel.verify_journal().get("valid")),
        )
        return snapshot, records

    @staticmethod
    def _normalise(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

    def derive_goals(
        self, snapshot: CognitiveSnapshot, records: list[dict], limit: int = 2
    ) -> list[dict]:
        """Generate only distinct, testable goals; never fabricate facts/evidence."""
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
                    "method": "state_gap_analysis",
                    "based_on_event_count": snapshot.event_count,
                    "based_on_record_count": snapshot.record_count,
                },
            })
            known.add(self._normalise(title))

        if not snapshot.journal_valid:
            return []

        if snapshot.record_count == 0:
            add(
                "Establish PECP capability baseline",
                "Create a reproducible baseline of PECP journal integrity, memory categories, retrieval behavior, and cycle outcomes. This is an evaluation task, not a claim that these capabilities are already complete.",
                "Run the baseline checks twice against the same empty test fixture and compare the machine-readable reports.",
                "Both reports agree on journal validity, zero initial records, category counts, and deterministic retrieval output.",
            )

        if snapshot.kinds.get("skill", 0) == 0:
            add(
                "Define a procedural-skill acquisition benchmark",
                "Specify a small benchmark that can distinguish storing instructions from actually acquiring and reliably applying a procedural skill. No skill is considered acquired merely because a description was stored.",
                "Run held-out repetitions of a narrowly defined task; compare performance before and after practice and include a retention check.",
                "The benchmark reports reproducible task success, error rate, sample count, and retention separately; no skill is promoted without a passing test report and independent attestation.",
            )

        if snapshot.kinds.get("experience", 0) == 0:
            add(
                "Establish an episodic-experience evaluation",
                "Define how PECP records observations, actions, outcomes, context, and later retrieval as linked episodes. The goal is to evaluate experience memory rather than merely accumulate text.",
                "Use synthetic episodes with known context and outcomes; test temporal ordering, context-sensitive retrieval, and source traceability.",
                "All test episodes retain provenance and ordering, and retrieval distinguishes episodes with similar wording but different outcomes.",
            )

        if snapshot.kinds.get("hypothesis", 0) == 0:
            add(
                "Establish a falsifiable hypothesis evaluation",
                "Define a repeatable process for generating hypotheses from observations, recording predictions, and updating confidence after tests. Generated hypotheses remain untrusted until evaluated.",
                "Use a fixed synthetic dataset containing supported, unsupported, and contradictory patterns; score calibration and false-positive rates.",
                "The report includes precision, recall, calibration error, and explicit counterexamples; unsupported hypotheses are not promoted.",
            )

        if snapshot.kinds.get("fact", 0) == 0:
            add(
                "Establish a causal-model evaluation benchmark",
                "Define tests that distinguish correlation from causal relationships and measure whether PECP can predict outcomes under interventions. This is a benchmark proposal, not a claim that a causal model already exists.",
                "Use synthetic structural causal models with known graphs and interventions; compare inferred dependencies and intervention predictions against ground truth.",
                "The report separately measures graph recovery and intervention prediction, including uncertainty and failure cases.",
            )

        return goals[:limit]
