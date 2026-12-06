"""Unified PECP runtime: the protocol itself observes, reasons, governs and learns."""
from __future__ import annotations

from typing import Any

from memory_kernel import MemoryKernel
from .cognition import InternalReasoner


class PECPRuntime:
    """Run one bounded, API-independent PECP self-development cycle.

    Emergence and governance are coordinated functions of the unified protocol;
    they are not represented as nested standalone agents or external services.
    """

    def __init__(self, memory_path: str = "data/pecp_memory.jsonl") -> None:
        self.kernel = MemoryKernel(memory_path)
        self.reasoner = InternalReasoner()

    def run_once(self, max_proposals: int = 2) -> dict[str, Any]:
        if not 1 <= max_proposals <= 3:
            raise ValueError("max_proposals must be between 1 and 3")

        integrity = self.kernel.verify_journal()
        if not integrity.get("valid"):
            raise RuntimeError("memory_journal_integrity_failed")

        snapshot, records = self.reasoner.observe(self.kernel)
        proposals = self.reasoner.derive_goals(snapshot, records, max_proposals)
        counts = {
            "proposals_generated": 0,
            "queued": 0,
            "needs_verification": 0,
            "rejected": 0,
            "quarantined": 0,
            "duplicates": 0,
        }
        decisions = []

        for proposal in proposals:
            candidate = self.kernel.submit_candidate(proposal)
            if candidate.get("status") == "duplicate":
                counts["duplicates"] += 1
                decisions.append({"title": proposal["title"], "status": "duplicate"})
                continue
            decision = self.kernel.review_candidate(candidate["candidate_id"])
            status = decision["status"]
            counts["proposals_generated"] += 1
            if status in counts:
                counts[status] += 1
            decisions.append({
                "candidate_id": candidate["candidate_id"],
                "title": proposal["title"],
                "status": status,
                "reasons": decision.get("reasons", []),
            })

        report = {
            "runtime": "PECP_INTERNAL",
            "status": "completed" if proposals else "idle",
            "api_required": False,
            "cognition": "bounded_symbolic_state_gap_reasoning",
            "snapshot": {
                "event_count": snapshot.event_count,
                "record_count": snapshot.record_count,
                "trusted_count": snapshot.trusted_count,
                "queued_count": snapshot.queued_count,
                "unresolved_count": snapshot.unresolved_count,
                "memory_kinds": snapshot.kinds,
                "cycles_completed_before_this_run": snapshot.cycles_completed,
            },
            **counts,
            "decisions": decisions,
            "limitations": [
                "This internal reasoner is not a pretrained language model.",
                "It generates bounded testable goals from explicit state gaps; it does not yet provide general natural-language understanding.",
                "Queued proposals are not trusted knowledge, learned skills, or proof of improved intelligence.",
                "External evidence and independent attestation remain necessary for factual, experiential, and procedural-memory promotion.",
            ],
        }
        self.kernel._append("cycle_completed", report, "PECP")
        report["journal"] = self.kernel.verify_journal()
        return report
