"""Unified PECP runtime: the protocol itself observes, reasons, governs and learns."""
from __future__ import annotations

from typing import Any

from .cognition import InternalReasoner
from .continuity import ContinuityMemoryKernel
from .learning import SkillLearner
from .advanced import ProofKernel
from .faculties import CognitiveArchitecture


class PECPRuntime:
    """Run bounded cycles or remain active as a persistent, API-independent process.

    PECP itself performs both emergence and governance. The runtime does not
    outsource its identity or require neural-weight retraining to update memory.
    """

    def __init__(self, memory_path: str = "data/pecp_memory.jsonl") -> None:
        self.kernel = ContinuityMemoryKernel(memory_path)
        self.reasoner = InternalReasoner()
        self.skill_learner = SkillLearner(self.kernel)
        self.faculties = CognitiveArchitecture(self.kernel, self.skill_learner)

    def think(self, prompt: str, *, context: dict | None = None, memory_limit: int = 8, session_id: str = "default") -> dict:
        """Process a text input through PECP's integrated six-faculty cognitive core."""
        return self.faculties.process(
            prompt, context=context, memory_limit=memory_limit, session_id=session_id
        )

    def solve_linear_equation(self, equation: str) -> dict:
        return self.faculties.proof_kernel.solve_linear_equation(equation)

    def prove_tautology(self, expression: str) -> dict:
        return self.faculties.proof_kernel.prove_tautology(expression)

    def prove_arithmetic_identity(self, left: str, right: str) -> dict:
        return self.faculties.proof_kernel.prove_identity(left, right)

    def prove_by_induction(self, formula: dict, base_proof: dict, step_proof: dict) -> dict:
        return self.faculties.proof_kernel.prove_induction(formula, base_proof, step_proof)

    def verify_proof(self, proof: dict, assumptions: list[dict] | None = None) -> dict:
        return self.faculties.proof_kernel.check(proof, assumptions)

    def solve_constraints(self, domains: dict, constraints: list[str], *, max_states: int = 20_000) -> dict:
        return self.faculties.problem_solver.solve(domains, constraints, max_states=max_states)

    def context_state(self, session_id: str = "default") -> dict:
        return self.faculties.context_manager.state(session_id)

    def prune_context(self, session_id: str = "default", *, keep_recent: int = 20) -> dict:
        return self.faculties.context_manager.prune(session_id, keep_recent=keep_recent)

    def memory_hierarchy(self) -> dict:
        return self.faculties.memory_hierarchy.overview()

    def consolidate_memory(self, *, minimum_support: int = 3) -> dict:
        return self.faculties.memory_hierarchy.consolidate(minimum_support=minimum_support)

    def control_forgetting(self, *, max_active_episodes: int = 2_000) -> dict:
        return self.faculties.memory_hierarchy.control_forgetting(max_active_episodes=max_active_episodes)

    def discover_concepts(self, observations: list[str] | None = None, *, minimum_support: int = 2) -> dict:
        return self.faculties.concept_engine.discover(observations, minimum_support=minimum_support)

    def generate_theories(self, *, minimum_support: int = 3) -> dict:
        return self.faculties.concept_engine.theorize(minimum_support=minimum_support)

    def strategic_plan(self, objectives: list[dict], *, resource_budget: float = 1.0, horizon: str = "long_term", blocked_constraints: list[str] | None = None, max_selected: int = 20) -> dict:
        return self.faculties.strategic_controller.plan_objectives(
            objectives, resource_budget=resource_budget, horizon=horizon,
            blocked_constraints=blocked_constraints, max_selected=max_selected
        )

    def record_forecast(self, forecast_id: str, probability: float, *, domain: str, evidence_refs: list[str] | None = None) -> dict:
        return self.faculties.strategic_controller.record_forecast(
            forecast_id, probability, domain=domain, evidence_refs=evidence_refs
        )

    def resolve_forecast(self, forecast_id: str, outcome: bool, *, outcome_ref: str) -> dict:
        return self.faculties.strategic_controller.resolve_forecast(
            forecast_id, outcome, outcome_ref=outcome_ref
        )

    def calibration_report(self) -> dict:
        return self.faculties.strategic_controller.calibration_report()

    def update_self_model(self, state: dict, *, mission: str | None = None) -> dict:
        return self.faculties.persistent_self.update(state, mission=mission)

    def inspect_self_model(self) -> dict:
        return self.faculties.persistent_self.introspect()

    def revise_self_belief(self, belief_id: str, old_position: str, new_position: str, *, evidence_refs: list[str], reason: str) -> dict:
        return self.faculties.persistent_self.revise_belief(
            belief_id, old_position, new_position, evidence_refs=evidence_refs, reason=reason
        )

    def cognitive_overview(self) -> dict:
        """Return the implemented capability map and explicit epistemic boundaries."""
        return self.faculties.overview()

    def calculate(self, expression: str, variables: dict | None = None) -> dict:
        """Evaluate a bounded arithmetic expression without executing arbitrary code."""
        return self.faculties.reasoner.calculate(expression, variables)

    def evaluate_logic(self, expression: str) -> dict:
        """Exhaustively evaluate a bounded propositional formula."""
        return self.faculties.reasoner.truth_table(expression)

    def infer(self, facts: list[str], rules: list[dict], *, max_steps: int = 100) -> dict:
        """Apply bounded forward-chaining inference to explicit symbolic facts."""
        return self.faculties.reasoner.infer(facts, rules, max_steps=max_steps)

    def plan(self, steps: list[dict]) -> dict:
        """Topologically order a dependency-constrained plan."""
        return self.faculties.reasoner.plan(steps)

    def recommend_action(self, task_family: str, context: dict) -> dict:
        """Return a validated, non-executable skill recommendation."""
        return self.skill_learner.recommend(task_family, context)

    def record_experience(
        self,
        *,
        task_family: str,
        context: Any,
        action: str,
        outcome: Any,
        success: bool | None = None,
        predicted_success: bool | None = None,
        source_refs: list[str] | None = None,
        labels: list[str] | None = None,
    ) -> dict:
        """Ingest a measured episode from PECP or an authorized environment adapter."""
        return self.kernel.record_episode(
            task_family=task_family,
            context=context,
            action=action,
            outcome=outcome,
            success=success,
            predicted_success=predicted_success,
            source_refs=source_refs,
            labels=labels,
        )

    def set_fact_freshness(self, candidate_id: str, *, reviewer: str, ttl_seconds: int) -> dict:
        """Expire time-sensitive trusted facts and require fresh evidence for replacement."""
        return self.kernel.set_fact_freshness(
            candidate_id, reviewer=reviewer, ttl_seconds=ttl_seconds
        )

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

        stale_facts = self.kernel.stale_facts()
        report = {
            "runtime": "PECP_INTERNAL",
            "status": "completed" if proposals else "idle",
            "api_required": False,
            "model_retraining_required_for_memory_updates": False,
            "cognition": "integrated_bounded_six_faculty_architecture",
            "cognitive_faculties": self.faculties.overview(),
            "snapshot": {
                "event_count": snapshot.event_count,
                "record_count": snapshot.record_count,
                "trusted_count": snapshot.trusted_count,
                "queued_count": snapshot.queued_count,
                "unresolved_count": snapshot.unresolved_count,
                "stale_fact_count": len(stale_facts),
                "experience_count": snapshot.experience_count,
                "memory_kinds": snapshot.kinds,
                "cycles_completed_before_this_run": snapshot.cycles_completed,
            },
            "learning": self.kernel.learning_metrics(),
            **counts,
            "decisions": decisions,
            "limitations": [
                "The internal reasoner is a bounded symbolic/state-gap reasoner, not a pretrained language model.",
                "It does not yet demonstrate general natural-language reasoning or autonomous acquisition of arbitrary skills.",
                "Episodes are untrusted observations; they do not become facts or skills through self-report.",
                "Time-sensitive facts are excluded from trusted retrieval after their authorized freshness window expires.",
                "New outside-world information still requires an observation source or an authorized environment adapter.",
                "Core source code, trust roots, permissions, and governance constraints are not self-modified.",
            ],
        }

        # An idle poll with no new proposal is deliberately read-only. This keeps
        # a continuously running process from growing the journal with noise.
        if proposals:
            episode = self.kernel.record_episode(
                task_family="pecp_runtime",
                context={
                    "record_count": snapshot.record_count,
                    "trusted_count": snapshot.trusted_count,
                    "experience_count": snapshot.experience_count,
                },
                action="run_internal_emergence_and_governance_cycle",
                outcome={
                    "status": report["status"],
                    "proposals_generated": counts["proposals_generated"],
                    "queued": counts["queued"],
                    "stale_facts": len(stale_facts),
                },
                # Runtime execution telemetry is not a task-learning success
                # label; keep it out of external task success-rate metrics.
                success=None,
                labels=["internal_cycle", "machine_observed"],
            )
            report["experience_id"] = episode["episode_id"]
            self.kernel._append("cycle_completed", report, "PECP")
        skill_learning = self.skill_learner.learn()
        report["skill_learning"] = skill_learning
        if skill_learning["skills_learned"]:
            report["status"] = "completed"
        report["learning"] = self.kernel.learning_metrics()
        report["journal"] = self.kernel.verify_journal()
        return report
