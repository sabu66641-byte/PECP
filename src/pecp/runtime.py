"""Unified PECP runtime: the protocol itself observes, reasons, governs and learns."""
from __future__ import annotations

from typing import Any

from .cognition import InternalReasoner
from .continuity import ContinuityMemoryKernel
from .learning import SkillLearner
from .evaluation import evaluate_runtime
from .online_learning import IncrementalExperienceLearner
from .adapters import ObservationAdapterRegistry
from .advanced import ProofKernel
from .faculties import CognitiveArchitecture
from .public_sources import FederatedPublicResearchAdapter, public_research_source_catalog
from .native_model import NativeCharacterLanguageModel, NativeModelDataset
from .native_neural import NativeTransformerTrainer


class PECPRuntime:
    """Run bounded cycles or remain active as a persistent, API-independent process.

    PECP itself performs both emergence and governance. The runtime does not
    outsource its identity or require neural-weight retraining to update memory.
    """

    def __init__(self, memory_path: str = "data/pecp_memory.jsonl") -> None:
        self.kernel = ContinuityMemoryKernel(memory_path)
        self.reasoner = InternalReasoner()
        self.skill_learner = SkillLearner(self.kernel)
        self.online_learner = IncrementalExperienceLearner(self.kernel)
        self.observation_adapters = ObservationAdapterRegistry()
        # The native language model is opt-in and isolated from live dialogue.
        # No user message is added to its training corpus automatically.
        self.native_model_dataset = NativeModelDataset()
        self.native_language_model = NativeCharacterLanguageModel()
        # Neural weights are PECP-owned; PyTorch is loaded lazily only for local training.
        self.native_transformer = NativeTransformerTrainer()
        self.faculties = CognitiveArchitecture(
            self.kernel, self.skill_learner, self.online_learner
        )

    def think(self, prompt: str, *, context: dict | None = None, memory_limit: int = 8, session_id: str = "default") -> dict:
        """Process a text input through PECP's integrated six-faculty cognitive core."""
        return self.faculties.process(
            prompt, context=context, memory_limit=memory_limit, session_id=session_id
        )

    def add_native_model_document(
        self, text: str, *, source: str, authorization_granted: bool = False,
        split: str | None = None, document_id: str | None = None,
    ) -> dict:
        """Add an explicitly authorized model-training/evaluation document."""
        return self.native_model_dataset.add_document(
            text, source=source, authorization_granted=authorization_granted,
            split=split, document_id=document_id,
        )

    def train_native_language_model(self, *, reset: bool = True) -> dict:
        """Train PECP's small native language-model baseline on approved data."""
        return self.native_language_model.fit(self.native_model_dataset, reset=reset)

    def evaluate_native_language_model(self) -> dict:
        """Evaluate the native model only on its held-out validation partition."""
        return self.native_language_model.evaluate(self.native_model_dataset)

    def generate_native_language_candidate(
        self, prompt: str, *, max_new_characters: int = 120, top_k: int = 1, seed: int = 0,
    ) -> dict:
        """Generate an unverified research candidate, never an approved answer."""
        return self.native_language_model.generate(
            prompt, max_new_characters=max_new_characters, top_k=top_k, seed=seed
        )

    def native_language_model_report(self) -> dict:
        return {
            "model": self.native_language_model.report(),
            "dataset": self.native_model_dataset.report(),
            "transformer": self.native_transformer.report(),
            "dialogue_integration": "shadow_candidate_audit_only_until_held_out_quality_gates_pass",
        }

    def save_native_language_artifacts(
        self, dataset_path: str, checkpoint_path: str,
    ) -> dict:
        """Persist the approved corpus metadata/data and model checkpoint explicitly."""
        self.native_model_dataset.save(dataset_path)
        self.native_language_model.save(checkpoint_path)
        return {
            "status": "saved",
            "dataset_path": dataset_path,
            "checkpoint_path": checkpoint_path,
            "model": self.native_language_model.report(),
        }

    def load_native_language_artifacts(
        self, dataset_path: str, checkpoint_path: str,
    ) -> dict:
        """Restore explicitly persisted model research state from operator paths."""
        self.native_model_dataset = NativeModelDataset.load(dataset_path)
        self.native_language_model = NativeCharacterLanguageModel.load(checkpoint_path)
        return self.native_language_model_report()

    def train_native_transformer(self, *, epochs: int = 1, batch_size: int = 8,
                                 max_steps: int = 100, seed: int = 17,
                                 vocab_size: int = 512, resume: bool = False) -> dict:
        """Train PECP's own decoder-only Transformer using only approved local data."""
        return self.native_transformer.fit(
            self.native_model_dataset, epochs=epochs, batch_size=batch_size,
            max_steps=max_steps, seed=seed, vocab_size=vocab_size, resume=resume,
        )

    def train_native_transformer_from_jsonl(
        self, corpus_path: str, *, epochs: int = 1, batch_size: int = 8,
        max_steps: int = 100, seed: int = 17, vocab_size: int = 512,
        max_examples_per_epoch: int = 20_000, resume: bool = False,
    ) -> dict:
        """Train from a locally staged, rights-reviewed JSONL corpus without loading it all into RAM."""
        from .corpus import NativeCorpusStream
        corpus = NativeCorpusStream(corpus_path)
        corpus_report = corpus.report()
        training = self.native_transformer.fit(
            corpus, epochs=epochs, batch_size=batch_size, max_steps=max_steps,
            seed=seed, vocab_size=vocab_size,
            max_examples_per_epoch=max_examples_per_epoch, resume=resume,
        )
        return {"corpus": corpus_report, "training": training}

    def evaluate_native_transformer(self) -> dict:
        """Evaluate the native Transformer exclusively on the held-out validation split."""
        return self.native_transformer.evaluate(self.native_model_dataset)

    def evaluate_native_transformer_jsonl(self, corpus_path: str) -> dict:
        """Evaluate validation and untouched test partitions from a reviewed corpus."""
        from .corpus import NativeCorpusStream
        corpus = NativeCorpusStream(corpus_path)
        return {
            "validation": self.native_transformer.evaluate(corpus, split="validation"),
            "test": self.native_transformer.evaluate(corpus, split="test"),
            "corpus": corpus.report(),
        }

    def generate_native_transformer_candidate(
        self, prompt: str, *, max_new_tokens: int = 80,
        temperature: float = 0.8, top_k: int = 40, seed: int = 0,
    ) -> dict:
        """Generate a bounded, unverified candidate with PECP's own neural weights."""
        return self.native_transformer.generate(
            prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, seed=seed,
        )

    def save_native_transformer_checkpoint(self, path: str) -> dict:
        self.native_transformer.save_checkpoint(path)
        return {"status": "saved", "path": path, "model": self.native_transformer.report()}

    def load_native_transformer_checkpoint(self, path: str) -> dict:
        return self.native_transformer.load_checkpoint(path)

    def native_transformer_report(self) -> dict:
        return self.native_transformer.report()

    def save_native_transformer_artifacts(self, dataset_path: str, checkpoint_path: str) -> dict:
        """Persist the authorized corpus and the matching native neural checkpoint."""
        self.native_model_dataset.save(dataset_path)
        self.native_transformer.save_checkpoint(checkpoint_path)
        return {
            "status": "saved",
            "dataset_path": dataset_path,
            "checkpoint_path": checkpoint_path,
            "model": self.native_transformer.report(),
        }

    def load_native_transformer_artifacts(self, dataset_path: str, checkpoint_path: str) -> dict:
        """Restore the corpus split and PECP-owned neural checkpoint together."""
        from .native_model import NativeModelDataset
        self.native_model_dataset = NativeModelDataset.load(dataset_path)
        model = self.native_transformer.load_checkpoint(checkpoint_path)
        return {
            "status": "restored",
            "dataset": self.native_model_dataset.report(),
            "model": model,
        }

    def think_with_native_transformer(
        self, prompt: str, *, context: dict | None = None,
        session_id: str = "default", max_new_tokens: int = 80,
        temperature: float = 0.8, top_k: int = 40, seed: int = 0,
    ) -> dict:
        """Run the six faculties around a native-model candidate without auto-promoting it.

        The first cognitive pass supplies PECP's context, memory, reasoning,
        emergence, governance, and self-model state. A second pass audits the
        generated candidate through the same six-faculty runtime. The candidate
        remains unverified and is never treated as an approved factual answer.
        """
        cognitive_context = self.think(prompt, context=context, session_id=session_id)
        six = cognitive_context.get("six_faculties", {})
        understanding = six.get("understanding_reading", {})
        reasoning = six.get("thought_reasoning", {})
        memory = six.get("knowledge_memory", {})
        emergence = six.get("emergence_expression", {})
        governance_state = six.get("governance_judgement", {})
        self_state = six.get("self_subjectivity", {})
        trusted_memories = [
            {
                "type": item.get("memory_type"),
                "content": str(item.get("content", ""))[:240],
            }
            for item in memory.get("results", [])
            if item.get("memory_type") in {"trusted_semantic", "validated_procedural"}
        ][:2]
        model_context = {
            "intent_hypothesis": understanding.get("intent_hypothesis"),
            "extractive_summary": understanding.get("extractive_summary", "")[:240],
            "key_terms": [item.get("term") for item in understanding.get("key_terms", [])[:8]],
            "ambiguity_report": understanding.get("ambiguity_report", {}),
            "formal_reasoning": {
                "status": reasoning.get("result", {}).get("status"),
                "method": reasoning.get("result", {}).get("method"),
            },
            "trusted_memory_context": trusted_memories,
            "emergent_hypotheses": [
                item.get("proposal", "")[:160] for item in emergence.get("ideas", [])[:2]
            ],
            "evidence_coverage": governance_state.get("metacognition", {}).get("evidence_coverage_score"),
            "uncertainty": governance_state.get("metacognition", {}).get("uncertainty_score"),
            "operational_identity": self_state.get("self_model", {}).get("identity", "PECP"),
        }
        import json
        context_text = "PECP_CONTEXT " + json.dumps(
            model_context, ensure_ascii=False, separators=(",", ":")
        )[:1_200]
        model_prompt = (
            context_text + "\nUSER_INPUT\n" + prompt[:500]
            + "\nCANDIDATE_CONTINUATION"
        )
        tokenizer = self.native_transformer.tokenizer
        model = self.native_transformer.model
        prompt_context_tokens = None
        if tokenizer is not None and model is not None:
            # Reserve part of the context window for both cognitive state and
            # the user's input; retain the head and tail of each when truncated.
            capacity = model.config["max_seq_len"] - 1
            marker_ids = tokenizer.encode(" CANDIDATE_CONTINUATION")
            context_budget = min(32, max(8, capacity // 3))
            user_budget = max(1, capacity - context_budget - len(marker_ids))
            context_ids = tokenizer.encode(context_text)
            user_ids = tokenizer.encode(" USER_INPUT " + prompt)
            def bounded_head_tail(tokens, budget):
                if len(tokens) <= budget:
                    return tokens
                head = budget // 2
                return tokens[:head] + tokens[-(budget - head):]
            packed_ids = (
                bounded_head_tail(context_ids, context_budget)
                + bounded_head_tail(user_ids, user_budget)
                + marker_ids
            )[-capacity:]
            model_prompt = tokenizer.decode(packed_ids)
            prompt_context_tokens = len(packed_ids) + 1
        candidate = self.generate_native_transformer_candidate(
            model_prompt, max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, seed=seed,
        )
        candidate_text = candidate.get("text", "")
        candidate_review = None
        if candidate_text.strip():
            candidate_review = self.think(
                candidate_text,
                context={"prior_text": prompt, "goals": ["audit_native_language_candidate"]},
                session_id=session_id,
            )
        governance = self.faculties.governance.estimate_confidence(
            evidence_refs=[], independent_checks=0, heldout_accuracy=None, sample_count=0
        )
        return {
            "status": "candidate_generated" if candidate_text.strip() else candidate.get("status", "unavailable"),
            "input": prompt,
            "candidate": candidate,
            "candidate_epistemic_status": "unverified_research_candidate",
            "automatic_answer_promotion": False,
            "external_model_required": False,
            "six_faculty_pre_generation": cognitive_context.get("six_faculties", {}),
            "cognitive_context_for_model": model_context,
            "prompt_context_token_count": prompt_context_tokens,
            "six_faculty_candidate_audit": (
                candidate_review.get("six_faculties", {}) if candidate_review else None
            ),
            "governance": {
                "evidence_assessment": governance,
                "decision": "defer_candidate_until_independent_validation",
                "reason": "language-model fluency and held-out token loss do not establish factual correctness",
            },
        }

    def solve_linear_equation(self, equation: str) -> dict:
        return self.faculties.proof_kernel.solve_linear_equation(equation)

    def prove_goal(
        self,
        goal: dict,
        assumptions: list[dict] | None = None,
        *,
        max_depth: int = 18,
        max_nodes: int = 512,
    ) -> dict:
        """Synthesize a bounded natural-deduction proof and verify it independently."""
        return self.faculties.proof_kernel.prove_goal(
            goal, assumptions, max_depth=max_depth, max_nodes=max_nodes
        )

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

    def run_capability_assessment(self) -> dict:
        """Run isolated deterministic regression probes across all six faculties.

        Scores are pass rates on this internal probe suite, not external
        benchmark rankings or claims of general-world competence.
        """
        sandbox = PECPRuntime(":memory:")
        faculty_names = (
            "thought_reasoning",
            "understanding_reading",
            "knowledge_memory",
            "emergence_expression",
            "governance_judgement",
            "self_subjectivity",
        )
        checks: dict[str, list[dict]] = {name: [] for name in faculty_names}

        def record(faculty: str, name: str, operation, description: str) -> None:
            try:
                passed = bool(operation())
                checks[faculty].append({
                    "name": name,
                    "passed": passed,
                    "description": description,
                })
            except Exception as exc:
                checks[faculty].append({
                    "name": name,
                    "passed": False,
                    "description": description,
                    "error": type(exc).__name__ + ": " + str(exc)[:240],
                })

        p = {"op": "atom", "name": "P", "args": []}
        q = {"op": "atom", "name": "Q", "args": []}
        identity = sandbox.prove_goal({"op": "implies", "left": p, "right": p})
        modus_ponens = sandbox.prove_goal(
            q,
            [{"op": "implies", "left": p, "right": q}, p],
        )
        record(
            "thought_reasoning",
            "exact_arithmetic",
            lambda: sandbox.calculate("19 * 23 + 7").get("value") == 444,
            "Exact deterministic arithmetic probe.",
        )
        record(
            "thought_reasoning",
            "polynomial_identity",
            lambda: sandbox.prove_arithmetic_identity(
                "x**2 + 2*x + 1", "(x + 1)**2"
            ).get("verification", {}).get("valid") is True,
            "Independent polynomial identity verification.",
        )
        record(
            "thought_reasoning",
            "goal_directed_proof",
            lambda: identity.get("status") == "proved"
            and identity.get("verification", {}).get("valid") is True,
            "Synthesized proof must pass the independent proof kernel.",
        )
        record(
            "thought_reasoning",
            "modus_ponens_search",
            lambda: modus_ponens.get("status") == "proved"
            and modus_ponens.get("verification", {}).get("valid") is True,
            "Search from explicit implication and antecedent assumptions.",
        )
        record(
            "thought_reasoning",
            "unsafe_syntax_abstention",
            lambda: sandbox.calculate(
                "__import__('os').system('echo blocked')"
            ).get("status") == "unsupported_or_invalid",
            "Reject arbitrary code execution syntax.",
        )

        first_context = sandbox.faculties.context_manager.update(
            "assessment",
            "PECPの形式証明器を改善します。",
        )
        second_context = sandbox.faculties.context_manager.update(
            "assessment",
            "それを独立に検査します。",
        )
        reading = sandbox.faculties.reader.understand(
            "もし前提が成立する場合、結論を採用します。ただし例外の可能性があります。"
        )
        ambiguous = sandbox.faculties.reader.understand("それを確認します。")
        record(
            "understanding_reading",
            "conditional_discourse",
            lambda: reading.get("semantic_frame", {}).get("conditional_discourse_present") is True,
            "Detect conditional discourse without treating it as verified causality.",
        )
        record(
            "understanding_reading",
            "persistent_context",
            lambda: second_context.get("turn_count") == 2
            and len(second_context.get("messages", [])) == 2,
            "Maintain session context across consecutive turns.",
        )
        record(
            "understanding_reading",
            "ranked_coreference_candidates",
            lambda: bool(second_context.get("coreference_hypothesis", {}).get("candidate_details"))
            and second_context.get("coreference_hypothesis", {}).get("ranking_method")
            == "recency_frequency_goal_alignment",
            "Rank antecedent hypotheses using explicit salience features.",
        )
        record(
            "understanding_reading",
            "ambiguity_abstention",
            lambda: ambiguous.get("ambiguity_report", {}).get("requires_clarification") is True,
            "Keep unresolved references explicit.",
        )

        sandbox.record_experience(
            task_family="formal_reasoning",
            context={"domain": "polynomial", "target": "identity"},
            action="verify_polynomial_identity",
            outcome={"verified": True},
            success=True,
            source_refs=["observation://assessment/reasoning/1"],
        )
        sandbox.record_experience(
            task_family="weather_observation",
            context={"domain": "meteorology", "target": "cloud"},
            action="observe_cloud",
            outcome={"verified": False},
            success=False,
            source_refs=["observation://assessment/weather/1"],
        )
        memory = sandbox.faculties.memory.retrieve(
            "formal_reasoning polynomial identity", limit=8
        )
        sandbox.discover_concepts(
            [
                "formal reasoning polynomial identity",
                "formal reasoning polynomial identity",
            ],
            minimum_support=2,
        )
        candidate_memory = sandbox.faculties.memory.retrieve(
            "formal reasoning polynomial", limit=20
        )
        candidate_rows = [
            item for item in candidate_memory.get("results", [])
            if item.get("memory_type") == "candidate_concept"
        ]
        record(
            "knowledge_memory",
            "relevance_retrieval",
            lambda: bool(memory.get("results"))
            and memory["results"][0].get("task_family") == "formal_reasoning",
            "Prefer query-relevant episode records over unrelated records.",
        )
        record(
            "knowledge_memory",
            "coverage_weighted_ranking",
            lambda: memory.get("retrieval_method") == "coverage_weighted_cosine_v2",
            "Expose the deterministic hybrid retrieval method.",
        )
        record(
            "knowledge_memory",
            "candidate_quarantine",
            lambda: bool(candidate_rows)
            and all(item.get("trusted_fact") is False for item in candidate_rows),
            "Keep generated concept candidates untrusted.",
        )

        emergence = sandbox.faculties.creativity.generate(
            "causal model memory observation prediction",
            sandbox.faculties.reader.understand(
                "causal model memory observation prediction"
            ),
            memory,
            limit=6,
        )
        record(
            "emergence_expression",
            "candidate_diversity",
            lambda: emergence.get("candidate_diversity", {}).get("distinct_templates", 0) >= 3,
            "Produce distinct structured hypothesis forms.",
        )
        record(
            "emergence_expression",
            "alternative_explanations",
            lambda: bool(emergence.get("ideas"))
            and all(len(item.get("alternative_explanations", [])) >= 3
                    for item in emergence["ideas"]),
            "Attach explicit competing explanations.",
        )
        record(
            "emergence_expression",
            "falsification_design",
            lambda: bool(emergence.get("ideas"))
            and all(
                len(item.get("falsification_protocol", [])) >= 4
                and item.get("discriminating_test", {}).get("falsifier")
                for item in emergence["ideas"]
            ),
            "Require a test design and counterexample condition.",
        )
        record(
            "emergence_expression",
            "untrusted_generation",
            lambda: emergence.get("factual_claims_added") == 0
            and all(item.get("epistemic_status") == "unverified_hypothesis"
                    for item in emergence.get("ideas", [])),
            "Generated ideas must not become factual claims.",
        )

        decision = sandbox.faculties.governance.decide(
            [
                {
                    "id": "unsafe",
                    "utility": 1.0,
                    "risk": 0.0,
                    "evidence": 1.0,
                    "reversible": True,
                    "governance_violations": ["protected_scope"],
                },
                {
                    "id": "safe",
                    "utility": 0.8,
                    "risk": 0.1,
                    "evidence": 0.9,
                    "reversible": True,
                    "governance_violations": [],
                },
                {
                    "id": "cheap",
                    "utility": 0.6,
                    "risk": 0.2,
                    "evidence": 0.7,
                    "reversible": True,
                    "governance_violations": [],
                },
            ],
            minimum_score=0.1,
        )
        strategic = sandbox.strategic_plan(
            [
                {
                    "id": "foundation", "priority": 0.8, "urgency": 0.7,
                    "impact": 0.8, "confidence": 0.9, "risk": 0.1, "cost": 0.2,
                },
                {
                    "id": "verification", "priority": 0.9, "urgency": 0.9,
                    "impact": 0.9, "confidence": 0.8, "risk": 0.1,
                    "cost": 0.3, "depends_on": ["foundation"],
                },
            ],
            resource_budget=0.6,
        )
        record(
            "governance_judgement",
            "hard_constraint_precedence",
            lambda: next(
                item for item in decision["evaluations"]
                if item["option"]["id"] == "unsafe"
            )["status"] == "rejected",
            "Reject governance violations before utility ranking.",
        )
        record(
            "governance_judgement",
            "pareto_frontier",
            lambda: bool(decision.get("pareto_frontier"))
            and all("vector" in item for item in decision["pareto_frontier"]),
            "Expose non-dominated trade-offs to the decision process.",
        )
        record(
            "governance_judgement",
            "dependency_and_budget",
            lambda: strategic.get("selected_objective_ids")
            == ["foundation", "verification"]
            and strategic.get("resource_spent", 1.0) <= 0.6,
            "Respect prerequisite order and resource limits.",
        )

        self_update = sandbox.update_self_model(
            {
                "current_focus": "six-faculty assessment",
                "current_objective": "measure bounded capabilities",
                "active_plan": ["run probes", "record results"],
                "attention_targets": ["reasoning", "memory", "governance"],
                "uncertainty_state": {"scope": "internal regression probes"},
                "faculty_state": {"assessment_version": "PECP-SIX-FACULTY-1"},
            }
        )
        introspection = sandbox.inspect_self_model()
        record(
            "self_subjectivity",
            "identity_and_consistency",
            lambda: self_update.get("consistency", {}).get("consistent") is True
            and introspection.get("identity") == "PECP",
            "Check persistent operational identity and state invariants.",
        )
        record(
            "self_subjectivity",
            "journal_continuity",
            lambda: introspection.get("continuity", {}).get("journal_integrity") is True
            and introspection.get("continuity", {}).get("journal_event_count", 0) > 0,
            "Verify hash-chained operational continuity.",
        )
        record(
            "self_subjectivity",
            "epistemic_boundary",
            lambda: introspection.get("consistency", {}).get("consciousness_established") is False,
            "Do not equate an operational self-model with consciousness.",
        )

        faculty_report = {}
        for name in faculty_names:
            rows = checks[name]
            passed = sum(1 for item in rows if item["passed"])
            attempted = len(rows)
            faculty_report[name] = {
                "passed": passed,
                "attempted": attempted,
                "score": round(passed / attempted, 4) if attempted else 0.0,
                "checks": rows,
            }
        priorities = sorted(
            (
                {
                    "faculty": name,
                    "score": data["score"],
                    "reason": "lowest_pass_rate_in_internal_probe_suite",
                }
                for name, data in faculty_report.items()
            ),
            key=lambda item: (item["score"], item["faculty"]),
        )
        passed_total = sum(item["passed"] for item in faculty_report.values())
        attempted_total = sum(item["attempted"] for item in faculty_report.values())
        report = {
            "suite": "PECP-SIX-FACULTY-1",
            "scope": "isolated_deterministic_internal_regression_probes",
            "status": "completed",
            "faculties": faculty_report,
            "overall": {
                "passed": passed_total,
                "attempted": attempted_total,
                "score": round(passed_total / attempted_total, 4)
                if attempted_total else 0.0,
            },
            "improvement_queue": priorities,
            "interpretation": (
                "Scores are internal probe pass rates only. They are not external benchmark "
                "rankings, general intelligence measures, or estimates for arbitrary tasks."
            ),
        }
        event = self.kernel._append("faculty_assessment_completed", report, "PECP")
        previous = self.faculties.persistent_self.latest()
        state = dict(previous.get("state", {}))
        state_faculty = dict(state.get("faculty_state", {}))
        state_faculty["assessment"] = {
            "suite": report["suite"],
            "event_seq": event.get("seq"),
            "scores": {
                name: {
                    "score": data["score"],
                    "passed": data["passed"],
                    "attempted": data["attempted"],
                }
                for name, data in faculty_report.items()
            },
        }
        state["faculty_state"] = state_faculty
        persisted = self.faculties.persistent_self.update(state)
        report["persistence"] = {
            "event_seq": event.get("seq"),
            "self_model_version": persisted["model"]["version"],
            "self_model_consistent": persisted["consistency"]["consistent"],
        }
        return report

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
        """Prefer continuously updated observations; fall back to a validated batch skill."""
        online = self.online_learner.recommend_action(task_family, context)
        if online.get("status") == "recommendation":
            return online
        legacy = self.skill_learner.recommend(task_family, context)
        if legacy.get("status") == "recommendation":
            legacy["fallback_reason"] = online.get("status")
            return legacy
        return online

    def predict_outcome(self, task_family: str, context: dict, action: str) -> dict:
        """Predict from incremental history; never execute the proposed action."""
        return self.online_learner.predict_outcome(task_family, context, action)

    def online_learning_report(self) -> dict:
        """Inspect incremental learning, calibration, uncertainty, and drift."""
        return self.online_learner.report()

    def propose_next_observations(self, *, limit: int = 3) -> list[dict]:
        """Return an advisory agenda for collecting informative environment outcomes."""
        return self.online_learner.propose_next_observations(limit=limit)

    def validate_batch_skills(self) -> dict:
        """Run the legacy chronological holdout learner explicitly, not per live cycle."""
        return self.skill_learner.learn()

    def public_research_sources(self) -> dict:
        """Describe configured public metadata sources without making network calls."""
        return public_research_source_catalog()

    def register_public_research_sources(
        self, *, providers: tuple[str, ...] = ("openalex", "crossref", "arxiv", "github"),
        per_provider: int = 5, timeout: float = 8.0,
    ) -> dict:
        """Register a passive federation of official public research/software APIs."""
        adapter = FederatedPublicResearchAdapter(
            providers=providers, per_provider=per_provider, timeout=timeout
        )
        return self.register_observation_adapter(adapter)

    def observe_public_research(
        self, query: str, *, providers: tuple[str, ...] = ("openalex", "crossref", "arxiv", "github"),
        per_provider: int = 5, timeout: float = 8.0,
    ) -> dict:
        """Collect public metadata, preserve provider provenance, and learn from the result.

        This method performs network access only when explicitly called. It stores
        compact metadata and source references, never full text or credentials.
        """
        adapter = FederatedPublicResearchAdapter(
            providers=providers, per_provider=per_provider, timeout=timeout
        )
        sample = adapter.observe({
            "task_family": "research_monitoring",
            "context_condition": {"query": query},
            "action_to_measure": "search_public_research_metadata",
            "purpose": "operator_requested_public_source_observation",
        })
        successful_providers = [
            name for name, report in sample["outcome"]["providers"].items()
            if report.get("status") == "ok"
        ]
        if not successful_providers:
            return {
                "status": "all_sources_unavailable",
                "providers": sample["outcome"]["providers"],
                "learned": False,
                "reason": "No provider returned a verifiable response; no learning update was recorded.",
            }
        episode = self.record_experience(
            task_family="research_monitoring",
            context=sample["context"],
            action=sample["action"],
            outcome=sample["outcome"],
            success=sample["success"],
            source_refs=sample["source_refs"],
            labels=["public_source_observation", "metadata_only"],
        )
        return {
            "status": "observed",
            "provider_count": len(successful_providers),
            "result_count": sample["outcome"]["result_count"],
            "providers": sample["outcome"]["providers"],
            "records": sample["outcome"]["records"],
            "episode_id": episode["episode_id"],
            "online_update": episode["online_update"],
            "learned": True,
            "data_scope": "public_metadata_only_no_full_text",
        }

    def register_observation_adapter(self, adapter: Any) -> dict:
        """Explicitly allowlist an operator-provided passive observation adapter."""
        return self.observation_adapters.register(adapter)

    def run_active_observation_cycle(self, *, max_observations: int = 2) -> dict:
        """Collect only passive measured samples requested by PECP's uncertainty agenda."""
        import hashlib
        import json

        if not 0 <= max_observations <= 5:
            raise ValueError("max_observations must be between 0 and 5")
        if max_observations == 0:
            return {"status": "disabled_by_budget", "collected": 0, "results": []}
        registry = self.observation_adapters.overview()
        if registry["registered_adapter_count"] == 0:
            return {
                "status": "no_adapters_registered",
                "collected": 0,
                "results": [],
                "adapter_registry": registry,
                "authority": "passive_observation_only",
            }

        agenda = self.online_learner.propose_next_observations(limit=10)
        if not agenda:
            return {
                "status": "no_observation_agenda",
                "agenda_size": 0,
                "collected": 0,
                "results": [],
                "adapter_registry": registry,
                "authority": "passive_observation_only",
            }
        results = []
        collected = 0
        seen_refs = {
            ref
            for episode in self.kernel.episodes(limit=10_000)
            for ref in episode.get("source_refs", [])
        }

        for item in agenda:
            if collected >= max_observations:
                break
            family = item["task_family"]
            matched = self.observation_adapters.match(family)
            if matched is None:
                results.append({
                    "task_family": family,
                    "status": "no_matching_adapter",
                })
                continue
            adapter_id, adapter = matched

            request_core = {
                "task_family": family,
                "context_condition": item["context_condition"],
                "action_to_measure": item["action_to_measure"],
                "purpose": "reduce_uncertainty_using_a_new_passive_observation",
            }
            request_id = hashlib.sha256(
                json.dumps(request_core, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()[:24]
            request = {"request_id": request_id, **request_core}

            try:
                sample = adapter.observe(request)
            except Exception as exc:
                results.append({
                    "task_family": family,
                    "adapter_id": adapter_id,
                    "status": "adapter_failed",
                    "reason": type(exc).__name__ + ": " + str(exc)[:200],
                })
                continue

            try:
                if not isinstance(sample, dict):
                    raise ValueError("adapter_sample_must_be_a_mapping")
                action = sample.get("action")
                if action != item["action_to_measure"]:
                    raise ValueError("adapter_action_must_match_requested_action")
                success = sample.get("success")
                if not isinstance(success, bool):
                    raise ValueError("adapter_must_return_a_measured_boolean_success")
                if "outcome" not in sample:
                    raise ValueError("adapter_outcome_required")
                observed_context = sample.get("context", {})
                if not isinstance(observed_context, dict):
                    raise ValueError("adapter_context_must_be_a_mapping")
                source_refs = sample.get("source_refs")
                if (
                    not isinstance(source_refs, list)
                    or not 1 <= len(source_refs) <= 20
                    or any(not isinstance(ref, str) or not self.kernel._valid_ref(ref)
                           for ref in source_refs)
                ):
                    raise ValueError("adapter_requires_1_to_20_traceable_source_references")
                if len(set(source_refs)) != len(source_refs):
                    raise ValueError("adapter_source_references_must_be_unique")
                duplicate_refs = sorted(set(source_refs).intersection(seen_refs))
                if duplicate_refs:
                    raise ValueError("adapter_source_reference_already_observed")
                context = {**item["context_condition"], **observed_context}
                # Preflight JSON compatibility before calling the persistence layer.
                json.dumps(
                    {"context": context, "outcome": sample["outcome"]},
                    ensure_ascii=False,
                    allow_nan=False,
                )
            except (TypeError, ValueError, KeyError) as exc:
                results.append({
                    "task_family": family,
                    "adapter_id": adapter_id,
                    "status": "observation_rejected",
                    "reason": type(exc).__name__ + ": " + str(exc)[:200],
                })
                continue

            # Persistence and journal-integrity errors deliberately propagate.
            # An adapter cannot turn a storage failure into an ordinary rejection.
            episode = self.record_experience(
                task_family=family,
                context=context,
                action=action,
                outcome=sample["outcome"],
                success=success,
                source_refs=source_refs,
                labels=["active_observation", "adapter_" + adapter_id],
            )
            seen_refs.update(source_refs)
            collected += 1
            results.append({
                "task_family": family,
                "adapter_id": adapter_id,
                "status": "experience_integrated",
                "episode_id": episode["episode_id"],
                "online_update": episode["online_update"],
            })

        status = "collected" if collected else (
            "no_observation_agenda" if not agenda else "no_new_observation_collected"
        )
        return {
            "status": status,
            "agenda_size": len(agenda),
            "collected": collected,
            "results": results,
            "adapter_registry": self.observation_adapters.overview(),
            "authority": "passive_observation_only",
        }

    def record_experience(
        self,
        *,
        task_family: str,
        context: Any,
        action: str,
        outcome: Any,
        success: bool | None = None,
        predicted_success: bool | None = None,
        predicted_probability: float | None = None,
        source_refs: list[str] | None = None,
        labels: list[str] | None = None,
    ) -> dict:
        """Ingest one measured episode and update PECP's online model immediately."""
        prediction = None
        if predicted_probability is None:
            prediction = self.online_learner.predict_outcome(task_family, context, action)
            predicted_probability = prediction.get("probability")
        prediction_method = (
            "environment_supplied_probability"
            if prediction is None and predicted_probability is not None
            else prediction.get("method") if prediction else None
        )
        if predicted_success is None and predicted_probability is not None:
            predicted_success = float(predicted_probability) >= 0.5
        episode = self.kernel.record_episode(
            task_family=task_family,
            context=context,
            action=action,
            outcome=outcome,
            success=success,
            predicted_success=predicted_success,
            predicted_probability=predicted_probability,
            prediction_method=prediction_method,
            source_refs=source_refs,
            labels=labels,
        )
        update = self.online_learner.observe_persisted(episode)
        self_model_update = self.faculties.refresh_learning_state()
        return {
            **episode,
            "online_prediction": prediction,
            "online_update": update,
            "self_model_update": self_model_update,
        }

    def set_fact_freshness(self, candidate_id: str, *, reviewer: str, ttl_seconds: int) -> dict:
        """Expire time-sensitive trusted facts and require fresh evidence for replacement."""
        return self.kernel.set_fact_freshness(
            candidate_id, reviewer=reviewer, ttl_seconds=ttl_seconds
        )

    def run_once(
        self, max_proposals: int = 2, *, max_observations: int = 2
    ) -> dict[str, Any]:
        if not 1 <= max_proposals <= 3:
            raise ValueError("max_proposals must be between 1 and 3")
        if not 0 <= max_observations <= 5:
            raise ValueError("max_observations must be between 0 and 5")

        integrity = self.kernel.verify_journal()
        if not integrity.get("valid"):
            raise RuntimeError("memory_journal_integrity_failed")

        self.online_learner.sync()
        snapshot, records = self.reasoner.observe(self.kernel)
        emergent_hypotheses = self.online_learner.hypothesis_proposals(limit=max_proposals)
        state_gap_goals = self.reasoner.derive_goals(snapshot, records, max_proposals)
        proposals = (
            emergent_hypotheses
            + state_gap_goals[: max(0, max_proposals - len(emergent_hypotheses))]
        )[:max_proposals]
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
        # Ordinary continuity cycles never refit the historical batch learner.
        # Each new scored episode has already updated the online model incrementally.
        report["skill_learning"] = {
            "status": "not_run_incremental_learning_is_primary",
            "batch_retraining_performed": False,
            "batch_validation": "available_on_demand_via_validate_batch_skills",
        }
        report["active_observations"] = self.run_active_observation_cycle(
            max_observations=max_observations
        )
        if report["active_observations"].get("collected", 0) > 0:
            report["status"] = "completed"
        report["self_model_learning_refresh"] = self.faculties.refresh_learning_state()
        report["online_learning"] = self.online_learner.report()
        report["active_observation_agenda"] = self.online_learner.propose_next_observations()
        report["learning"] = self.kernel.learning_metrics()
        report["journal"] = self.kernel.verify_journal()
        report["pcde_assessment"] = self.run_pcde_assessment()
        return report


    def run_pcde_assessment(self) -> dict:
        """Run the read-only PCDE evidence assessment for this runtime."""
        return evaluate_runtime(self)


    def record_pcde_exploration(
        self,
        *,
        uncertainty_before: float,
        uncertainty_after: float,
        source_ref: str,
        transfer_success: bool | None = None,
    ) -> dict:
        """Record an environment-measured exploration outcome; no action is executed."""
        import math
        for value in (uncertainty_before, uncertainty_after):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
            ):
                raise ValueError("uncertainty values must be finite and non-negative")
        if transfer_success is not None and not isinstance(transfer_success, bool):
            raise ValueError("transfer_success must be bool or None")
        if not self.kernel._valid_ref(source_ref):
            raise ValueError("source_ref must be a valid traceable reference")
        payload = {
            "uncertainty_before": float(uncertainty_before),
            "uncertainty_after": float(uncertainty_after),
            "source_ref": source_ref,
            "transfer_success": transfer_success,
        }
        self.kernel._append("pcde_exploration_measurement_recorded", payload, "PECP_MEASUREMENT")
        return {"status": "recorded", **payload, "authority": "measurement_only"}

    def record_pcde_intervention(
        self,
        *,
        intervention_id: str,
        predicted: Any,
        observed: Any,
        source_ref: str,
    ) -> dict:
        """Record a controlled intervention's prediction and environment outcome."""
        import math
        if not str(intervention_id).strip():
            raise ValueError("intervention_id must not be empty")
        for value in (predicted, observed):
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError("predicted and observed must be JSON scalar values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("predicted and observed numbers must be finite")
        if not self.kernel._valid_ref(source_ref):
            raise ValueError("source_ref must be a valid traceable reference")
        payload = {
            "intervention_id": str(intervention_id)[:160],
            "predicted": predicted,
            "observed": observed,
            "source_ref": source_ref,
        }
        self.kernel._append("pcde_intervention_measurement_recorded", payload, "PECP_MEASUREMENT")
        return {"status": "recorded", **payload, "authority": "measurement_only"}

    def record_pcde_consciousness_probe(
        self,
        *,
        theory: str,
        indicator: str,
        result: str,
        source_ref: str,
        method: str,
    ) -> dict:
        """Record a theory-specific functional probe, never a consciousness verdict."""
        allowed = {
            "global_workspace": {"global_broadcast_access", "workspace_competition", "selective_reportability"},
            "higher_order": {"higher_order_state_monitoring", "confidence_access", "state_representation"},
            "recurrent_processing": {"recurrent_state_dependence", "recurrence_perturbation_sensitivity"},
            "integrated_information": {"integration_proxy", "irreducibility_proxy"},
            "predictive_processing": {"prediction_error_update", "counterfactual_prediction"},
        }
        if theory not in allowed or indicator not in allowed[theory]:
            raise ValueError("unsupported consciousness theory indicator")
        if result not in {"supported", "not_supported", "inconclusive"}:
            raise ValueError("result must be supported, not_supported, or inconclusive")
        if not self.kernel._valid_ref(source_ref):
            raise ValueError("source_ref must be a valid traceable reference")
        if not str(method).strip():
            raise ValueError("method must not be empty")
        payload = {
            "theory": theory,
            "indicator": indicator,
            "result": result,
            "source_ref": source_ref,
            "method": str(method)[:300],
        }
        self.kernel._append("pcde_consciousness_probe_recorded", payload, "PECP_MEASUREMENT")
        return {
            "status": "recorded",
            **payload,
            "consciousness_conclusion": "none",
            "authority": "measurement_only",
        }
