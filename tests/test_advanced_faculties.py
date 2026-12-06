import pytest

from pecp.advanced import (
    FiniteConstraintSolver,
    PolynomialNormalizer,
    ProofKernel,
)
from pecp.runtime import PECPRuntime


def test_exact_polynomial_normalization_and_identity_proof():
    left = PolynomialNormalizer.normalize("x**2 + 2*x + 1")
    right = PolynomialNormalizer.normalize("(x + 1)**2")
    assert left == right

    runtime = PECPRuntime(":memory:")
    result = runtime.prove_arithmetic_identity("x**2 + 2*x + 1", "(x + 1)**2")
    assert result["status"] == "proved"
    assert result["verification"]["valid"] is True


def test_proof_kernel_builds_and_independently_checks_tautology():
    runtime = PECPRuntime(":memory:")
    result = runtime.prove_tautology("(A and B) → A")
    assert result["status"] == "proved"
    independently_checked = runtime.verify_proof(result["proof"])
    assert independently_checked["valid"] is True

    invalid = runtime.prove_tautology("A → B")
    assert invalid["status"] == "not_proved"


def test_proof_kernel_checks_natural_deduction_and_rejects_invalid_steps():
    runtime = PECPRuntime(":memory:")
    p = {"op": "atom", "name": "P", "args": []}
    proof = {
        "rule": "implies_intro",
        "assumption": p,
        "proof": {"rule": "assumption", "formula": p},
    }
    assert runtime.verify_proof(proof)["conclusion"] == {
        "op": "implies", "left": p, "right": p
    }

    with pytest.raises(ValueError, match="assumption_not_in_context"):
        runtime.verify_proof({"rule": "assumption", "formula": p})


def test_mathematical_induction_checks_base_and_successor_proof():
    runtime = PECPRuntime(":memory:")
    body = {"op": "eq", "left": "n + 0", "right": "n"}
    base = {
        "rule": "arith_eq",
        "formula": {"op": "eq", "left": "0 + 0", "right": "0"},
    }
    successor = ProofKernel.substitute_formula(body, "n", "(n + 1)")
    step = {
        "rule": "implies_intro",
        "assumption": body,
        "proof": {"rule": "arith_eq", "formula": successor},
    }
    theorem = {"op": "forall", "var": "n", "domain": "nat", "body": body}
    proved = runtime.prove_by_induction(theorem, base, step)
    assert proved["status"] == "proved"
    assert proved["verification"]["valid"] is True

    invalid = runtime.prove_by_induction(
        theorem,
        {"rule": "arith_eq", "formula": {"op": "eq", "left": "0", "right": "1"}},
        step,
    )
    assert invalid["status"] == "not_proved"


def test_finite_constraint_solver_returns_exhaustive_assignments():
    runtime = PECPRuntime(":memory:")
    result = runtime.solve_constraints(
        {"x": [0, 1, 2, 3], "y": [0, 1, 2, 3]},
        ["x + y == 3", "x < y"],
    )
    assert result["status"] == "solved"
    assert result["exhaustive"] is True
    assert result["solutions"] == [{"x": 0, "y": 3}, {"x": 1, "y": 2}]

    bounded = runtime.solve_constraints(
        {"x": list(range(100)), "y": list(range(100))},
        ["x == y"],
        max_states=1_000,
    )
    assert bounded["status"] == "bounded_out"


def test_long_context_persists_and_resolves_referents_across_restart(tmp_path):
    path = str(tmp_path / "memory.jsonl")
    first = PECPRuntime(path)
    first.think("PStudioの描画エンジンを改善します。", session_id="project")
    first.think("次に長期計画を検証します。", session_id="project")

    restarted = PECPRuntime(path)
    report = restarted.think("それを先にテストしてください。", session_id="project")
    context = report["six_faculties"]["understanding_reading"]["persistent_context"]
    assert context["turn_count"] == 3
    assert context["coreference_hypothesis"]["pronouns_detected"]
    assert context["coreference_hypothesis"]["candidate_antecedents"]
    assert len(context["messages"]) == 3


def test_context_pruning_is_logical_and_keeps_the_audit_journal(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    for index in range(5):
        runtime.think(f"Observation {index} about a persistent system.", session_id="bounded")
    result = runtime.prune_context("bounded", keep_recent=2)
    state = runtime.context_state("bounded")
    assert result["archived_message_count"] == 3
    assert len(state["messages"]) == 2
    assert result["source_history_preserved_in_journal"] is True


def test_hierarchical_memory_consolidation_and_reversible_forgetting(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    for index in range(4):
        runtime.record_experience(
            task_family="symbolic_reasoning",
            context={"domain": "logic", "case": index},
            action="apply_rule",
            outcome={"verified": False},
            success=False,
            source_refs=[f"observation://logic/{index}"],
        )

    hierarchy = runtime.memory_hierarchy()
    assert hierarchy["levels"]["episodic"]["active_count"] == 4
    consolidated = runtime.consolidate_memory(minimum_support=3)
    assert consolidated["status"] == "proposals_created"
    assert consolidated["proposals"][0]["not_a_trusted_fact"] is True

    forgotten = runtime.control_forgetting(max_active_episodes=2)
    assert forgotten["archived_count"] == 2
    assert forgotten["audit_history_deleted"] is False
    assert runtime.memory_hierarchy()["levels"]["episodic"]["active_count"] == 2


def test_concept_formation_and_theory_generation_are_unverified_candidates(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    concept_result = runtime.discover_concepts(
        ["causal model and observation", "causal model and observation", "causal model and prediction"],
        minimum_support=2,
    )
    assert concept_result["status"] == "concept_candidates_created"
    assert all(item["status"] == "candidate_concept" for item in concept_result["concepts"])

    for index in range(4):
        runtime.record_experience(
            task_family="causal_analysis",
            context={"observation": "repeated", "condition": "stable"},
            action="form_hypothesis",
            outcome={"result": index},
            success=index != 0,
            source_refs=[f"observation://causal/{index}"],
        )
    theories = runtime.generate_theories(minimum_support=3)
    assert theories["status"] == "theory_candidates_created"
    assert all(item["status"] == "unverified_theory_candidate" for item in theories["theories"])
    assert all(item["counterexample_condition"] for item in theories["theories"])


def test_strategic_planning_arbitrates_goals_with_dependencies_and_constraints():
    runtime = PECPRuntime(":memory:")
    plan = runtime.strategic_plan(
        [
            {"id": "foundation", "priority": 0.8, "urgency": 0.7, "impact": 0.8,
             "confidence": 0.9, "risk": 0.1, "cost": 0.2},
            {"id": "verification", "priority": 0.9, "urgency": 0.9, "impact": 0.9,
             "confidence": 0.8, "risk": 0.1, "cost": 0.4, "depends_on": ["foundation"]},
            {"id": "unsafe", "priority": 1.0, "urgency": 1.0, "impact": 1.0,
             "confidence": 1.0, "risk": 0.0, "cost": 0.0, "constraints": ["protected"]},
        ],
        resource_budget=0.7,
        blocked_constraints=["protected"],
    )
    assert plan["status"] == "planned"
    assert plan["selected_objective_ids"] == ["foundation", "verification"]
    assert plan["resource_spent"] <= 0.7
    rejected = next(item for item in plan["evaluations"] if item["id"] == "unsafe")
    assert rejected["status"] == "rejected"


def test_forecast_calibration_uses_resolved_outcomes_and_provenance():
    runtime = PECPRuntime(":memory:")
    runtime.record_forecast("f1", 0.8, domain="logic", evidence_refs=["observation://input/1"])
    runtime.resolve_forecast("f1", True, outcome_ref="observation://outcome/1")
    runtime.record_forecast("f2", 0.2, domain="logic")
    runtime.resolve_forecast("f2", False, outcome_ref="observation://outcome/2")
    report = runtime.calibration_report()
    assert report["resolved_forecasts"] == 2
    assert report["brier_score"] == pytest.approx(0.04)
    assert report["expected_calibration_error"] == pytest.approx(0.2)


def test_persistent_self_model_has_first_person_state_and_consistency(tmp_path):
    path = str(tmp_path / "memory.jsonl")
    runtime = PECPRuntime(path)
    updated = runtime.update_self_model({
        "current_focus": "formal proof verification",
        "current_objective": "improve proof soundness",
        "uncertainty_state": {"proof_domain": "bounded"},
        "attention_targets": ["induction"],
    })
    assert updated["consistency"]["consistent"] is True

    restarted = PECPRuntime(path)
    model = restarted.inspect_self_model()
    assert model["identity"] == "PECP"
    assert model["version"] == 1
    assert model["internal_state"]["current_focus"] == "formal proof verification"
    assert model["subjectivity_model"]["type"] == "functional_first_person_state_representation"
    assert model["subjectivity_model"]["phenomenal_experience"] != "established"

    revision = restarted.revise_self_belief(
        "belief-1", "old", "new",
        evidence_refs=["https://example.org/evidence"],
        reason="new independent evidence",
    )
    assert revision["revision"] == 1
    assert revision["status"] == "revised_hypothesis_pending_independent_validation"


def test_invalid_self_model_state_and_unreferenced_belief_revision_are_rejected():
    runtime = PECPRuntime(":memory:")
    with pytest.raises(ValueError, match="unsupported_fields"):
        runtime.update_self_model({"arbitrary_authority": True})
    with pytest.raises(ValueError, match="traceable_evidence"):
        runtime.revise_self_belief("b", "x", "y", evidence_refs=[], reason="no evidence")

def test_exact_linear_equation_solver_handles_rationals_and_degenerate_cases():
    runtime = PECPRuntime(":memory:")
    solved = runtime.solve_linear_equation("2*x + 3 = 7")
    assert solved["status"] == "solved"
    assert solved["solution"] == {"x": 2}
    assert solved["certificate"]["substitution_residual"] == "0"

    rational = runtime.solve_linear_equation("3*x = 1")
    assert rational["solution"] == {"x": "1/3"}
    assert runtime.solve_linear_equation("x + 1 = x + 2")["status"] == "no_solution"
    assert runtime.solve_linear_equation("x + 1 = 1 + x")["status"] == "identity"
    assert runtime.solve_linear_equation("x**2 = 4")["reason"] == "equation_must_be_linear"


def test_integrated_cycle_cross_checks_six_faculties_and_sets_next_actions():
    runtime = PECPRuntime(":memory:")
    report = runtime.think("それを計算してください。", session_id="integrated")
    cycle = report["cognitive_cycle"]
    assert cycle["architecture"] == "integrated_six_faculty_cycle"
    assert len(cycle["faculty_status"]) == 6
    assert any(item["action"] == "resolve_reference" for item in cycle["next_actions"])
    assert any(item["action"] == "seek_independent_evidence" for item in cycle["next_actions"])
    assert cycle["consciousness_status"] == "not_established"


def test_contextual_reading_exposes_semantic_frame_and_similarity():
    runtime = PECPRuntime(":memory:")
    runtime.think("因果モデルの検証を開始します。", session_id="reader")
    report = runtime.think("その検証を続けます。", session_id="reader")
    reader = report["six_faculties"]["understanding_reading"]
    assert "semantic_frame" in reader
    assert reader["contextual_similarity"]["prior_context_available"] is True
    assert "ambiguity_report" in reader


def test_conceptual_memory_retrieval_keeps_candidates_untrusted(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    runtime.discover_concepts(
        ["causal model and observation", "causal model and observation"],
        minimum_support=2,
    )
    result = runtime.faculties.memory.retrieve("causal model", limit=20)
    candidate_rows = [row for row in result["results"] if row["memory_type"] == "candidate_concept"]
    assert candidate_rows
    assert all(row["trusted_fact"] is False for row in candidate_rows)


def test_emergence_analysis_is_scheduled_or_explicit_not_every_turn():
    runtime = PECPRuntime(":memory:")
    first = runtime.think("通常の会話を処理します。", session_id="schedule")
    assert first["six_faculties"]["emergence_expression"]["concept_candidates"]["status"] == "deferred_until_emergence_cycle"

    second = runtime.think("概念化を実行してください。", session_id="schedule")
    assert second["six_faculties"]["emergence_expression"]["concept_candidates"]["status"] in {
        "concept_candidates_created", "no_new_concepts"
    }


def test_bounded_goal_directed_proof_search_synthesizes_and_verifies_proofs():
    runtime = PECPRuntime(":memory:")
    p = {"op": "atom", "name": "P", "args": []}
    q = {"op": "atom", "name": "Q", "args": []}

    identity = runtime.prove_goal({"op": "implies", "left": p, "right": p})
    assert identity["status"] == "proved"
    assert identity["verification"]["valid"] is True

    modus_ponens = runtime.prove_goal(
        q,
        [{"op": "implies", "left": p, "right": q}, p],
    )
    assert modus_ponens["status"] == "proved"
    assert runtime.verify_proof(
        modus_ponens["proof"],
        [{"op": "implies", "left": p, "right": q}, p],
    )["valid"] is True

    conjunct = runtime.prove_goal({"op": "and", "args": [p, q]}, [p, q])
    assert conjunct["status"] == "proved"

    unsupported = runtime.prove_goal(
        {
            "op": "forall",
            "var": "x",
            "domain": "nat",
            "body": {"op": "eq", "left": "x", "right": "x"},
        }
    )
    assert unsupported["status"] == "not_proved"


def test_proof_search_reports_budget_exhaustion_without_claiming_failure():
    runtime = PECPRuntime(":memory:")
    p = {"op": "atom", "name": "P", "args": []}
    bounded = runtime.prove_goal(
        {"op": "implies", "left": p, "right": p},
        max_nodes=1,
    )
    assert bounded["status"] == "bounded_out"
    assert bounded["proof"] is None
