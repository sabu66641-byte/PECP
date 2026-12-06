from pecp.faculties import CognitiveArchitecture, GovernanceMetacognition, ThoughtReasoning
from pecp.runtime import PECPRuntime


def test_bounded_arithmetic_and_arbitrary_code_rejection():
    engine = ThoughtReasoning()
    assert engine.calculate("2 + 3 * 4")["value"] == 14
    assert engine.calculate("x ** 2", {"x": 5})["value"] == 25
    blocked = engine.calculate("__import__('os').system('echo unsafe')")
    assert blocked["status"] == "unsupported_or_invalid"


def test_propositional_logic_truth_table_and_counterexample():
    engine = ThoughtReasoning()
    tautology = engine.truth_table("A → A")
    assert tautology["classification"] == "tautology"
    assert len(tautology["rows"]) == 2

    contingent = engine.truth_table("A ∧ B")
    assert contingent["classification"] == "contingent"
    assert contingent["counterexample"] is not None


def test_forward_inference_and_contradiction_detection():
    result = ThoughtReasoning().infer(
        ["rain", "wet_ground"],
        [
            {"if": ["rain", "wet_ground"], "then": "slippery"},
            {"if": ["slippery"], "then": "slow_down"},
        ],
    )
    assert result["status"] == "inferred"
    assert "slow_down" in result["all_facts"]

    conflict = ThoughtReasoning().infer(
        ["safe", "not safe"],
        [],
    )
    assert conflict["status"] == "contradiction_detected"


def test_dependency_plan_is_ordered_and_cycles_are_blocked():
    engine = ThoughtReasoning()
    plan = engine.plan([
        {"id": "verify", "depends_on": ["implement"]},
        {"id": "implement", "depends_on": []},
        {"id": "release", "depends_on": ["verify"]},
    ])
    assert plan["status"] == "planned"
    assert [item["id"] for item in plan["ordered_steps"]] == [
        "implement", "verify", "release"
    ]

    cycle = engine.plan([
        {"id": "a", "depends_on": ["b"]},
        {"id": "b", "depends_on": ["a"]},
    ])
    assert cycle["status"] == "blocked"


def test_six_faculties_share_memory_and_runtime(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    runtime.record_experience(
        task_family="route_planning",
        context={"surface": "wet", "environment": "rain"},
        action="slow_down",
        outcome={"result": "safe_arrival"},
        success=True,
        source_refs=["observation://route/1"],
    )

    report = runtime.think("route planning on wet surface")
    faculties = report["six_faculties"]
    assert faculties["knowledge_memory"]["result_count"] >= 1
    assert faculties["emergence_expression"]["status"] == "generated"
    assert faculties["governance_judgement"]["metacognition"]["calibration_status"] == "uncalibrated_heuristic"
    self_model = faculties["self_subjectivity"]["self_model"]
    assert self_model["identity"] == "PECP"
    assert self_model["affect_state"]["felt_emotion_claimed"] is False
    assert set(faculties) == {
        "thought_reasoning", "understanding_reading", "knowledge_memory",
        "emergence_expression", "governance_judgement", "self_subjectivity",
    }


def test_text_reading_abstraction_and_affect_are_tentative(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    reading = runtime.faculties.reader.understand(
        "PECP learns from evidence. PECP checks evidence before accepting a claim."
    )
    assert reading["status"] == "analysed"
    assert reading["sentence_count"] == 2
    assert reading["abstraction"]["repeated_features"]
    appraisal = runtime.faculties.reader.appraise_affect("私は不安で悲しいです")
    assert appraisal["status"] == "weak_lexical_appraisal"
    assert appraisal["interpretation"] == "textual_signal_only_not_a_felt_emotion"


def test_metacognition_does_not_confuse_sources_with_truth():
    estimate = GovernanceMetacognition.estimate_confidence(
        evidence_refs=["https://example.org/source"],
        independent_checks=0,
        sample_count=1,
    )
    assert estimate["calibration_status"] == "uncalibrated_heuristic"
    assert "not a probability" in estimate["warning"]


def test_decision_gate_enforces_hard_constraints_before_utility():
    result = GovernanceMetacognition.decide([
        {"id": "fast", "utility": 1.0, "risk": 0.0, "evidence": 1.0,
         "reversible": True, "governance_violations": ["protected_scope"]},
        {"id": "safe", "utility": 0.8, "risk": 0.1, "evidence": 0.9,
         "reversible": True, "governance_violations": []},
    ])
    assert result["status"] == "selected"
    assert result["selected"]["option"]["id"] == "safe"
    assert result["evaluations"][0]["status"] == "rejected"


def test_faculty_overview_reports_bounded_implementation_and_not_consciousness(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    overview = runtime.cognitive_overview()
    assert overview["architecture"] == "PECP_UNIFIED_SIX_FACULTIES"
    assert len(overview["faculties"]) == 6
    assert all(item["status"] == "implemented_bounded" for item in overview["faculties"].values())
    assert "phenomenal consciousness" in overview["not_claimed"]


def test_governance_exposes_pareto_incomparable_options_and_rejects_bad_scores():
    result = GovernanceMetacognition.decide(
        [
            {"id": "high_utility", "utility": 0.9, "risk": 0.3, "evidence": 0.6, "reversible": True},
            {"id": "high_evidence", "utility": 0.6, "risk": 0.1, "evidence": 0.95, "reversible": True},
            {"id": "dominated", "utility": 0.5, "risk": 0.4, "evidence": 0.4, "reversible": False},
            {"id": "invalid", "utility": "not-a-number", "risk": 0.0, "evidence": 1.0, "reversible": True},
        ],
        minimum_score=0.0,
    )
    frontier = {item["id"] for item in result["pareto_frontier"]}
    assert "high_utility" in frontier
    assert "high_evidence" in frontier
    assert "dominated" not in frontier
    invalid = next(item for item in result["evaluations"] if item["option"]["id"] == "invalid")
    assert invalid["status"] == "rejected"
