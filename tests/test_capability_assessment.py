from pecp.runtime import PECPRuntime


def test_six_faculty_assessment_runs_in_isolation_and_persists_scores(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    report = runtime.run_capability_assessment()

    expected = {
        "thought_reasoning",
        "understanding_reading",
        "knowledge_memory",
        "emergence_expression",
        "governance_judgement",
        "self_subjectivity",
    }
    assert report["suite"] == "PECP-SIX-FACULTY-1"
    assert report["scope"] == "isolated_deterministic_internal_regression_probes"
    assert set(report["faculties"]) == expected
    assert report["overall"]["attempted"] > 10
    assert 0 <= report["overall"]["score"] <= 1
    assert report["persistence"]["self_model_consistent"] is True

    assert report["overall"]["passed"] == report["overall"]["attempted"]
    assert all(
        item["passed"] == item["attempted"]
        for item in report["faculties"].values()
    )

    state = runtime.inspect_self_model()["internal_state"]["faculty_state"]
    assert state["assessment"]["suite"] == report["suite"]
    assert set(state["assessment"]["scores"]) == expected


def test_next_cognitive_cycle_surfaces_the_measured_weakest_faculty(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    runtime.run_capability_assessment()
    result = runtime.think("通常の観測を続けます。", session_id="after-assessment")
    actions = result["cognitive_cycle"]["next_actions"]
    measured = [
        item for item in actions
        if item["action"] == "prioritize_measured_capability_gap"
    ]
    assert len(measured) == 1
    scores = result["six_faculties"]["self_subjectivity"]["persistent_perspective"][
        "internal_state"
    ]["faculty_state"]["assessment"]["scores"]
    assert measured[0]["faculty"] in scores
