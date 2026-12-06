from pecp.runtime import PECPRuntime


def _record(runtime, action, success, index):
    runtime.record_experience(
        task_family="service_quality",
        context={"region": "north", "load": "high"},
        action=action,
        outcome={"request_index": index},
        success=success,
        source_refs=[f"observation://faculty/service-quality/{index}"],
    )


def test_online_learning_flows_into_all_six_faculties_and_self_model(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    for index in range(5):
        _record(runtime, "conservative", True, f"c-{index}")
        _record(runtime, "aggressive", False, f"a-{index}")

    result = runtime.think(
        "solve: 2*x + 3 = 7",
        context={"task_family": "service_quality", "goals": ["improve reliable decisions"]},
        session_id="faculty-online-learning",
    )
    faculties = result["six_faculties"]
    learning = faculties["knowledge_memory"]["online_experience_model"]

    assert learning["learning_mode"] == "incremental_event_sourced_updates"
    assert learning["scored_episodes"] == 10
    assert learning["task_family_count"] == 1
    assert learning["retraining_required_for_observed_outcomes"] is False
    assert "observation_agenda" in faculties["emergence_expression"]
    assert faculties["emergence_expression"]["agenda_authority"] == "measurement_request_only_no_action_execution"
    assert faculties["governance_judgement"]["recommendations_are_advisory"] is True
    assert "online_learning" in faculties["governance_judgement"]["metacognition"]

    self_update = faculties["self_subjectivity"]["self_model_update"]
    self_learning = self_update["model"]["state"]["faculty_state"]["experience_learning"]
    assert self_learning["scored_episodes"] == 10
    assert self_learning["learning_mode"] == "incremental_event_sourced_updates"

    cycle_learning = result["cognitive_cycle"]["online_learning"]
    assert cycle_learning["scored_episodes"] == 10
    assert cycle_learning["observation_agenda_count"] >= 1
    assert any(
        item["action"] == "collect_independent_observations"
        for item in result["cognitive_cycle"]["next_actions"]
    )


def test_drift_is_visible_to_governance_and_causes_a_next_action(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    for index in range(12):
        _record(runtime, "adapt", True, f"before-{index}")
    for index in range(12):
        _record(runtime, "adapt", False, f"after-{index}")

    result = runtime.think("Review the recent service outcomes.", session_id="drift-review")
    governance = result["six_faculties"]["governance_judgement"]
    assert governance["drift_signals"]
    actions = result["cognitive_cycle"]["next_actions"]
    assert any(
        item["action"] == "suspend_drifted_recommendations_and_investigate"
        for item in actions
    )


def test_self_model_learning_refresh_is_idempotent(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _record(runtime, "observe", True, 1)

    first = runtime.faculties.refresh_learning_state()
    second = runtime.faculties.refresh_learning_state()

    assert first["status"] == "unchanged"
    assert second["status"] == "unchanged"
