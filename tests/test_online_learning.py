from pecp.runtime import PECPRuntime
from pecp.online_learning import IncrementalExperienceLearner
from pecp.continuity import ContinuityMemoryKernel


def _record(runtime, family, condition, action, success, index):
    return runtime.record_experience(
        task_family=family,
        context={"condition": condition, "case_id": f"{family}-{index}"},
        action=action,
        outcome={"measured": success},
        success=success,
        source_refs=[f"observation://online/{family}/{index}"],
    )


def test_incremental_model_learns_without_expected_action_labels_and_survives_restart(tmp_path):
    path = tmp_path / "memory.jsonl"
    runtime = PECPRuntime(str(path))

    for index in range(8):
        _record(runtime, "navigation", "wet", "slow", True, f"s{index}")
        _record(runtime, "navigation", "wet", "fast", False, f"f{index}")

    recommendation = runtime.recommend_action("navigation", {"condition": "wet"})
    assert recommendation["status"] == "recommendation"
    assert recommendation["action"] == "slow"
    assert recommendation["authority"] == "recommendation_only"
    assert recommendation["interpretation"] == "observational_association_not_causal_proof"

    restarted = PECPRuntime(str(path))
    after_restart = restarted.recommend_action("navigation", {"condition": "wet"})
    assert after_restart["status"] == "recommendation"
    assert after_restart["action"] == "slow"

    report = restarted.online_learning_report()
    assert report["learning_mode"] == "incremental_event_sourced_updates"
    assert report["model_weight_retraining_required"] is False
    assert report["episodes_seen"] == 16
    assert report["scored_episodes"] == 16
    assert report["probabilistic_prediction_count"] > 0
    assert isinstance(report["brier_score"], float)


def test_first_experience_is_not_used_to_predict_itself(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    episode = _record(runtime, "formatting", "short", "compact", True, 1)

    assert episode["online_prediction"]["status"] == "insufficient_data"
    assert episode["predicted_probability"] is None
    assert episode["online_update"]["status"] == "incrementally_updated"

    prediction = runtime.predict_outcome("formatting", {"condition": "short"}, "compact")
    assert prediction["status"] == "insufficient_data"


def test_online_recommendation_abstains_without_comparable_actions(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    for index in range(8):
        _record(runtime, "single_action", "stable", "continue", True, index)

    result = runtime.recommend_action("single_action", {"condition": "stable"})
    assert result["status"] == "insufficient_comparative_evidence"
    assert result["action"] is None


def test_self_generated_hypotheses_are_observational_and_falsifiable(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    for index in range(6):
        kernel.record_episode(
            task_family="diagnostics",
            context={"condition": "stable", "case_id": f"s-{index}"},
            action="inspect",
            outcome={"measured": True},
            success=True,
            source_refs=[f"observation://hypothesis/stable/{index}"],
        )
        kernel.record_episode(
            task_family="diagnostics",
            context={"condition": "unstable", "case_id": f"u-{index}"},
            action="inspect",
            outcome={"measured": False},
            success=False,
            source_refs=[f"observation://hypothesis/unstable/{index}"],
        )

    learner = IncrementalExperienceLearner(kernel)
    proposals = learner.hypothesis_proposals(limit=5)

    assert len(proposals) == 2
    assert all(item["kind"] == "hypothesis" for item in proposals)
    assert all(item["scope"] == "test_plan" for item in proposals)
    assert all("observational association" in item["content"] for item in proposals)
    assert all(item["validation_plan"] and item["acceptance_criteria"] for item in proposals)
    assert all(
        item["provenance"]["epistemic_status"] == "unverified_observational_hypothesis"
        for item in proposals
    )


def test_possible_action_drift_forces_abstention(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    for index in range(12):
        _record(runtime, "changing_environment", "same", "adapt", True, f"before-{index}")
    for index in range(12):
        _record(runtime, "changing_environment", "same", "adapt", False, f"after-{index}")

    report = runtime.online_learning_report()
    assert report["drift_signals"]
    result = runtime.recommend_action("changing_environment", {"condition": "same"})
    assert result["status"] == "abstain_drift_detected"
    assert result["action"] is None


def test_prediction_probability_is_validated_and_scored(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    kernel.record_episode(
        task_family="calibration",
        context={"mode": "test"},
        action="estimate",
        outcome={"value": 1},
        success=True,
        predicted_probability=0.8,
        prediction_method="test_fixture",
        source_refs=["observation://calibration/1"],
    )
    metrics = kernel.learning_metrics()
    assert metrics["probabilistic_prediction_count"] == 1
    assert metrics["brier_score"] == 0.04
    try:
        kernel.record_episode(
            task_family="calibration",
            context={"mode": "test"},
            action="estimate",
            outcome={},
            success=True,
            predicted_probability=1.1,
        )
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)
    else:
        raise AssertionError("out-of-range probability was accepted")


def test_runtime_cycle_does_not_run_batch_skill_mining(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    report = runtime.run_once()
    assert report["skill_learning"]["batch_retraining_performed"] is False
    assert report["online_learning"]["learning_mode"] == "incremental_event_sourced_updates"
