from pecp.continuity import ContinuityMemoryKernel
from pecp.learning import SkillLearner
from pecp.runtime import PECPRuntime


def _seed_learnable_family(kernel, count=20):
    for index in range(count):
        wet = index % 2 == 0
        correct = "slow" if wet else "fast"
        kernel.record_episode(
            task_family="route_planning",
            context={
                "surface": "wet" if wet else "dry",
                "load": "heavy" if wet else "light",
                "case_id": f"case-{index}",
            },
            action=correct,
            outcome={
                "success": True,
                "expected_action": correct,
                "expected_action_ref": f"observation://benchmark/route-{index}",
                "route_completed": True,
            },
            success=True,
            predicted_success=True,
            source_refs=[f"observation://benchmark/route-{index}"],
        )


def test_discovers_patterns_and_learns_a_reusable_skill_on_future_cases(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    _seed_learnable_family(kernel)
    learner = SkillLearner(kernel)

    result = learner.learn()

    assert result["skills_learned"] == 1
    family = result["results"][0]
    assert family["status"] == "skill_learned"
    assert family["evaluation"]["baseline_accuracy"] == 0.5
    assert family["evaluation"]["learned_policy_accuracy"] == 1.0
    assert family["evaluation"]["absolute_improvement"] == 0.5
    assert family["evaluation"]["expected_action_used_for_training"] is False
    assert any(
        item["pattern_type"] == "reliable_success_condition"
        for item in family["patterns_discovered"]
    )

    wet = learner.recommend(
        "route_planning", {"surface": "wet", "load": "heavy", "case_id": "never-seen"}
    )
    dry = learner.recommend(
        "route_planning", {"surface": "dry", "load": "light", "case_id": "also-new"}
    )
    assert wet["action"] == "slow"
    assert dry["action"] == "fast"
    assert wet["source"] == "learned_rule"


def test_learned_skill_survives_restart_and_does_not_duplicate(tmp_path):
    path = tmp_path / "memory.jsonl"
    kernel = ContinuityMemoryKernel(path)
    _seed_learnable_family(kernel)
    first = SkillLearner(kernel).learn()
    assert first["skills_learned"] == 1

    restarted_kernel = ContinuityMemoryKernel(path)
    restarted = SkillLearner(restarted_kernel)
    assert restarted.recommend("route_planning", {"surface": "wet"})["action"] == "slow"
    second = restarted.learn()
    assert second["skills_learned"] == 0
    assert second["results"][0]["status"] == "already_learned"


def test_does_not_claim_improvement_without_environment_ground_truth(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    for index in range(20):
        kernel.record_episode(
            task_family="opaque_task",
            context={"state": "A" if index % 2 == 0 else "B"},
            action="try",
            outcome={"result": "ok"},
            success=True,
            source_refs=[f"observation://opaque/{index}"],
        )

    result = SkillLearner(kernel).learn()
    assert result["results"][0]["status"] == "unverifiable"
    assert result["validated_skill_count"] == 0


def test_does_not_promote_rules_that_fail_held_out_comparison(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    for index in range(20):
        context = {"surface": "wet" if index % 2 == 0 else "dry"}
        action = "slow" if index % 2 == 0 else "fast"
        expected = "fast" if index % 2 == 0 else "slow"
        kernel.record_episode(
            task_family="misleading_task",
            context=context,
            action=action,
            outcome={
                "expected_action": expected,
                "expected_action_ref": f"observation://misleading/{index}",
            },
            success=True,
            source_refs=[f"observation://misleading/{index}"],
        )

    result = SkillLearner(kernel).learn()
    assert result["results"][0]["status"] == "not_improved"
    assert result["validated_skill_count"] == 0


def test_requires_minimum_train_and_holdout_samples(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    _seed_learnable_family(kernel, count=8)
    result = SkillLearner(kernel).learn()
    assert result["results"][0]["status"] == "insufficient_data"


def test_ignores_identifiers_when_discovering_patterns(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    _seed_learnable_family(kernel)
    learner = SkillLearner(kernel)
    result = learner.learn()
    assert result["skills_learned"] == 1
    policy = learner.latest_skills()["route_planning"]
    assert all(rule["feature"] != "case_id" for rule in policy["rules"])


def test_reports_recurring_failure_conditions(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    for index in range(20):
        risky = index % 2 == 0
        kernel.record_episode(
            task_family="safety_checks",
            context={"condition": "unstable" if risky else "stable"},
            action="proceed",
            outcome={
                "expected_action": "stop" if risky else "proceed",
                "expected_action_ref": f"observation://safety/{index}",
            },
            success=not risky,
            source_refs=[f"observation://safety/{index}"],
        )
    result = SkillLearner(kernel).learn()
    family = result["results"][0]
    assert any(
        item["pattern_type"] == "recurring_failure_condition"
        and item["value"] == "unstable"
        for item in family["patterns_discovered"]
    )


def test_runtime_exposes_learned_skill_recommendation(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed_learnable_family(runtime.kernel)
    result = runtime.run_once()
    assert result["skill_learning"]["batch_retraining_performed"] is False
    # The historical holdout learner remains available as an explicit audit.
    validated = runtime.validate_batch_skills()
    assert validated["skills_learned"] == 1
    recommendation = runtime.recommend_action(
        "route_planning", {"surface": "wet", "load": "heavy"}
    )
    assert recommendation["action"] == "slow"
    assert recommendation["status"] == "recommendation"


def test_suspends_a_skill_after_held_out_performance_regresses(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    _seed_learnable_family(kernel)
    learner = SkillLearner(kernel)
    first = learner.learn()
    assert first["skills_learned"] == 1
    assert learner.recommend("route_planning", {"surface": "wet"})["action"] == "slow"

    # The environment changes: the formerly successful policy is now wrong.
    for index in range(20):
        wet = index % 2 == 0
        expected = "fast" if wet else "slow"
        kernel.record_episode(
            task_family="route_planning",
            context={"surface": "wet" if wet else "dry", "load": "heavy" if wet else "light"},
            action=expected,
            outcome={
                "expected_action": expected,
                "expected_action_ref": f"observation://drift/{index}",
            },
            success=True,
            source_refs=[f"observation://drift/{index}"],
        )

    learner.learn()
    assert learner.recommend("route_planning", {"surface": "wet"})["status"] == "no_validated_skill"
    assert any(
        event["event_type"] == "skill_policy_suspended"
        for event in kernel.read_events()
    )


def test_requires_traceable_ground_truth_reference_for_holdout(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    for index in range(20):
        correct = "left" if index % 2 == 0 else "right"
        kernel.record_episode(
            task_family="missing_ground_truth_ref",
            context={"side": "A" if index % 2 == 0 else "B"},
            action=correct,
            outcome={"expected_action": correct},
            success=True,
            source_refs=[f"observation://unverified/{index}"],
        )
    result = SkillLearner(kernel).learn()
    assert result["results"][0]["status"] == "unverifiable"
    assert result["validated_skill_count"] == 0
