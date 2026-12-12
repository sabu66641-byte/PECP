from pecp.evaluation import PCDEEvaluator, evaluate_runtime
from pecp.runtime import PECPRuntime


def test_pcde_uses_held_out_skill_evidence_and_never_claims_consciousness():
    report = PCDEEvaluator().evaluate(
        skills=[{
            "evaluation": {
                "ground_truth": "environment_supplied_expected_action",
                "expected_action_used_for_training": False,
                "baseline_accuracy": 0.5,
                "learned_policy_accuracy": 0.8,
            }
        }],
        consciousness_probes=[{
            "theory": "global_workspace",
            "indicator": "global_broadcast_access",
            "result": "supported",
            "source_ref": "observation://probe/1",
            "method": "blinded selective-access perturbation",
        }],
        journal_integrity={"valid": True},
    )
    assert report["domains"]["experience_to_capability"]["mean_absolute_gain"] == 0.3
    assert report["domains"]["consciousness_theory_indicators"]["theories"][
        "global_workspace"
    ]["consciousness_conclusion"] == "none"
    assert "proof of phenomenal consciousness" in report["domains"][
        "consciousness_theory_indicators"
    ]["explicit_boundary"]


def test_pcde_calibration_scores_only_traceable_numeric_forecasts():
    report = PCDEEvaluator().evaluate(
        episodes=[
            {"success": True, "predicted_probability": 0.8},
            {"success": False, "predicted_probability": 0.2},
            {"success": True, "predicted_probability": "certain"},
        ],
        journal_integrity={"valid": True},
    )
    calibration = report["domains"]["metacognitive_calibration"]
    assert calibration["sample_count"] == 2
    assert calibration["brier_score"] == 0.04
    assert calibration["expected_calibration_error"] == 0.2


def test_pcde_requires_controlled_interventions_for_world_model_metrics():
    evaluator = PCDEEvaluator()
    observational = evaluator.evaluate(
        episodes=[{"success": True, "predicted_probability": 0.9}],
        journal_integrity={"valid": True},
    )
    assert observational["domains"]["causal_world_model"]["status"] == "not_yet_measurable"

    intervened = evaluator.evaluate(
        interventions=[{
            "intervention_id": "do-temperature-1",
            "predicted": 0.7,
            "observed": 0.6,
            "source_ref": "observation://environment/intervention-1",
        }],
        journal_integrity={"valid": True},
    )
    assert intervened["domains"]["causal_world_model"]["mean_absolute_error"] == 0.1
    assert intervened["domains"]["causal_world_model"]["causal_claim"] == (
        "not_established_by_observational_association"
    )


def test_pcde_measures_exploration_by_information_gain_and_later_transfer():
    report = PCDEEvaluator().evaluate(
        exploration_records=[
            {"uncertainty_before": 0.8, "uncertainty_after": 0.3, "transfer_success": True},
            {"uncertainty_before": 0.5, "uncertainty_after": 0.4, "transfer_success": False},
        ],
        journal_integrity={"valid": True},
    )
    exploration = report["domains"]["exploration_value"]
    assert exploration["mean_uncertainty_reduction"] == 0.3
    assert exploration["held_out_transfer_rate"] == 0.5


def test_runtime_pcde_is_read_only_and_reports_missing_domains(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    runtime.record_experience(
        task_family="calibration",
        context={"case": "one"},
        action="predict",
        outcome={"result": True},
        success=True,
        predicted_probability=0.7,
        source_refs=["observation://pcde/1"],
    )
    before = runtime.kernel.verify_journal()["event_count"]
    report = evaluate_runtime(runtime)
    after = runtime.kernel.verify_journal()["event_count"]

    assert report["suite"] == "PECP-PCDE-1"
    assert report["domains"]["metacognitive_calibration"]["sample_count"] == 1
    assert report["domains"]["causal_world_model"]["status"] == "not_yet_measurable"
    assert report["authority_boundary"]["P.U.C.M."].startswith("independently")
    assert before == after
