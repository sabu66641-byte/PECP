from pecp.consciousness_lab import (
    CSC_HYPOTHESIS, ConsciousnessLab, IntegratedSelfContinuitySubject, build_csc_trials,
)


def test_counterfactual_self_continuity_experiment_uses_causal_interventions():
    lab=ConsciousnessLab()
    report=lab.run(
        IntegratedSelfContinuitySubject(),
        build_csc_trials(40,seed=37),
        seed=91,
        preregistered=True,
    )
    assert report["hypothesis"]["hypothesis_id"]=="pecp-csc-001"
    assert report["experiment_type"]=="paired_causal_architecture_intervention"
    assert report["trial_count"]==40
    assert report["pre_registered_criteria"]["self_state_ablation_reduces_prediction"] is True
    assert report["pre_registered_criteria"]["workspace_changes_broadcast_coverage"] is True
    assert report["phenomenal_consciousness_verdict"]=="undetermined"
    assert "cannot establish subjective experience" in report["interpretation"]


def test_consciousness_lab_requires_preregistration_baseline_and_reproducible_trials():
    lab=ConsciousnessLab()
    trials=build_csc_trials(4)
    try:
        lab.run(IntegratedSelfContinuitySubject(),trials,preregistered=False)
        assert False,"unregistered experiment should fail"
    except ValueError as error:
        assert "preregistered" in str(error)
    try:
        lab.run(IntegratedSelfContinuitySubject(),trials,interventions=(),preregistered=True)
        assert False,"missing full baseline should fail"
    except ValueError as error:
        assert "full-architecture" in str(error)
