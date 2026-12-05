import pytest

from pecp.social_cognition import BeliefHypothesis, SocialCognition, SocialObservation


def test_social_cognition_separates_observation_from_belief():
    system=SocialCognition()
    observation=SocialObservation(
        "obs-1","agent-x","statement","I will deliver the report",
        "conversation:1",
    )
    system.observe(observation)
    belief=system.infer_belief(
        hypothesis_id="belief-1",agent_id="agent-x",
        proposition="The agent may intend to deliver the report",
        supporting_observations=["obs-1"],confidence=0.55,
        alternatives=["The statement may be aspirational rather than a firm commitment"],
    )
    report=system.model("agent-x")
    assert len(report["observed_statements_actions_commitments"])==1
    assert report["inferred_beliefs"][0]["confidence"]==0.55
    assert report["identity_authenticated"] is False
    assert "not proof" in report["epistemic_boundary"] or "not direct access" in report["epistemic_boundary"]


def test_social_inference_requires_observed_evidence_and_identity_receipt():
    system=SocialCognition()
    with pytest.raises(ValueError,match="observed evidence"):
        system.infer_belief(
            hypothesis_id="belief",agent_id="unknown",proposition="unknown",
            supporting_observations=["made-up"],confidence=0.8,
        )
    system.observe(SocialObservation("o1","agent","action","opened a document","log:1"))
    with pytest.raises(ValueError,match="external verification receipt"):
        system.update_identity_authentication("agent",externally_verified=False,receipt_ref="")
    system.update_identity_authentication("agent",externally_verified=True,receipt_ref="identity-check:1")
    assert system.model("agent")["identity_authenticated"] is True
