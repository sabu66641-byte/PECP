import math
from types import SimpleNamespace

import pytest

from pecp.core import (
    AgentConfig,
    EmergenceLayer,
    EvidenceRef,
    GovernanceKernel,
    MissionContract,
    Proposal,
    TaskSpec,
)


def test_task_spec_rejects_non_integer_iteration_and_string_criteria():
    with pytest.raises(ValueError, match="iteration"):
        TaskSpec("task", "objective", iteration=0.5)
    with pytest.raises(ValueError, match="success_criteria"):
        TaskSpec("task", "objective", success_criteria="criteria")
    with pytest.raises(ValueError, match="risk_tier"):
        TaskSpec("task", "objective", risk_tier=["low"])


def test_mission_contract_rejects_invalid_numeric_and_collection_fields():
    with pytest.raises(ValueError, match="integers"):
        MissionContract(mission_id="test", max_candidates_per_task=2.5)
    with pytest.raises(ValueError, match="allowed_source_hosts"):
        MissionContract(mission_id="test", allowed_source_hosts="docs.python.org")
    with pytest.raises(ValueError, match="finite numbers"):
        MissionContract(
            mission_id="test",
            minimum_score={"low": math.nan, "medium": 0.6, "high": 0.7, "critical": 0.8},
        )


def test_agent_config_rejects_non_finite_timeouts_and_non_integer_tokens():
    with pytest.raises(ValueError, match="finite"):
        AgentConfig("agent", "reviewer", timeout_seconds=math.nan)
    with pytest.raises(ValueError, match="finite"):
        AgentConfig("agent", "reviewer", timeout_seconds=math.inf)
    with pytest.raises(ValueError, match="finite"):
        AgentConfig("agent", "reviewer", max_output_tokens=10.5)


def test_malformed_evidence_url_is_rejected_instead_of_crashing_kernel():
    contract = MissionContract(
        mission_id="test",
        allowed_source_hosts=frozenset({"docs.python.org"}),
    )
    task = TaskSpec("task-1", "bounded orchestration")
    proposal = Proposal(
        proposal_id="proposal-malformed-uri",
        task_id=task.task_id,
        agent_id="agent-1",
        title="Malformed source test",
        content="This candidate includes a malformed evidence URI.",
        evidence=(EvidenceRef("https://[", "malformed source"),),
    )

    decision = GovernanceKernel(contract).evaluate(task, proposal, [])

    assert decision.status == "rejected"
    assert "invalid_evidence_reference" in decision.reasons


@pytest.mark.asyncio
async def test_emergence_rejects_non_positive_candidate_counts():
    agent = SimpleNamespace(config=SimpleNamespace(agent_id="agent-1"))
    layer = EmergenceLayer([agent])

    with pytest.raises(ValueError, match="positive integer"):
        await layer.generate(TaskSpec("task", "objective"), [], max_candidates=0)

    with pytest.raises(ValueError, match="positive integer"):
        await layer.generate(TaskSpec("task", "objective"), [], max_candidates=1.5)
