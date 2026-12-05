import asyncio

import pytest

from pecp.core import (
    AgentConfig, EmergenceAgent, EmergenceLayer, GovernanceKernel,
    MissionContract, PECPRuntime, TaskSpec,
)
from pecp.cognitive_memory import CognitiveMemoryStore
from pecp.intelligence_runtime import PECPIntelligenceRuntime
from pecp.store import SQLiteEventStore


class LearningProposalProvider:
    async def generate_json(self, *, system_prompt, user_prompt, max_output_tokens):
        await asyncio.sleep(0)
        return {
            "title":"Evidence-based bounded learning",
            "content":"PECP can propose bounded evaluation tasks while keeping execution under independent governance.",
            "evidence":[{
                "uri":"https://docs.python.org/3/library/asyncio.html",
                "excerpt":"asyncio supports concurrent code using async and await.",
            }],
            "risk_tags":[],
        }


@pytest.mark.asyncio
async def test_core_runtime_records_episodes_and_proposes_self_learning_tasks(tmp_path):
    intelligence=PECPIntelligenceRuntime(tmp_path/"cognition")
    provider=LearningProposalProvider()
    emergence=EmergenceLayer([
        EmergenceAgent(AgentConfig("agent-one","systems evaluator"),provider)
    ])
    kernel=GovernanceKernel(MissionContract(
        mission_id="integrated-mission",
        allowed_source_hosts=frozenset({"docs.python.org"}),
    ))
    core=PECPRuntime(
        emergence=emergence,kernel=kernel,
        store=SQLiteEventStore(tmp_path/"core.sqlite3"),
        cognitive_runtime=intelligence,
    )
    intelligence.attach_pecp_runtime(core)

    report=await core.process_task(TaskSpec(
        task_id="integration-task",
        objective="Evaluate bounded self-learning orchestration and persistence",
    ))
    assert report.generated==1
    episodes=intelligence.recall("PECP completed governed task")
    assert len(episodes)==1
    assert episodes[0]["source_ref"].startswith("run:")

    proposals=await intelligence.propose_self_learning_tasks()
    assert proposals
    assert all(item["status"]=="proposed" for item in proposals)
    assert all(item["requires_governance"] is True for item in proposals)
    assert all(item["execution_authorized"] is False for item in proposals)
    class NeverCalledExecutor:
        async def execute(self, task):
            raise AssertionError("unapproved tasks must never be dispatched")
    assert await intelligence.autonomy.run_next(NeverCalledExecutor()) is None
