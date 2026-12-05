import asyncio
from typing import Any

import pytest

from pecp.core import (
    AgentConfig,
    EmergenceAgent,
    EmergenceLayer,
    GovernanceKernel,
    MissionContract,
    PECPRuntime,
    TaskSpec,
)
from pecp.store import SQLiteEventStore


class StubProvider:
    def __init__(self, suffix: str = "", fail: bool = False, tags=None):
        self.suffix = suffix
        self.fail = fail
        self.tags = tags or []

    async def generate_json(self, *, system_prompt: str, user_prompt: str, max_output_tokens: int) -> dict[str, Any]:
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("synthetic provider outage")
        return {
            "title": f"Async orchestration {self.suffix}",
            "content": (
                f"Bounded async concurrency improves orchestration {self.suffix}. "
                "Use timeouts, worker limits, and durable state transitions."
            ),
            "evidence": [{
                "uri": "https://docs.python.org/3/library/asyncio.html",
                "excerpt": "asyncio is a library to write concurrent code using the async/await syntax.",
            }],
            "risk_tags": self.tags,
        }


def make_runtime(tmp_path, providers=None):
    providers = providers or [StubProvider("research"), StubProvider("critic")]
    agents = [
        EmergenceAgent(AgentConfig(f"agent-{i}", f"role-{i}"), provider)
        for i, provider in enumerate(providers)
    ]
    contract = MissionContract(
        mission_id="test-contract-v1",
        allowed_source_hosts=frozenset({"docs.python.org"}),
    )
    store = SQLiteEventStore(tmp_path / "pecp-test.sqlite3")
    return PECPRuntime(EmergenceLayer(agents, max_parallel=2), GovernanceKernel(contract), store)


@pytest.mark.asyncio
async def test_parallel_emergence_governance_and_memory_integration(tmp_path):
    runtime = make_runtime(tmp_path)
    task = TaskSpec(
        task_id="task-1",
        objective="Design bounded async orchestration",
        success_criteria=("worker limits", "durable state"),
    )

    report = await runtime.process_task(task)

    assert report.generated == 2
    assert report.approved == 2
    assert report.rejected == 0
    assert len(await runtime.store.retrieve("async", limit=10)) >= 1
    audit_valid, audit_events = await runtime.store.verify_audit()
    assert audit_valid is True
    assert audit_events >= 5
    assert len(await runtime.store.recent_history()) == 1


@pytest.mark.asyncio
async def test_high_risk_proposal_is_not_auto_promoted(tmp_path):
    runtime = make_runtime(tmp_path)
    task = TaskSpec(
        task_id="task-high",
        objective="Design bounded async orchestration",
        risk_tier="high",
    )

    report = await runtime.process_task(task)

    assert report.pending_review == 2
    assert await runtime.store.retrieve("", limit=10) == []


@pytest.mark.asyncio
async def test_blocked_risk_tag_is_rejected(tmp_path):
    runtime = make_runtime(tmp_path, [StubProvider("bad", tags=["policy_override"])])
    task = TaskSpec("task-block", "Design bounded async orchestration")

    report = await runtime.process_task(task)

    assert report.rejected == 1
    assert await runtime.store.retrieve("", limit=10) == []


@pytest.mark.asyncio
async def test_provider_failure_does_not_abort_other_agents(tmp_path):
    runtime = make_runtime(tmp_path, [StubProvider(fail=True), StubProvider("ok")])
    task = TaskSpec("task-partial", "Design bounded async orchestration")

    report = await runtime.process_task(task)

    assert report.generated == 1
    assert report.approved == 1
    assert len(report.failures) == 1


def test_iteration_bounds_are_validated():
    with pytest.raises(ValueError):
        TaskSpec("loop", "bounded task", iteration=1, max_iterations=1)


@pytest.mark.asyncio
async def test_japanese_memory_retrieval_matches_japanese_terms(tmp_path):
    class JapaneseProvider:
        async def generate_json(self, *, system_prompt, user_prompt, max_output_tokens):
            return {
                "title": "日本語の記憶検索",
                "content": "日本語の記憶検索は文字列を正しく抽出して照合します。",
                "evidence": [{
                    "uri": "https://docs.python.org/3/library/asyncio.html",
                    "excerpt": "asyncio documentation",
                }],
                "risk_tags": [],
            }

    runtime = make_runtime(tmp_path, [JapaneseProvider()])
    task = TaskSpec(
        task_id="task-ja",
        objective="日本語の検索と記憶の保持",
        success_criteria=("記憶検索",),
    )
    await runtime.process_task(task)
    results = await runtime.store.retrieve("記憶検索", limit=10)
    assert len(results) == 1
    assert "記憶検索" in results[0]["content"]
