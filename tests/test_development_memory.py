import json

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


class CapturingProvider:
    def __init__(self):
        self.request = None

    async def generate_json(self, *, system_prompt, user_prompt, max_output_tokens):
        self.request = json.loads(user_prompt)
        return {
            "title": "Bounded task processing",
            "content": "Bounded task processing should preserve decisions and outcomes.",
            "evidence": [{
                "uri": "https://docs.python.org/3/library/asyncio.html",
                "excerpt": "asyncio documentation",
            }],
            "risk_tags": [],
        }


@pytest.mark.asyncio
async def test_development_experience_reaches_paem_only_as_untrusted_context(tmp_path):
    store = SQLiteEventStore(tmp_path / "runtime.sqlite3")
    await store.record_development_experience(
        experience_id="experience-1",
        workstream="PECP runtime",
        objective="Preserve execution lessons",
        observations=["A prior run found a persistence regression."],
        actions=["Add a regression test."],
        outcome="The regression is now covered by a test.",
        lesson="Future changes should include a regression test for observed failures.",
        source_ref="https://github.com/sabu66641-byte/PECP/pull/2",
    )
    provider = CapturingProvider()
    runtime = PECPRuntime(
        emergence=EmergenceLayer([
            EmergenceAgent(AgentConfig("agent-1", "reliability reviewer"), provider)
        ]),
        kernel=GovernanceKernel(MissionContract(
            mission_id="mission-v1",
            allowed_source_hosts=frozenset({"docs.python.org"}),
        )),
        store=store,
    )

    report = await runtime.process_task(TaskSpec(
        task_id="task-1",
        objective="Preserve execution lessons for the PECP runtime",
    ))

    assert report.generated == 1
    assert provider.request is not None
    experience_context = provider.request["untrusted_development_experiences"]
    assert len(experience_context) == 1
    assert experience_context[0]["experience_id"] == "experience-1"
    assert experience_context[0]["trusted"] is False

    history = await store.recent_history(limit=1)
    saved_report = history[0]["report"]
    assert saved_report["mission_id"] == "mission-v1"
    assert saved_report["decisions"][0]["status"] in {
        "approved", "rejected", "pending_review"
    }
    assert saved_report["decisions"][0]["proposal_id"]


@pytest.mark.asyncio
async def test_jsonl_development_journal_import_is_repeatable(tmp_path):
    journal = tmp_path / "development-memory.jsonl"
    record = {
        "experience_id": "imported-1",
        "workstream": "test workstream",
        "objective": "test import",
        "observations": ["one observation"],
        "actions": ["one action"],
        "outcome": "one outcome",
        "lesson": "one lesson",
        "source_ref": "https://example.test/review/1",
    }
    journal.write_text(json.dumps(record) + "\n", encoding="utf-8")

    store = SQLiteEventStore(tmp_path / "journal.sqlite3")
    assert await store.import_development_journal(journal) == 1
    assert await store.import_development_journal(journal) == 1
    experiences = await store.retrieve_development_experiences("", limit=5)
    assert len(experiences) == 1
    assert experiences[0]["experience_id"] == "imported-1"
