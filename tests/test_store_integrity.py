import sqlite3

import pytest

from pecp.core import (
    EvidenceRef,
    GovernanceDecision,
    MissionContract,
    GovernanceKernel,
    Proposal,
    TaskSpec,
)
from pecp.store import SQLiteEventStore


def make_proposal(
    proposal_id: str = "proposal-1",
    *,
    content: str = "Verified bounded orchestration knowledge",
    risk_tags: tuple[str, ...] = (),
) -> Proposal:
    return Proposal(
        proposal_id=proposal_id,
        task_id="task-1",
        agent_id="agent-1",
        title="Bounded orchestration",
        content=content,
        evidence=(EvidenceRef(
            "https://docs.python.org/3/library/asyncio.html",
            "asyncio documentation excerpt",
        ),),
        risk_tags=risk_tags,
    )


def approved_decision() -> GovernanceDecision:
    return GovernanceDecision(
        status="approved",
        approved=True,
        requires_human_review=False,
        score=0.9,
        reasons=(),
        metrics={"relevance": 0.9, "novelty": 0.8},
    )


@pytest.mark.asyncio
async def test_shared_in_memory_database_survives_operation_connections():
    store = SQLiteEventStore(":memory:")

    await store.record_run(
        {"task_id": "same-task", "objective": "first run"},
        {"approved": 1},
    )
    await store.record_run(
        {"task_id": "same-task", "objective": "second run"},
        {"approved": 2},
    )

    history = await store.recent_history(limit=10)
    assert len(history) == 2
    assert {item["objective"] for item in history} == {"first run", "second run"}
    assert len({item["run_id"] for item in history}) == 2
    assert await store.verify_audit() == (True, 2)


@pytest.mark.asyncio
async def test_task_run_history_allows_repeated_task_ids_and_idempotent_run_ids(tmp_path):
    store = SQLiteEventStore(tmp_path / "runs.sqlite3")
    task = {"task_id": "reused-task", "objective": "repeatable task"}
    report = {"approved": 1, "decisions": []}

    await store.record_run(task, report, run_id="run-a")
    await store.record_run(task, report, run_id="run-a")
    await store.record_run(task, {"approved": 2}, run_id="run-b")

    history = await store.recent_history(limit=10)
    assert len(history) == 2
    assert {item["run_id"] for item in history} == {"run-a", "run-b"}

    with pytest.raises(ValueError, match="run_id already exists"):
        await store.record_run(task, {"approved": 3}, run_id="run-a")


@pytest.mark.asyncio
async def test_legacy_task_run_table_is_migrated_without_losing_history(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE task_runs (
                task_id TEXT PRIMARY KEY,
                objective TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX idx_task_runs_created ON task_runs(created_at)"
        )
        connection.execute(
            "INSERT INTO task_runs VALUES (?, ?, ?, ?)",
            ("legacy-task", "previous objective", '{"approved": 4}', "2026-12-01T00:00:00+00:00"),
        )

    store = SQLiteEventStore(database)
    await store.initialize()
    await store.record_run(
        {"task_id": "legacy-task", "objective": "new objective"},
        {"approved": 1},
        run_id="new-run",
    )

    history = await store.recent_history(limit=10)
    assert len(history) == 2
    assert any(item["run_id"] == "legacy-legacy-task" for item in history)
    assert any(item["run_id"] == "new-run" for item in history)


@pytest.mark.asyncio
async def test_candidate_id_cannot_be_reused_for_different_content(tmp_path):
    store = SQLiteEventStore(tmp_path / "integrity.sqlite3")
    original = make_proposal()
    altered = make_proposal(content="Different content under the same identity")

    await store.save_candidate(original)
    with pytest.raises(ValueError, match="proposal_id already exists"):
        await store.save_candidate(altered)


@pytest.mark.asyncio
async def test_decision_must_match_persisted_candidate_payload(tmp_path):
    store = SQLiteEventStore(tmp_path / "integrity.sqlite3")
    original = make_proposal()
    altered = make_proposal(content="Changed after governance evaluation")

    await store.save_candidate(original)
    with pytest.raises(ValueError, match="does not match the stored candidate"):
        await store.commit_decision(altered, approved_decision())

    assert await store.retrieve("", limit=10) == []


def test_governance_decision_status_and_flags_must_agree():
    with pytest.raises(ValueError, match="approved flag"):
        GovernanceDecision(
            status="approved",
            approved=False,
            requires_human_review=False,
            score=0.8,
            reasons=(),
            metrics={},
        )

    with pytest.raises(ValueError, match="between 0 and 1"):
        GovernanceDecision(
            status="approved",
            approved=True,
            requires_human_review=False,
            score=1.1,
            reasons=(),
            metrics={},
        )


def test_direct_proposal_construction_cannot_bypass_risk_tag_normalization():
    proposal = make_proposal(risk_tags=(" POLICY_OVERRIDE ",))
    assert proposal.risk_tags == ("policy_override",)

    contract = MissionContract(
        mission_id="test",
        allowed_source_hosts=frozenset({"docs.python.org"}),
    )
    decision = GovernanceKernel(contract).evaluate(
        TaskSpec("task-1", "bounded orchestration"),
        proposal,
        [],
    )
    assert decision.status == "rejected"
    assert "blocked_risk_tag" in decision.reasons


@pytest.mark.asyncio
async def test_development_experiences_are_persisted_as_untrusted_context(tmp_path):
    store = SQLiteEventStore(tmp_path / "experience.sqlite3")
    record = {
        "experience_id": "review-session-001",
        "workstream": "PECP core hardening",
        "objective": "Preserve review findings for future development work",
        "observations": ["Run history was keyed only by task_id."],
        "actions": ["Add unique run identities and regression tests."],
        "outcome": "The finding is now represented as a repeatable regression case.",
        "lesson": "Persist outcomes and evidence, not only a count of successful tasks.",
        "source_ref": "https://github.com/sabu66641-byte/PECP/pull/2",
    }

    await store.record_development_experience(**record)
    # Re-importing the same journal entry is idempotent.
    await store.record_development_experience(**record)

    experiences = await store.retrieve_development_experiences(
        "review findings", limit=5
    )
    assert len(experiences) == 1
    assert experiences[0]["experience_id"] == record["experience_id"]
    assert experiences[0]["trusted"] is False
    assert experiences[0]["context_type"] == "untrusted_development_observation"
    assert await store.retrieve("", limit=10) == []
    assert await store.verify_audit() == (True, 1)


@pytest.mark.asyncio
async def test_memory_search_includes_title_and_escapes_like_wildcards(tmp_path):
    store = SQLiteEventStore(tmp_path / "search.sqlite3")
    proposal = Proposal(
        proposal_id="search-proposal",
        task_id="search-task",
        agent_id="search-agent",
        title="DistinctiveTitleToken",
        content="Ordinary memory content",
        evidence=(EvidenceRef(
            "https://docs.python.org/3/library/asyncio.html",
            "reference",
        ),),
    )
    await store.save_candidate(proposal)
    await store.commit_decision(proposal, approved_decision())

    assert len(await store.retrieve("DistinctiveTitleToken", limit=5)) == 1
    assert await store.retrieve("___", limit=5) == []


def test_low_confidence_candidate_requires_human_review():
    proposal = make_proposal(risk_tags=("low_confidence",))
    contract = MissionContract(
        mission_id="test",
        allowed_source_hosts=frozenset({"docs.python.org"}),
    )

    decision = GovernanceKernel(contract).evaluate(
        TaskSpec("task-1", "bounded orchestration"),
        proposal,
        [],
    )

    assert decision.status == "pending_review"
    assert decision.requires_human_review
    assert not decision.approved
    assert "human_review_risk_tag" in decision.reasons
