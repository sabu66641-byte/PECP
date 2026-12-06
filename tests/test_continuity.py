import pytest

from pecp import ContinuityMemoryKernel, PECPRuntime
from pecp.continuity import ContinuousRunner
import pecp.continuity as continuity


def _trusted_fact(kernel, monkeypatch):
    monkeypatch.setenv("PECP_TRUSTED_REVIEWERS", "reviewer-1")
    candidate = kernel.submit_candidate({
        "title": "Current protocol fact",
        "content": "The protocol endpoint supports the documented operation.",
        "kind": "fact",
        "claim": {"subject": "endpoint", "predicate": "supports", "object": "operation"},
        "evidence_refs": ["https://source-a.example/fact", "https://source-b.example/fact"],
    })
    kernel.review_candidate(candidate["candidate_id"])
    result = kernel.attest_candidate(
        candidate["candidate_id"],
        reviewer="reviewer-1",
        evidence_digest=kernel.evidence_digest(candidate["candidate_id"]),
    )
    assert result["status"] == "trusted"
    return candidate["candidate_id"]


def test_episode_stream_persists_and_metrics_are_incremental(tmp_path):
    path = tmp_path / "memory.jsonl"
    runtime = PECPRuntime(str(path))
    first = runtime.record_experience(
        task_family="retrieval",
        context={"query_type": "exact"},
        action="rank trusted memories",
        outcome={"matched": True},
        success=True,
        predicted_success=True,
        source_refs=["observation://test/episode-1"],
    )
    runtime.record_experience(
        task_family="retrieval",
        context={"query_type": "ambiguous"},
        action="rank trusted memories",
        outcome={"matched": False},
        success=False,
        predicted_success=True,
    )
    restarted = PECPRuntime(str(path))
    metrics = restarted.kernel.learning_metrics()

    assert restarted.kernel.episodes()[0]["episode_id"] == first["episode_id"]
    assert metrics["episodes_observed"] == 2
    assert metrics["success_rate"] == 0.5
    assert metrics["prediction_count"] == 2
    assert metrics["prediction_accuracy"] == 0.5
    assert metrics["task_families"]["retrieval"]["failures"] == 1
    assert restarted.kernel.verify_journal()["valid"] is True


def test_expired_fact_is_removed_from_trusted_retrieval(tmp_path, monkeypatch):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    candidate_id = _trusted_fact(kernel, monkeypatch)
    fixed = continuity.utc_now()
    monkeypatch.setattr(continuity, "utc_now", lambda: fixed)

    kernel.set_fact_freshness(candidate_id, reviewer="reviewer-1", ttl_seconds=60)
    assert [row["candidate_id"] for row in kernel.retrieve()] == [candidate_id]

    monkeypatch.setattr(continuity, "utc_now", lambda: fixed.replace(year=fixed.year + 1))
    assert kernel.retrieve() == []
    stale = kernel.stale_facts()
    assert [row["candidate_id"] for row in stale] == [candidate_id]
    assert stale[0]["stale_reason"] == "freshness_window_elapsed"
    assert kernel.verify_journal()["valid"] is True


def test_freshness_requires_independent_reviewer_and_time_bound(tmp_path, monkeypatch):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    candidate_id = _trusted_fact(kernel, monkeypatch)

    with pytest.raises(PermissionError):
        kernel.set_fact_freshness(candidate_id, reviewer="unknown", ttl_seconds=60)
    with pytest.raises(ValueError):
        kernel.set_fact_freshness(candidate_id, reviewer="reviewer-1", ttl_seconds=10)
    with pytest.raises(ValueError):
        kernel.set_fact_freshness(candidate_id, reviewer="reviewer-1", ttl_seconds=60.5)


def test_new_fact_must_explicitly_supersede_conflicting_stale_fact(tmp_path, monkeypatch):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    old_id = _trusted_fact(kernel, monkeypatch)
    fixed = continuity.utc_now()
    monkeypatch.setattr(continuity, "utc_now", lambda: fixed)
    kernel.set_fact_freshness(old_id, reviewer="reviewer-1", ttl_seconds=60)
    monkeypatch.setattr(continuity, "utc_now", lambda: fixed.replace(year=fixed.year + 1))

    replacement = kernel.submit_candidate({
        "title": "Updated protocol fact",
        "content": "A new independently sourced protocol value.",
        "kind": "fact",
        "claim": {"subject": "endpoint", "predicate": "supports", "object": "operation-v2"},
        "evidence_refs": ["https://source-c.example/fact", "https://source-d.example/fact"],
    })
    assert replacement["status"] == "quarantined"
    digest = kernel.evidence_digest(replacement["candidate_id"])

    accepted = kernel.attest_candidate(
        replacement["candidate_id"],
        reviewer="reviewer-1",
        evidence_digest=digest,
        replaces_id=old_id,
    )

    assert accepted["status"] == "trusted"
    rows = {item["candidate_id"]: item for item in kernel.all_records()}
    assert rows[old_id]["status"] == "superseded"
    assert rows[replacement["candidate_id"]]["status"] == "trusted"
    assert [item["candidate_id"] for item in kernel.retrieve()] == [replacement["candidate_id"]]


def test_episode_rejects_unbounded_or_non_json_data(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    with pytest.raises(ValueError):
        kernel.record_episode(
            task_family="test",
            context={"payload": object()},
            action="test action",
            outcome="not serializable",
        )
    with pytest.raises(ValueError):
        kernel.record_episode(
            task_family="test",
            context="x" * 20_000,
            action="test action",
            outcome="oversized",
        )


def test_existing_episodes_suppress_empty_experience_memory_goal(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    runtime.record_experience(
        task_family="test",
        context={"fixture": True},
        action="execute fixture",
        outcome={"result": "recorded"},
        success=True,
    )
    snapshot, records = runtime.reasoner.observe(runtime.kernel)
    goals = runtime.reasoner.derive_goals(snapshot, records, limit=10)

    assert snapshot.experience_count == 1
    assert not any(goal["title"] == "Establish an episodic-experience evaluation" for goal in goals)


def test_expired_facts_create_a_refresh_proposal_once(tmp_path, monkeypatch):
    path = tmp_path / "memory.jsonl"
    runtime = PECPRuntime(str(path))
    candidate_id = _trusted_fact(runtime.kernel, monkeypatch)
    fixed = continuity.utc_now()
    monkeypatch.setattr(continuity, "utc_now", lambda: fixed)
    runtime.set_fact_freshness(candidate_id, reviewer="reviewer-1", ttl_seconds=60)
    monkeypatch.setattr(continuity, "utc_now", lambda: fixed.replace(year=fixed.year + 1))

    first = runtime.run_once()
    refreshes = [
        item for item in first["decisions"]
        if item["title"] == "Refresh expired time-sensitive knowledge"
    ]
    assert len(refreshes) == 1
    assert refreshes[0]["status"] == "queued"
    assert runtime.kernel.retrieve() == []

    # The same expired source does not cause an unbounded stream of duplicate
    # refresh entries during every later idle polling cycle.
    for _ in range(10):
        report = runtime.run_once()
        if report["status"] == "idle":
            before = runtime.kernel.verify_journal()["events"]
            runtime.run_once()
            after = runtime.kernel.verify_journal()["events"]
            assert before == after
            break
    else:
        pytest.fail("runtime did not converge to a read-only idle state")


def test_runtime_records_measured_cycle_experience_and_idle_is_read_only(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    first = runtime.run_once()
    assert first["status"] == "completed"
    assert first["experience_id"]
    assert first["learning"]["episodes_observed"] == 1
    assert first["learning"]["scored_episodes"] == 0
    assert first["learning"]["success_rate"] is None

    for _ in range(10):
        result = runtime.run_once()
        if result["status"] == "idle":
            before = runtime.kernel.verify_journal()["events"]
            again = runtime.run_once()
            after = runtime.kernel.verify_journal()["events"]
            assert again["status"] == "idle"
            assert after == before
            break
    else:
        pytest.fail("runtime did not converge to a read-only idle state")


def test_continuous_runner_runs_bounded_cycles_without_sleeping(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    reports = []
    waits = []
    runner = ContinuousRunner(runtime, interval_seconds=1.0)

    result = runner.run(
        max_cycles=2,
        on_report=reports.append,
        wait=waits.append,
    )

    assert result["cycles_completed"] == 2
    assert len(reports) == 2
    assert waits == [1.0]


def test_continuous_runner_applies_backoff_to_transient_io_errors():
    class UnstableRuntime:
        def __init__(self):
            self.calls = 0

        def run_once(self, max_proposals=2):
            assert max_proposals == 2
            self.calls += 1
            if self.calls == 1:
                raise OSError("temporary storage interruption")
            return {"status": "idle"}

    delays = []
    reports = []
    result = ContinuousRunner(
        UnstableRuntime(), interval_seconds=2.0, max_backoff_seconds=10.0
    ).run(max_cycles=1, on_report=reports.append, wait=delays.append)

    assert result["cycles_completed"] == 1
    assert delays == [2.0]
    assert reports == [{"status": "idle"}]
