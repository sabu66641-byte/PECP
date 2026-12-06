from pecp.runtime import PECPRuntime


def test_internal_runtime_runs_without_provider_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("PECP_API_KEY", raising=False)
    monkeypatch.delenv("PECP_MODEL", raising=False)
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))

    first = runtime.run_once(max_proposals=2)

    assert first["runtime"] == "PECP_INTERNAL"
    assert first["status"] == "completed"
    assert first["api_required"] is False
    assert first["proposals_generated"] == 2
    assert first["queued"] == 2
    assert first["journal"]["valid"] is True


def test_internal_runtime_generates_distinct_goals_then_becomes_idle(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))

    reports = [runtime.run_once(max_proposals=2) for _ in range(4)]

    titles = [
        decision["title"]
        for report in reports
        for decision in report["decisions"]
    ]
    assert len(titles) == len(set(titles))
    assert reports[-1]["status"] == "idle"
    assert reports[-1]["journal"]["valid"] is True


def test_runtime_rejects_invalid_proposal_budget(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))

    try:
        runtime.run_once(max_proposals=0)
    except ValueError as exc:
        assert "between 1 and 3" in str(exc)
    else:
        raise AssertionError("invalid proposal budget was accepted")
