import json
import sys

import pecp_engine


class FakeRuntime:
    def __init__(self, memory_path):
        self.memory_path = memory_path
        self.queries = []

    def observe_public_research(self, query, *, providers):
        self.queries.append((query, providers))
        return {"status": "observed", "query": query}

    def run_once(self, *, max_proposals):
        return {"status": "completed", "max_proposals": max_proposals}


def test_cli_can_ingest_one_or_more_explicit_public_research_queries(monkeypatch, capsys):
    runtime = FakeRuntime("memory.jsonl")
    monkeypatch.setattr(pecp_engine, "PECPRuntime", lambda path: runtime)
    monkeypatch.setattr(sys, "argv", [
        "pecp_engine.py",
        "--once",
        "--memory", "memory.jsonl",
        "--research-query", "continual learning",
        "--research-query", "causal inference",
        "--research-providers", "openalex,crossref",
    ])

    assert pecp_engine.main() == 0
    output = json.loads(capsys.readouterr().out)

    assert runtime.queries == [
        ("continual learning", ("openalex", "crossref")),
        ("causal inference", ("openalex", "crossref")),
    ]
    assert output["status"] == "completed"
    assert len(output["public_research_observations"]) == 2


def test_cli_rejects_research_ingestion_in_unbounded_continuous_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "pecp_engine.py",
        "--continuous",
        "--research-query", "continual learning",
    ])

    try:
        pecp_engine.main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("continuous mode accepted one-shot research query")
