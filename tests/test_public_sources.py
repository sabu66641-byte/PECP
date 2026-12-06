from pecp import public_sources
from pecp.public_sources import FederatedPublicResearchAdapter, public_research_source_catalog
from pecp.runtime import PECPRuntime


def _record(provider, suffix="1"):
    return {
        "provider": provider,
        "title": "A bounded research result",
        "url": f"https://example.org/{provider}/{suffix}",
        "published": "2026",
        "authors": ["Example Author"],
        "venue": "Example Venue",
    }


def _fake_provider(name):
    def fetch(query, limit, timeout=8.0):
        assert query == "continual learning"
        assert 1 <= limit <= 10
        assert timeout == 4.0
        return f"https://api.example.org/{name}?q=continual", [_record(name)]
    return fetch


def test_catalog_describes_only_official_public_metadata_sources_without_network():
    catalog = public_research_source_catalog()

    assert set(catalog["providers"]) == {"openalex", "crossref", "arxiv", "github"}
    assert catalog["network_calls_on_import"] is False
    assert any("no full-text harvesting" in item for item in catalog["safety"])


def test_federated_adapter_collects_and_deduplicates_provider_metadata(monkeypatch):
    monkeypatch.setattr(public_sources, "_PROVIDER_LAST_REQUEST", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_FAILURES", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(public_sources.time, "sleep", lambda _: None)
    for name in public_sources.PROVIDERS:
        monkeypatch.setitem(public_sources.PROVIDERS, name, _fake_provider(name))

    adapter = FederatedPublicResearchAdapter(timeout=4.0)
    sample = adapter.observe({
        "context_condition": {"query": "continual learning"},
        "action_to_measure": "search_public_research_metadata",
    })

    assert sample["success"] is True
    assert sample["action"] == "search_public_research_metadata"
    assert sample["outcome"]["result_count"] == 4
    assert set(sample["outcome"]["providers"]) == {"openalex", "crossref", "arxiv", "github"}
    assert len(sample["source_refs"]) == 4
    assert all(ref.startswith("https://api.example.org/") for ref in sample["source_refs"])
    assert sample["outcome"]["data_scope"] == "public_metadata_only_no_full_text"


def test_federated_adapter_reports_partial_provider_failure(monkeypatch):
    monkeypatch.setattr(public_sources, "_PROVIDER_LAST_REQUEST", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_FAILURES", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(public_sources.time, "sleep", lambda _: None)

    def broken(query, limit, timeout=8.0):
        raise public_sources.PublicSourceError("provider_http_503")

    monkeypatch.setitem(public_sources.PROVIDERS, "openalex", _fake_provider("openalex"))
    monkeypatch.setitem(public_sources.PROVIDERS, "crossref", broken)

    adapter = FederatedPublicResearchAdapter(providers=("openalex", "crossref"), timeout=4.0)
    sample = adapter.observe({
        "context_condition": {"topic": "continual learning"},
        "action_to_measure": "search_public_research_metadata",
    })

    assert sample["success"] is True
    assert sample["outcome"]["providers"]["openalex"]["status"] == "ok"
    assert sample["outcome"]["providers"]["crossref"]["status"] == "unavailable"


def test_federated_adapter_rejects_missing_query_before_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network provider should not be called")

    monkeypatch.setitem(public_sources.PROVIDERS, "openalex", forbidden)
    adapter = FederatedPublicResearchAdapter(providers=("openalex",))
    try:
        adapter.observe({"context_condition": {}, "action_to_measure": "search"})
    except ValueError as exc:
        assert "research_query_required" in str(exc)
    else:
        raise AssertionError("missing query was accepted")


def test_runtime_explicit_public_research_observation_updates_online_learning(tmp_path, monkeypatch):
    monkeypatch.setattr(public_sources, "_PROVIDER_LAST_REQUEST", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_FAILURES", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(public_sources.time, "sleep", lambda _: None)
    monkeypatch.setitem(public_sources.PROVIDERS, "openalex", _fake_provider("openalex"))
    monkeypatch.setitem(public_sources.PROVIDERS, "crossref", _fake_provider("crossref"))

    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    result = runtime.observe_public_research(
        "continual learning",
        providers=("openalex", "crossref"),
        timeout=4.0,
    )

    assert result["status"] == "observed"
    assert result["provider_count"] == 2
    assert result["result_count"] == 2
    assert result["learned"] is True
    assert runtime.online_learning_report()["episodes_seen"] == 1


def test_runtime_does_not_learn_when_every_public_provider_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(public_sources, "_PROVIDER_LAST_REQUEST", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_FAILURES", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(public_sources.time, "sleep", lambda _: None)

    def broken(query, limit, timeout=8.0):
        raise public_sources.PublicSourceError("provider_unavailable")

    monkeypatch.setitem(public_sources.PROVIDERS, "openalex", broken)
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    result = runtime.observe_public_research("continual learning", providers=("openalex",))

    assert result["status"] == "all_sources_unavailable"
    assert result["learned"] is False
    assert runtime.online_learning_report()["episodes_seen"] == 0


def test_registration_enables_passive_research_monitoring_without_immediate_network(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    result = runtime.register_public_research_sources(
        providers=("openalex", "crossref"), per_provider=3, timeout=4.0
    )

    assert result["status"] == "registered"
    assert result["adapter_id"] == "federated_public_research"
    assert runtime.observation_adapters.match("research_monitoring") is not None
    assert runtime.observation_adapters.match("technology_monitoring") is not None


def test_provider_failure_enters_cooldown_and_prevents_immediate_retry(monkeypatch):
    monkeypatch.setattr(public_sources, "_PROVIDER_LAST_REQUEST", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_FAILURES", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(public_sources.time, "sleep", lambda _: None)
    calls = []

    def broken(query, limit, timeout=8.0):
        calls.append(query)
        raise public_sources.PublicSourceError("provider_http_503")

    monkeypatch.setitem(public_sources.PROVIDERS, "openalex", broken)
    adapter = FederatedPublicResearchAdapter(providers=("openalex",))

    first = adapter.observe({
        "context_condition": {"query": "continual learning"},
        "action_to_measure": "search",
    })
    second = adapter.observe({
        "context_condition": {"query": "continual learning"},
        "action_to_measure": "search",
    })

    assert first["outcome"]["providers"]["openalex"]["status"] == "unavailable"
    assert second["outcome"]["providers"]["openalex"]["status"] == "cooldown"
    assert len(calls) == 1


def test_openalex_parser_normalizes_metadata_without_full_text(monkeypatch):
    payload = b'{"results":[{"id":"https://openalex.org/W1","doi":"https://doi.org/10.1/example","title":"A result","publication_year":2026,"authorships":[{"author":{"display_name":"A. Author"}}],"primary_location":{"source":{"display_name":"Journal"}}}]}'
    monkeypatch.setattr(public_sources, "_fetch", lambda *args, **kwargs: payload)

    url, records = public_sources._openalex("continual learning", 3, timeout=4.0)

    assert url.startswith("https://api.openalex.org/works?")
    assert records[0]["title"] == "A result"
    assert records[0]["authors"] == ["A. Author"]
    assert "abstract" not in records[0]


def test_same_record_from_multiple_providers_retains_corroboration_provenance(monkeypatch):
    monkeypatch.setattr(public_sources, "_PROVIDER_LAST_REQUEST", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_FAILURES", {})
    monkeypatch.setattr(public_sources, "_PROVIDER_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(public_sources.time, "sleep", lambda _: None)

    def openalex(query, limit, timeout=8.0):
        record = _record("openalex")
        record["url"] = "https://example.org/shared/record"
        return "https://api.openalex.org/works?search=x", [record]

    def crossref(query, limit, timeout=8.0):
        record = _record("crossref")
        record["url"] = "https://example.org/shared/record"
        return "https://api.crossref.org/works?query=x", [record]

    monkeypatch.setitem(public_sources.PROVIDERS, "openalex", openalex)
    monkeypatch.setitem(public_sources.PROVIDERS, "crossref", crossref)
    sample = FederatedPublicResearchAdapter(
        providers=("openalex", "crossref")
    ).observe({
        "context_condition": {"query": "continual learning"},
        "action_to_measure": "search",
    })

    assert sample["outcome"]["result_count"] == 1
    assert sample["outcome"]["cross_source_corroborated_records"] == 1
    assert sample["outcome"]["records"][0]["provider_matches"] == ["openalex", "crossref"]
    assert "not proof" in sample["outcome"]["epistemic_boundary"]
