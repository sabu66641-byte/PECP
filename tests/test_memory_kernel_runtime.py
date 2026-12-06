import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_kernel import JournalIntegrityError, MemoryKernel


def proposal(**overrides):
    value = {"title": "Improve retrieval regression tests", "content": "Add repeatable retrieval ranking regression tests.",
             "kind": "improvement", "labels": ["retrieval"], "validation_plan": "Run fixed queries before and after.",
             "acceptance_criteria": "Top-k precision does not regress.", "scope": "test_plan", "reversible": True}
    value.update(overrides)
    return value


def test_improvement_is_persisted_as_queue_not_executed(tmp_path):
    k = MemoryKernel(tmp_path / "memory.jsonl"); c = k.submit_candidate(proposal())
    assert k.review_candidate(c["candidate_id"])["status"] == "queued"
    assert k.retrieve() == []
    assert k.retrieve(include_queue=True)[0]["status"] == "queued"


def test_missing_validation_is_not_queued(tmp_path):
    k = MemoryKernel(tmp_path / "memory.jsonl"); c = k.submit_candidate(proposal(validation_plan=""))
    result = k.review_candidate(c["candidate_id"])
    assert result["status"] == "needs_verification"
    assert "missing_validation_plan" in result["reasons"]


def test_protected_scope_is_rejected(tmp_path):
    k = MemoryKernel(tmp_path / "memory.jsonl"); c = k.submit_candidate(proposal(scope="governance_kernel"))
    assert k.review_candidate(c["candidate_id"])["status"] == "rejected"


def test_trusted_conflict_is_quarantined_and_old_record_preserved(tmp_path, monkeypatch):
    k = MemoryKernel(tmp_path / "memory.jsonl")
    first = k.submit_candidate({"title": "fact A", "content": "A fact", "kind": "fact",
      "claim": {"subject": "cache", "predicate": "persistence", "object": "persistent"},
      "evidence_refs": ["https://a.example/a", "https://b.example/b"]})
    k._status(first["candidate_id"], "trusted", {"test_fixture": True}, "PUCM_TEST")
    second = k.submit_candidate({"title": "fact B", "content": "Contrary fact", "kind": "fact",
      "claim": {"subject": "cache", "predicate": "persistence", "object": "ephemeral"},
      "evidence_refs": ["https://a.example/c", "https://b.example/d"]})
    assert second["status"] == "quarantined"
    records = {x["candidate_id"]: x["status"] for x in k.all_records()}
    assert records[first["candidate_id"]] == "trusted"


def test_model_confidence_and_sources_alone_do_not_attest_fact(tmp_path):
    k = MemoryKernel(tmp_path / "memory.jsonl")
    c = k.submit_candidate({"title": "A fact", "content": "A claim", "kind": "fact",
      "claim": {"subject": "x", "predicate": "has", "object": "y"}, "evidence_refs": ["https://a.example", "https://b.example"]})
    result = k.review_candidate(c["candidate_id"])
    assert result["status"] == "needs_verification"
    assert "fact_requires_independent_attestation" in result["reasons"]
    assert k.retrieve() == []


def test_allowlisted_independent_attestation_promotes_fact(tmp_path, monkeypatch):
    k = MemoryKernel(tmp_path / "memory.jsonl")
    c = k.submit_candidate({"title": "Verified claim", "content": "Documented fact", "kind": "fact",
      "claim": {"subject": "interface", "predicate": "supports", "object": "operation X"},
      "evidence_refs": ["https://docs.example/a", "https://spec.example/b"]})
    k.review_candidate(c["candidate_id"]); monkeypatch.setenv("PECP_TRUSTED_REVIEWERS", "reviewer-1")
    result = k.attest_candidate(c["candidate_id"], reviewer="reviewer-1", evidence_digest=k.evidence_digest(c["candidate_id"]))
    assert result["status"] == "trusted" and k.retrieve()[0]["candidate_id"] == c["candidate_id"]


def test_tampering_breaks_hash_chain(tmp_path):
    path = tmp_path / "memory.jsonl"; k = MemoryKernel(path); k.submit_candidate(proposal())
    row = json.loads(path.read_text().splitlines()[0]); row["payload"]["content"] = "tampered"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(JournalIntegrityError): MemoryKernel(path)


def test_distillation_creates_hypothesis_candidate_without_promotion(tmp_path):
    k = MemoryKernel(tmp_path / "memory.jsonl")
    for i in range(3):
        c = k.submit_candidate(proposal(title=f"retrieval quality {i}", content=f"Improve retrieval ranking measure {i}"))
        k._status(c["candidate_id"], "queued", {"test": True}, "PUCM_TEST")
    digest = k.distill(3)
    assert digest and digest["kind"] == "hypothesis"
    saved = next(x for x in k.all_records() if x["candidate_id"] == digest["candidate_id"])
    assert saved["status"] == "candidate"
    assert k.verify_journal()["valid"] is True
