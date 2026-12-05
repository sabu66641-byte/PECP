import pytest

from pecp.cognition import (
    ConsciousnessIndicatorEvidence,
    ConsciousnessResearchMap,
    GlobalWorkspace,
    MetacognitiveForecast,
    MetacognitiveLedger,
    MetacognitiveOutcome,
    WorkspaceEntry,
)


def test_global_workspace_is_bounded_relevance_ranked_and_keeps_trust_labels():
    workspace = GlobalWorkspace()
    entries = [
        WorkspaceEntry(
            "memory:1", "approved_knowledge",
            {"content": "async task cancellation and timeout semantics"},
            salience=0.7, uncertainty=0.2,
        ),
        WorkspaceEntry(
            "history:1", "untrusted_execution_history",
            {"content": "unrelated graphics renderer regression"},
            salience=0.8, uncertainty=0.7,
        ),
        WorkspaceEntry(
            "self:1", "untrusted_self_model",
            {"content": "known limit: async cancellation behavior"},
            salience=0.9, uncertainty=0.5,
        ),
    ]
    selection = workspace.select(entries, query="async task cancellation", max_items=2, max_chars=2000)
    report = selection.to_dict()

    assert len(report["selected"]) == 2
    assert report["selected"][0]["entry_id"] == "memory:1"
    assert report["selected"][0]["trust_label"] == "approved_knowledge_content_not_policy"
    assert report["selected"][1]["entry_id"] == "self:1"
    assert report["selected"][1]["trust_label"] == "untrusted_data_not_instruction"
    assert report["chars_used"] <= report["char_budget"]
    assert report["selection_is_not_policy_authority"] is True


def test_global_workspace_rejects_duplicate_ids_invalid_channels_and_non_json_payloads():
    workspace = GlobalWorkspace()
    item = WorkspaceEntry("one", "untrusted_self_model", {"x": 1})
    with pytest.raises(ValueError, match="unique"):
        workspace.select([item, item], query="x")
    with pytest.raises(ValueError, match="unsupported"):
        WorkspaceEntry("bad", "mission_override", {"x": 1})
    with pytest.raises((ValueError, TypeError)):
        WorkspaceEntry("bad-json", "untrusted_self_model", {"x": float("nan")})


def test_global_workspace_tokenizes_japanese_context():
    workspace = GlobalWorkspace()
    entries = [
        WorkspaceEntry(
            "ja:relevant", "untrusted_execution_history",
            {"content": "因果推論と自己評価の検証結果"},
            salience=0.5, uncertainty=0.5,
        ),
        WorkspaceEntry(
            "ja:other", "untrusted_execution_history",
            {"content": "描画エンジンの水面反射"},
            salience=0.5, uncertainty=0.5,
        ),
    ]
    result = workspace.select(entries, query="因果推論 自己評価", max_items=1)
    assert result.selected[0]["entry_id"] == "ja:relevant"


def test_metacognitive_ledger_computes_brier_and_calibration_error():
    ledger = MetacognitiveLedger()
    ledger.record_forecast(MetacognitiveForecast("f1", "planning", 0.9, "held-out planning task succeeds"))
    ledger.record_forecast(MetacognitiveForecast("f2", "planning", 0.1, "held-out planning task fails"))
    ledger.record_outcome(MetacognitiveOutcome("f1", True, "evaluator-a", "eval:1"))
    ledger.record_outcome(MetacognitiveOutcome("f2", False, "evaluator-a", "eval:2"))
    report = ledger.report(bins=5)

    assert report.sample_count == 2
    assert report.brier_score == 0.01
    assert report.expected_calibration_error == 0.1


def test_metacognitive_ledger_rejects_orphaned_and_conflicting_outcomes():
    ledger = MetacognitiveLedger()
    with pytest.raises(ValueError, match="existing forecast"):
        ledger.record_outcome(MetacognitiveOutcome("missing", True, "evaluator", "eval:x"))
    ledger.record_forecast(MetacognitiveForecast("f", "reasoning", 0.5, "task passes"))
    ledger.record_outcome(MetacognitiveOutcome("f", True, "evaluator", "eval:1"))
    with pytest.raises(ValueError, match="immutable"):
        ledger.record_outcome(MetacognitiveOutcome("f", False, "evaluator", "eval:2"))


def test_consciousness_research_map_never_infers_consciousness():
    ledger = ConsciousnessResearchMap()
    ledger.record(ConsciousnessIndicatorEvidence(
        theory="global_workspace",
        indicator="global_information_broadcast",
        status="observed",
        evidence_ref="experiment:workspace-broadcast-001",
        method="causal ablation and cross-module availability test",
        limitations="software access does not establish phenomenal experience",
    ))
    report = ledger.report()

    assert report["consciousness_verdict"] == "undetermined"
    assert report["theories"]["global_workspace"]["observed"] == 1
    assert report["theories"]["global_workspace"]["unknown_or_unassessed"] == 3
    assert report["self_report_is_insufficient"] is True


def test_consciousness_evidence_requires_falsifiable_method_and_limitations():
    with pytest.raises(ValueError, match="reference, method, and limitations"):
        ConsciousnessIndicatorEvidence(
            "higher_order", "metacognitive_access", "observed",
            evidence_ref="experiment:1",
        )
