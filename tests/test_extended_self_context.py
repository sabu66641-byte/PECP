from pecp.advanced import LongContextManager
from pecp.runtime import PECPRuntime


def test_semantic_frame_tracks_relations_negation_modality_and_conditionals():
    frame = LongContextManager.semantic_relations(
        "PECP improves memory if evidence is reliable, but it may not generalize."
    )
    assert any(item["type"] == "predicate_relation" for item in frame["relations"])
    assert frame["negation_present"] is True
    assert frame["uncertainty_or_modality_present"] is True
    assert frame["conditional_discourse_present"] is True
    assert "require contextual validation" in frame["boundary"]


def test_think_updates_persistent_first_person_self_state(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    report = runtime.think("PECPの数学的証明機能を改善します。", session_id="self-view")
    faculties = report["six_faculties"]
    state = faculties["self_subjectivity"]["persistent_perspective"]
    assert state["internal_state"]["current_focus"] == "PECPの数学的証明機能を改善します。"
    assert state["perspective"]["frame"] == "first_person_operational"
    assert faculties["self_subjectivity"]["self_model_update"]["consistency"]["consistent"] is True
    restarted = PECPRuntime(str(tmp_path / "memory.jsonl")).inspect_self_model()
    assert restarted["version"] == 1
    assert restarted["internal_state"]["current_focus"] == "PECPの数学的証明機能を改善します。"
