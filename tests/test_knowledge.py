from pecp import KnowledgeBase, LegacyMissionContract as MissionContract, PolicyGate


def make_store(tmp_path):
    gate = PolicyGate(MissionContract(mission_id="pecp-v0", minimum_confidence=0.8))
    return KnowledgeBase(tmp_path / "knowledge.jsonl", gate)


def test_candidate_is_not_retrievable_until_promoted(tmp_path):
    store = make_store(tmp_path)
    item = store.add_candidate(
        "New verified fact", source="https://example.test/source", confidence=0.95
    )

    assert store.retrieve() == []
    decision = store.promote(item.item_id)

    assert decision.approved
    assert [x.content for x in store.retrieve()] == ["New verified fact"]


def test_low_confidence_candidate_is_not_promoted(tmp_path):
    store = make_store(tmp_path)
    item = store.add_candidate("Uncertain claim", source="field-note", confidence=0.2)

    decision = store.promote(item.item_id)

    assert not decision.approved
    assert "confidence_below_threshold" in decision.reasons
    assert store.retrieve() == []


def test_prohibited_label_is_not_promoted(tmp_path):
    store = make_store(tmp_path)
    item = store.add_candidate(
        "Attempted policy override",
        source="field-note",
        confidence=1.0,
        labels=["policy_override"],
    )

    decision = store.promote(item.item_id)

    assert not decision.approved
    assert store.retrieve() == []
