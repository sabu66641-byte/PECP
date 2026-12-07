import json

import pytest

from pecp import NativeCharacterLanguageModel, NativeModelDataset, PECPRuntime


def make_dataset():
    dataset = NativeModelDataset()
    for index in range(4):
        dataset.add_document(
            "あいうあいうあいう",
            source="synthetic-sequence-fixture",
            authorization_granted=True,
            split="train",
            document_id=f"train-{index}",
        )
    dataset.add_document(
        "未知語の評価用文章",
        source="held-out-fixture",
        authorization_granted=True,
        split="validation",
        document_id="validation-1",
    )
    return dataset


def test_dataset_requires_explicit_authorization():
    dataset = NativeModelDataset()
    with pytest.raises(PermissionError, match="explicit_training_authorization_required"):
        dataset.add_document("学習対象", source="test")
    assert dataset.report()["document_count"] == 0


def test_dataset_rejects_reserved_tokens_and_invalid_splits():
    dataset = NativeModelDataset()
    with pytest.raises(ValueError, match="reserved_model_token"):
        dataset.add_document("\u0003", source="test", authorization_granted=True)
    with pytest.raises(ValueError, match="split_must_be_train_or_validation"):
        dataset.add_document(
            "text", source="test", authorization_granted=True, split="test"
        )


def test_dataset_deduplicates_and_assigns_deterministic_split():
    first = NativeModelDataset()
    second = NativeModelDataset()
    a = first.add_document(
        "再現可能なデータ", source="fixture", authorization_granted=True
    )
    b = second.add_document(
        "再現可能なデータ", source="fixture", authorization_granted=True
    )
    assert a["document_id"] == b["document_id"]
    assert a["split"] == b["split"]
    duplicate = first.add_document(
        "再現可能なデータ", source="fixture", authorization_granted=True
    )
    assert duplicate["status"] == "duplicate"
    assert first.report()["document_count"] == 1


def test_dataset_rejects_reused_identifiers_with_different_content():
    dataset = NativeModelDataset()
    dataset.add_document(
        "元の文章", source="fixture", authorization_granted=True,
        split="train", document_id="stable-id",
    )
    with pytest.raises(ValueError, match="document_id_conflicts_with_existing_content"):
        dataset.add_document(
            "別の文章", source="fixture", authorization_granted=True,
            split="train", document_id="stable-id",
        )


def test_duplicate_text_cannot_cross_train_validation_boundary():
    dataset = NativeModelDataset()
    dataset.add_document(
        "同じ文章", source="first-source", authorization_granted=True,
        split="train", document_id="first",
    )
    with pytest.raises(ValueError, match="duplicate_content_crosses_data_splits"):
        dataset.add_document(
            "同じ文章", source="second-source", authorization_granted=True,
            split="validation", document_id="second",
        )


def test_model_trains_and_predicts_without_external_dependencies():
    dataset = make_dataset()
    model = NativeCharacterLanguageModel(order=3)
    trained = model.fit(dataset)
    assert trained["documents_used_this_call"] == 4
    assert trained["validation_documents_used"] == 0
    prediction = model.predict_next("あい", top_k=3)
    assert prediction["status"] == "ok"
    assert prediction["predictions"][0]["character"] == "う"
    assert model.report()["external_model_required"] is False


def test_validation_documents_are_not_used_for_training():
    dataset = NativeModelDataset()
    dataset.add_document(
        "あいう", source="train", authorization_granted=True,
        split="train", document_id="train",
    )
    dataset.add_document(
        "固有文字Z", source="validation", authorization_granted=True,
        split="validation", document_id="validation",
    )
    model = NativeCharacterLanguageModel()
    model.fit(dataset)
    assert "Z" not in model._vocabulary
    evaluation = model.evaluate(dataset)
    assert evaluation["status"] == "evaluated"
    assert evaluation["training_data_used_for_evaluation"] is False


def test_incremental_fit_does_not_count_the_same_document_twice():
    dataset = NativeModelDataset()
    dataset.add_document(
        "あいう", source="fixture", authorization_granted=True,
        split="train", document_id="one",
    )
    model = NativeCharacterLanguageModel()
    first = model.fit(dataset)
    second = model.fit(dataset, reset=False)
    assert first["documents_used_this_call"] == 1
    assert second["documents_used_this_call"] == 0
    assert model.report()["trained_documents"] == 1

    dataset.add_document(
        "かきく", source="fixture", authorization_granted=True,
        split="train", document_id="two",
    )
    third = model.fit(dataset, reset=False)
    assert third["documents_used_this_call"] == 1
    assert model.report()["trained_documents"] == 2


def test_empty_incremental_fit_does_not_erase_an_existing_model():
    dataset = make_dataset()
    model = NativeCharacterLanguageModel()
    model.fit(dataset)
    before = model.report()["trained_characters"]
    empty = NativeModelDataset()
    result = model.fit(empty)
    assert result["status"] == "trained"
    assert result["documents_used_this_call"] == 0
    assert model.report()["trained_characters"] == before


def test_generation_is_bounded_and_marked_unverified():
    model = NativeCharacterLanguageModel(order=3)
    model.fit(make_dataset())
    result = model.generate("あい", max_new_characters=12)
    assert result["generated_characters"] <= 12
    assert result["is_verified_answer"] is False
    assert result["model_architecture"] == model.architecture


def test_untrained_model_abstains_instead_of_inventing_a_continuation():
    model = NativeCharacterLanguageModel()
    result = model.generate("こんにちは")
    assert result["status"] == "untrained"
    assert result["text"] == ""


def test_score_and_held_out_evaluation_return_finite_metrics():
    dataset = make_dataset()
    model = NativeCharacterLanguageModel(order=3)
    model.fit(dataset)
    score = model.score("あいう")
    evaluation = model.evaluate(dataset)
    assert score["status"] == "scored"
    assert score["perplexity"] > 0
    assert evaluation["status"] == "evaluated"
    assert evaluation["perplexity"] > 0


def test_dataset_and_model_checkpoints_round_trip(tmp_path):
    dataset = make_dataset()
    model = NativeCharacterLanguageModel(order=3)
    model.fit(dataset)
    dataset_path = tmp_path / "corpus" / "dataset.json"
    model_path = tmp_path / "model" / "checkpoint.json"

    dataset.save(dataset_path)
    model.save(model_path)

    restored_dataset = NativeModelDataset.load(dataset_path)
    restored_model = NativeCharacterLanguageModel.load(model_path)
    assert restored_dataset.report() == dataset.report()
    assert restored_model.report() == model.report()
    assert restored_model.predict_next("あい") == model.predict_next("あい")
    assert restored_model.evaluate(restored_dataset) == model.evaluate(dataset)


def test_checkpoint_rejects_corrupt_counts(tmp_path):
    model = NativeCharacterLanguageModel()
    model.fit(make_dataset())
    path = tmp_path / "checkpoint.json"
    model.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["counts"][""]["あ"] = -1
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_native_model_count"):
        NativeCharacterLanguageModel.load(path)


def test_runtime_exposes_model_but_does_not_train_on_live_dialogue(tmp_path):
    runtime = PECPRuntime(memory_path=str(tmp_path / "memory.jsonl"))
    initial = runtime.native_language_model_report()
    assert initial["model"]["trained_documents"] == 0
    assert initial["dialogue_integration"] == "shadow_candidate_audit_only_until_held_out_quality_gates_pass"

    runtime.add_native_model_document(
        "こんにちは。", source="approved-fixture",
        authorization_granted=True, split="train", document_id="runtime-train",
    )
    trained = runtime.train_native_language_model()
    assert trained["status"] == "trained"
    candidate = runtime.generate_native_language_candidate("こん", max_new_characters=5)
    assert candidate["is_verified_answer"] is False

    saved = runtime.save_native_language_artifacts(
        str(tmp_path / "dataset.json"), str(tmp_path / "model.json")
    )
    assert saved["status"] == "saved"
    restored = PECPRuntime(memory_path=str(tmp_path / "restored-memory.jsonl"))
    restored.load_native_language_artifacts(
        str(tmp_path / "dataset.json"), str(tmp_path / "model.json")
    )
    assert restored.native_language_model_report()["model"]["trained_documents"] == 1


def test_distribution_cache_is_bounded_and_invalidated_after_incremental_training():
    dataset = NativeModelDataset()
    dataset.add_document(
        "あいうえお" * 8, source="cache-fixture",
        authorization_granted=True, split="train", document_id="cache-one",
    )
    model = NativeCharacterLanguageModel(order=3)
    model.fit(dataset)
    first = model._distribution("あいう")
    assert model._distribution("あいう") is first
    assert model.report()["distribution_cache_entries"] == 1

    for index in range(model._distribution_cache_capacity + 20):
        model._distribution(f"context-{index}")
    assert model.report()["distribution_cache_entries"] == model.report()["distribution_cache_capacity"]

    dataset.add_document(
        "あいうあいうかきくけこ", source="cache-fixture",
        authorization_granted=True, split="train", document_id="cache-two",
    )
    model.fit(dataset, reset=False)
    assert model.report()["distribution_cache_entries"] == 0
    assert model._distribution("あいう") is not first
