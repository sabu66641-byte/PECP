import math
import hashlib
import json

import pytest

from pecp import (
    ByteBPETokenizer,
    NativeModelDataset,
    NativeTransformerTrainer,
    PECPRuntime,
    NativeCorpusStream,
)


def test_byte_bpe_round_trip_for_japanese_emoji_and_mixed_text():
    texts = ["日本語の文章です。", "PECP native model 123", "研究と学習"]
    tokenizer = ByteBPETokenizer()
    report = tokenizer.train(texts * 4, vocab_size=300)
    assert report["status"] == "trained"
    for text in texts:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text
        assert tokenizer.decode(tokenizer.encode(text, add_special_tokens=True)) == text


def test_byte_bpe_is_deterministic_and_serializable():
    corpus = ["abababab", "abababab", "日本語日本語"] * 3
    first = ByteBPETokenizer()
    second = ByteBPETokenizer()
    first.train(corpus, vocab_size=290)
    second.train(corpus, vocab_size=290)
    assert first.to_dict() == second.to_dict()
    restored = ByteBPETokenizer.from_dict(first.to_dict())
    assert restored.to_dict() == first.to_dict()
    assert restored.encode("abab日本語") == first.encode("abab日本語")


def test_byte_bpe_rejects_corrupt_merge_references():
    tokenizer = ByteBPETokenizer()
    tokenizer.train(["abababab"] * 3, vocab_size=270)
    payload = tokenizer.to_dict()
    payload["merges"][0] = [99999, 1]
    with pytest.raises(ValueError, match="invalid_native_tokenizer_merge"):
        ByteBPETokenizer.from_dict(payload)


def make_dataset():
    dataset = NativeModelDataset()
    for index in range(3):
        dataset.add_document(
            "PECPは自分で学習し、知識を検証します。abababab",
            source="synthetic-approved-training-fixture",
            authorization_granted=True,
            split="train",
            document_id=f"train-{index}",
        )
    dataset.add_document(
        "未知の検証文章です。zzzzzz",
        source="held-out-validation-fixture",
        authorization_granted=True,
        split="validation",
        document_id="validation-1",
    )
    return dataset


def make_trainer():
    return NativeTransformerTrainer(
        vocab_size=280, d_model=32, n_heads=4, n_layers=1,
        max_seq_len=32, dropout=0.0,
    )


def test_native_transformer_trains_and_evaluates_without_external_models():
    pytest.importorskip("torch")
    trainer = make_trainer()
    result = trainer.fit(
        make_dataset(), epochs=1, batch_size=2, max_steps=2,
        seed=7, max_examples_per_epoch=8, vocab_size=280,
    )
    assert result["status"] == "trained"
    assert result["architecture"] == "pecp_decoder_only_transformer"
    assert result["parameter_count"] > 0
    assert result["training_steps_this_call"] == 2
    assert math.isfinite(result["train_loss"])
    assert result["validation"]["status"] == "evaluated"
    assert result["validation"]["training_data_used_for_evaluation"] is False
    assert result["external_model_required"] is False
    assert trainer.model is not None
    assert trainer.tokenizer is not None
    assert all(
        (4 + ord("z"), 4 + ord("z")) != pair
        for pair in trainer.tokenizer.merges
    )


def test_transformer_is_causal_and_cannot_see_future_tokens():
    torch = pytest.importorskip("torch")
    trainer = make_trainer()
    trainer.fit(
        make_dataset(), epochs=1, batch_size=2, max_steps=1,
        seed=3, max_examples_per_epoch=4, vocab_size=280,
    )
    trainer.model.eval()
    prefix = torch.tensor([[2, 4, 5]], dtype=torch.long)
    extended = torch.tensor([[2, 4, 5, 6]], dtype=torch.long)
    with torch.no_grad():
        left = trainer.model.logits(prefix)
        right = trainer.model.logits(extended)
    assert torch.allclose(left[0, :3], right[0, :3], atol=1e-5, rtol=1e-5)


def test_transformer_generation_is_bounded_and_checkpoint_round_trips(tmp_path):
    pytest.importorskip("torch")
    trainer = make_trainer()
    trainer.fit(
        make_dataset(), epochs=1, batch_size=2, max_steps=2,
        seed=11, max_examples_per_epoch=8, vocab_size=280,
    )
    generated = trainer.generate(
        "PECP", max_new_tokens=5, temperature=0.8, top_k=8, seed=4
    )
    assert generated["status"] == "generated"
    assert generated["generated_token_count"] <= 5
    assert generated["is_verified_answer"] is False

    checkpoint = tmp_path / "native" / "model.pt"
    trainer.save_checkpoint(checkpoint)
    restored = make_trainer()
    report = restored.load_checkpoint(checkpoint)
    assert report["status"] == "ready"
    assert report["parameter_count"] == trainer.model.parameter_count
    assert restored.tokenizer.to_dict() == trainer.tokenizer.to_dict()
    assert restored.training_state["global_step"] == trainer.training_state["global_step"]
    again = restored.generate(
        "PECP", max_new_tokens=5, temperature=0.8, top_k=8, seed=4
    )
    assert again["text"] == generated["text"]
    previous_steps = restored.training_state["global_step"]
    resumed = restored.fit(
        make_dataset(), epochs=1, batch_size=2, max_steps=1,
        seed=4, max_examples_per_epoch=4, resume=True,
    )
    assert resumed["training_state"]["global_step"] > previous_steps
    assert resumed["tokenizer"]["status"] == "reused_existing_tokenizer"


def test_transformer_refuses_training_without_training_partition():
    pytest.importorskip("torch")
    dataset = NativeModelDataset()
    dataset.add_document(
        "validation only", source="held-out", authorization_granted=True,
        split="validation", document_id="val",
    )
    with pytest.raises(ValueError, match="requires_training_documents"):
        make_trainer().fit(dataset, max_steps=1)


def test_runtime_connects_native_model_to_six_faculties_without_auto_promotion(tmp_path):
    pytest.importorskip("torch")
    runtime = PECPRuntime(memory_path=str(tmp_path / "memory.jsonl"))
    runtime.native_transformer = make_trainer()
    runtime.native_transformer.fit(
        make_dataset(), epochs=1, batch_size=2, max_steps=1,
        seed=5, max_examples_per_epoch=4, vocab_size=280,
    )
    result = runtime.think_with_native_transformer(
        "PECPの学習モデルについて考えてください。",
        session_id="native-transformer-test",
        max_new_tokens=3, top_k=4, seed=2,
    )
    assert result["external_model_required"] is False
    assert result["automatic_answer_promotion"] is False
    assert result["candidate_epistemic_status"] == "unverified_research_candidate"
    assert set(result["six_faculty_pre_generation"]) == {
        "thought_reasoning", "understanding_reading", "knowledge_memory",
        "emergence_expression", "governance_judgement", "self_subjectivity",
    }
    assert result["governance"]["decision"] == "defer_candidate_until_independent_validation"
    assert result["prompt_context_token_count"] <= runtime.native_transformer.model.config["max_seq_len"]

    runtime.native_model_dataset = make_dataset()
    dataset_path = tmp_path / "artifacts" / "dataset.json"
    checkpoint_path = tmp_path / "artifacts" / "model.pt"
    saved = runtime.save_native_transformer_artifacts(
        str(dataset_path), str(checkpoint_path)
    )
    assert saved["status"] == "saved"
    restored = PECPRuntime(memory_path=str(tmp_path / "restored.jsonl"))
    loaded = restored.load_native_transformer_artifacts(
        str(dataset_path), str(checkpoint_path)
    )
    assert loaded["status"] == "restored"
    assert restored.native_model_dataset.report()["document_count"] == 4
    assert restored.native_transformer_report()["status"] == "ready"



def _write_reviewed_corpus(path, count=80):
    rows = []
    seen_splits = set()
    index = 0
    while len(seen_splits) < 3 or index < count:
        family = f"source-family-{index}"
        bucket = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 100
        split = "test" if bucket < 5 else "validation" if bucket < 15 else "train"
        seen_splits.add(split)
        text = f"PECP native corpus sample {index}. 日本語と English の文章です。"
        rows.append({
            "document_id": f"doc-{index}",
            "document_family": family,
            "split_group_id": family,
            "source_url": f"https://example.org/docs/{index}",
            "publisher": "Test Publisher",
            "license_id": "CC0-1.0",
            "rights_basis": "Synthetic fixture created for tests",
            "rights_reviewed": True,
            "commercial_training_allowed": True,
            "language": "ja" if index % 2 else "en",
            "text": text,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        })
        index += 1
        if index > 500:
            break
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return rows


def test_rights_gated_corpus_stream_validates_provenance_and_splits_by_family(tmp_path):
    path = tmp_path / "reviewed-corpus.jsonl"
    rows = _write_reviewed_corpus(path)
    corpus = NativeCorpusStream(path)
    report = corpus.report()
    assert report["documents"] == len(rows)
    assert set(report["split_documents"]) == {"train", "validation", "test"}
    assert report["raw_text_loaded_all_at_once"] is False
    assert len(list(corpus.iter_documents("train"))) == report["split_documents"]["train"]


def test_corpus_stream_rejects_unreviewed_or_noncommercial_data(tmp_path):
    path = tmp_path / "not-cleared.jsonl"
    rows = _write_reviewed_corpus(path)
    rows[0]["rights_reviewed"] = False
    path.write_text(json.dumps(rows[0], ensure_ascii=False), encoding="utf-8")
    with pytest.raises(PermissionError, match="corpus_rights_not_reviewed"):
        list(NativeCorpusStream(path).iter_documents())


def test_corpus_stream_rejects_content_hash_mismatch(tmp_path):
    path = tmp_path / "tampered.jsonl"
    rows = _write_reviewed_corpus(path)
    rows[0]["text"] += " tampered"
    path.write_text(json.dumps(rows[0], ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="corpus_content_sha256_mismatch"):
        list(NativeCorpusStream(path).iter_documents())


def test_transformer_trains_from_stream_without_materializing_all_documents(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "streamed.jsonl"
    _write_reviewed_corpus(path, count=90)
    corpus = NativeCorpusStream(path)
    trainer = make_trainer()
    result = trainer.fit(
        corpus, epochs=1, batch_size=2, max_steps=2, seed=13,
        max_examples_per_epoch=8, vocab_size=280,
    )
    assert result["status"] == "trained"
    assert result["training_state"]["total_documents_fingerprinted"] > 0
    assert result["training_state"]["sampled_training_windows"] <= 8
    assert result["validation"]["status"] == "evaluated"
    assert trainer.evaluate(corpus, split="test")["status"] == "evaluated"


def test_free_tier_transformer_defaults_are_bounded():
    trainer = NativeTransformerTrainer()
    assert trainer.model_config == {
        "vocab_size": 384,
        "d_model": 64,
        "n_heads": 2,
        "n_layers": 1,
        "max_seq_len": 64,
        "dropout": 0.05,
    }


def test_optional_transformer_uses_single_cpu_thread():
    torch = pytest.importorskip("torch")
    trainer = make_trainer()
    trainer.fit(
        make_dataset(), epochs=1, batch_size=1, max_steps=1,
        seed=23, max_examples_per_epoch=2, vocab_size=280,
    )
    assert torch.get_num_threads() == 1
    assert torch.get_num_interop_threads() == 1
