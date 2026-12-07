"""A small, auditable native language-model research foundation for PECP.

This is deliberately a CPU-only character n-gram baseline, not a pretrained
Transformer or a claim of general language understanding. It provides an
explicitly consent-gated corpus, a held-out split, incremental count learning,
next-character prediction, bounded generation, perplexity evaluation, and
portable checkpoints. Live conversations are never ingested automatically.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
import heapq
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


_EOS = "\u0003"
_UNK = "\u0004"
_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NativeModelDocument:
    """One explicitly authorized training or evaluation document."""

    document_id: str
    source: str
    text: str
    split: str


class NativeModelDataset:
    """Consent-gated dataset with deterministic train/validation separation.

    The dataset is separate from PECP's trusted knowledge and memory journal.
    A caller must explicitly attest that the text may be used for model
    development. The default split is deterministic by content hash; callers
    may explicitly place small research examples into either split.
    """

    def __init__(
        self,
        *,
        validation_percent: int = 20,
        max_documents: int = 2_000,
        max_document_chars: int = 20_000,
        max_total_characters: int = 500_000,
    ) -> None:
        if not 1 <= validation_percent <= 50:
            raise ValueError("validation_percent_must_be_between_1_and_50")
        if min(max_documents, max_document_chars, max_total_characters) < 1:
            raise ValueError("dataset_limits_must_be_positive")
        self.validation_percent = validation_percent
        self.max_documents = max_documents
        self.max_document_chars = max_document_chars
        self.max_total_characters = max_total_characters
        self._documents: dict[str, NativeModelDocument] = {}
        self._content_splits: dict[str, str] = {}
        self._total_characters = 0

    def add_document(
        self,
        text: str,
        *,
        source: str,
        authorization_granted: bool = False,
        split: str | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Add text only after the caller explicitly grants training permission."""
        if authorization_granted is not True:
            raise PermissionError("explicit_training_authorization_required")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("document_text_must_be_nonempty")
        if len(text) > self.max_document_chars:
            raise ValueError("document_exceeds_character_limit")
        if _EOS in text or _UNK in text:
            raise ValueError("document_contains_reserved_model_token")
        if not isinstance(source, str) or not source.strip() or len(source) > 500:
            raise ValueError("source_description_must_be_1_to_500_characters")
        if split not in {None, "train", "validation"}:
            raise ValueError("split_must_be_train_or_validation")

        normalized = text.strip()
        content_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        digest = hashlib.sha256(
            (source.strip() + "\0" + normalized).encode("utf-8")
        ).hexdigest()
        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id_must_be_1_to_100_characters")
        item_id = (document_id or digest[:24]).strip()
        if len(item_id) > 100:
            raise ValueError("document_id_must_be_1_to_100_characters")

        if split is None:
            bucket = int(content_digest[:8], 16) % 100
            assigned_split = (
                "validation" if bucket < self.validation_percent else "train"
            )
        else:
            assigned_split = split

        prior_split = self._content_splits.get(content_digest)
        if prior_split is not None and prior_split != assigned_split:
            raise ValueError("duplicate_content_crosses_data_splits")

        existing = self._documents.get(item_id)
        if existing is not None:
            if (
                existing.source != source.strip()
                or existing.text != normalized
                or existing.split != assigned_split
            ):
                raise ValueError("document_id_conflicts_with_existing_content")
            return {
                "status": "duplicate",
                "document_id": item_id,
                "split": existing.split,
                "added": False,
            }
        if len(self._documents) >= self.max_documents:
            raise ValueError("dataset_document_limit_reached")
        if self._total_characters + len(normalized) > self.max_total_characters:
            raise ValueError("dataset_total_character_limit_reached")

        self._documents[item_id] = NativeModelDocument(
            document_id=item_id,
            source=source.strip(),
            text=normalized,
            split=assigned_split,
        )
        self._content_splits[content_digest] = assigned_split
        self._total_characters += len(normalized)
        return {
            "status": "added",
            "document_id": item_id,
            "split": assigned_split,
            "characters": len(normalized),
            "added": True,
        }

    def iter_documents(self, split: str | None = None):
        """Yield documents in stable order; callers may consume them incrementally."""
        if split not in {None, "train", "validation"}:
            raise ValueError("unknown_dataset_split")
        for item in sorted(self._documents.values(), key=lambda row: row.document_id):
            if split is None or item.split == split:
                yield item

    def documents(self, split: str | None = None) -> list[NativeModelDocument]:
        return list(self.iter_documents(split))

    def report(self) -> dict[str, Any]:
        rows = list(self._documents.values())
        return {
            "document_count": len(rows),
            "training_documents": sum(item.split == "train" for item in rows),
            "validation_documents": sum(item.split == "validation" for item in rows),
            "character_count": sum(len(item.text) for item in rows),
            "validation_percent": self.validation_percent,
            "max_total_characters": self.max_total_characters,
            "automatic_live_conversation_ingestion": False,
            "authorization_required": True,
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "validation_percent": self.validation_percent,
            "max_documents": self.max_documents,
            "max_document_chars": self.max_document_chars,
            "max_total_characters": self.max_total_characters,
            "documents": [
                {
                    "document_id": row.document_id,
                    "source": row.source,
                    "text": row.text,
                    "split": row.split,
                    "authorization": "explicitly_granted",
                }
                for row in self.documents()
            ],
        }
        _atomic_write_json(destination, payload)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "NativeModelDataset":
        payload = _read_json(path)
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("unsupported_native_dataset_schema")
        dataset = cls(
            validation_percent=int(payload["validation_percent"]),
            max_documents=int(payload["max_documents"]),
            max_document_chars=int(payload["max_document_chars"]),
            max_total_characters=int(payload["max_total_characters"]),
        )
        rows = payload.get("documents")
        if not isinstance(rows, list) or len(rows) > dataset.max_documents:
            raise ValueError("invalid_native_dataset_documents")
        for row in rows:
            if not isinstance(row, dict) or row.get("authorization") != "explicitly_granted":
                raise ValueError("dataset_authorization_metadata_missing")
            dataset.add_document(
                row.get("text"),
                source=row.get("source"),
                authorization_granted=True,
                split=row.get("split"),
                document_id=row.get("document_id"),
            )
        return dataset


class NativeCharacterLanguageModel:
    """Bounded, trainable character n-gram model with interpolated backoff.

    It is a transparent first research baseline. It learns character
    continuations from approved examples and does not have Transformer
    attention, semantic representations, pretrained knowledge, or broad
    instruction-following ability.
    """

    architecture = "bounded_character_ngram_with_interpolated_backoff"

    def __init__(
        self,
        *,
        order: int = 4,
        smoothing: float = 0.5,
        max_contexts: int = 50_000,
    ) -> None:
        if not 1 <= order <= 8:
            raise ValueError("order_must_be_between_1_and_8")
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing_must_be_positive_and_finite")
        if max_contexts < 1:
            raise ValueError("max_contexts_must_be_positive")
        self.order = order
        self.smoothing = float(smoothing)
        self.max_contexts = max_contexts
        self._counts: dict[str, Counter[str]] = {"": Counter()}
        self._vocabulary: set[str] = {_EOS, _UNK}
        self._trained_documents = 0
        self._trained_characters = 0
        self._skipped_context_updates = 0
        self._trained_document_ids: set[str] = set()
        # Small LRU avoids rebuilding the same character distribution for
        # repeated contexts while keeping the Free instance's memory bounded.
        self._distribution_cache_capacity = 96
        self._distribution_cache: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._sorted_vocabulary: tuple[str, ...] | None = None

    def _invalidate_distribution_cache(self) -> None:
        self._distribution_cache.clear()
        self._sorted_vocabulary = None

    def reset(self) -> None:
        self._counts = {"": Counter()}
        self._vocabulary = {_EOS, _UNK}
        self._trained_documents = 0
        self._trained_characters = 0
        self._skipped_context_updates = 0
        self._trained_document_ids = set()
        self._invalidate_distribution_cache()

    def _observe(self, text: str) -> None:
        symbols = list(text)
        self._vocabulary.update(symbols)
        for index in range(len(symbols) + 1):
            target = symbols[index] if index < len(symbols) else _EOS
            prefix = symbols[max(0, index - self.order):index]
            for width in range(min(self.order, len(prefix)) + 1):
                context = "".join(prefix[-width:]) if width else ""
                if context not in self._counts and len(self._counts) >= self.max_contexts:
                    self._skipped_context_updates += 1
                    continue
                self._counts.setdefault(context, Counter())[target] += 1
        self._trained_documents += 1
        self._trained_characters += len(symbols)

    def fit(self, dataset: NativeModelDataset, *, reset: bool = True) -> dict[str, Any]:
        """Learn only from the dataset's training partition, never validation."""
        if not isinstance(dataset, NativeModelDataset):
            raise TypeError("fit_requires_NativeModelDataset")
        rows = dataset.documents("train")
        if reset and rows:
            self.reset()
        new_rows = [row for row in rows if row.document_id not in self._trained_document_ids]
        for row in new_rows:
            self._observe(row.text)
            self._trained_document_ids.add(row.document_id)
        if new_rows:
            self._invalidate_distribution_cache()
        return {
            "status": "trained" if self._trained_documents else "no_training_documents",
            "documents_used_this_call": len(new_rows),
            "total_trained_documents": self._trained_documents,
            "total_trained_characters": self._trained_characters,
            "validation_documents_used": 0,
            "model": self.report(),
        }

    def _distribution(self, context: str) -> dict[str, float]:
        key = context[-self.order:]
        cached = self._distribution_cache.get(key)
        if cached is not None:
            self._distribution_cache.move_to_end(key)
            return cached

        if self._sorted_vocabulary is None:
            self._sorted_vocabulary = tuple(sorted(self._vocabulary))
        vocabulary = self._sorted_vocabulary
        if not vocabulary:
            return {}
        cache_capacity = max(1, min(
            self._distribution_cache_capacity, 8192 // len(vocabulary)
        ))
        root = self._counts.get("", Counter())
        root_total = sum(root.values())
        denominator = root_total + self.smoothing * len(vocabulary)
        probabilities = {
            token: (root.get(token, 0) + self.smoothing) / denominator
            for token in vocabulary
        }
        for width in range(1, min(self.order, len(key)) + 1):
            counts = self._counts.get(key[-width:])
            if not counts:
                continue
            total = sum(counts.values())
            weight = total / (total + self.smoothing * len(vocabulary))
            backoff_weight = 1.0 - weight
            probabilities = {
                token: weight * (counts.get(token, 0) / total)
                + backoff_weight * probabilities[token]
                for token in vocabulary
            }

        self._distribution_cache[key] = probabilities
        if len(self._distribution_cache) > cache_capacity:
            self._distribution_cache.popitem(last=False)
        return probabilities

    def predict_next(self, context: str, *, top_k: int = 5) -> dict[str, Any]:
        if not isinstance(context, str):
            raise TypeError("context_must_be_text")
        if not 1 <= top_k <= 50:
            raise ValueError("top_k_must_be_between_1_and_50")
        if not self._trained_documents:
            return {"status": "untrained", "predictions": []}
        distribution = self._distribution(context)
        ranked = heapq.nsmallest(
            top_k,
            ((token, probability) for token, probability in distribution.items()
             if token not in {_EOS, _UNK}),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return {
            "status": "ok" if ranked else "no_character_candidates",
            "predictions": [
                {"character": token, "probability": probability}
                for token, probability in ranked
            ],
            "model_architecture": self.architecture,
        }

    def generate(
        self,
        prompt: str,
        *,
        max_new_characters: int = 120,
        top_k: int = 1,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Generate a bounded continuation; deterministic by default."""
        import random

        if not isinstance(prompt, str):
            raise TypeError("prompt_must_be_text")
        if not 1 <= max_new_characters <= 2_000:
            raise ValueError("max_new_characters_must_be_between_1_and_2000")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k_must_be_between_1_and_20")
        if not self._trained_documents:
            return {
                "status": "untrained",
                "text": "",
                "generated_characters": 0,
                "model_architecture": self.architecture,
            }

        rng = random.Random(seed)
        working = prompt
        output: list[str] = []
        stopped_on_eos = False
        for _ in range(max_new_characters):
            distribution = self._distribution(working)
            ranked = heapq.nsmallest(
                top_k,
                ((token, probability) for token, probability in distribution.items()
                 if token not in {_UNK}),
                key=lambda pair: (-pair[1], pair[0]),
            )
            if not ranked:
                break
            if top_k == 1:
                selected = ranked[0][0]
            else:
                total = sum(probability for _, probability in ranked)
                threshold = rng.random() * total
                selected = ranked[-1][0]
                cumulative = 0.0
                for token, probability in ranked:
                    cumulative += probability
                    if cumulative >= threshold:
                        selected = token
                        break
            if selected == _EOS:
                stopped_on_eos = True
                break
            output.append(selected)
            working += selected

        generated = "".join(output)
        return {
            "status": "generated" if generated else "empty_continuation",
            "text": generated,
            "generated_characters": len(generated),
            "stopped_on_eos": stopped_on_eos,
            "model_architecture": self.architecture,
            "is_verified_answer": False,
        }

    def score(self, text: str) -> dict[str, Any]:
        """Return character-level mean negative log-likelihood and perplexity."""
        if not isinstance(text, str):
            raise TypeError("score_text_must_be_text")
        if len(text) > 50_000:
            raise ValueError("score_text_exceeds_character_limit")
        if not self._trained_documents:
            return {"status": "untrained", "perplexity": None, "characters": 0}
        symbols = list(text)
        total_loss = 0.0
        count = 0
        for index, target in enumerate(symbols + [_EOS]):
            context = "".join(symbols[max(0, index - self.order):index])
            distribution = self._distribution(context)
            token = target if target in self._vocabulary else _UNK
            probability = max(distribution.get(token, 0.0), 1e-15)
            total_loss -= math.log(probability)
            count += 1
        mean_loss = total_loss / max(count, 1)
        return {
            "status": "scored",
            "characters": len(symbols),
            "tokens_scored_including_end": count,
            "mean_negative_log_likelihood": mean_loss,
            "perplexity": math.exp(min(mean_loss, 50.0)),
        }

    def evaluate(self, dataset: NativeModelDataset) -> dict[str, Any]:
        """Evaluate exclusively on held-out validation documents."""
        rows = dataset.documents("validation")
        if not self._trained_documents:
            return {"status": "untrained", "documents": len(rows), "perplexity": None}
        if not rows:
            return {
                "status": "no_validation_documents",
                "documents": 0,
                "perplexity": None,
            }
        total_loss = 0.0
        total_tokens = 0
        for row in rows:
            result = self.score(row.text)
            total_loss += result["mean_negative_log_likelihood"] * result["tokens_scored_including_end"]
            total_tokens += result["tokens_scored_including_end"]
        mean_loss = total_loss / total_tokens
        return {
            "status": "evaluated",
            "documents": len(rows),
            "characters": sum(len(row.text) for row in rows),
            "tokens_scored_including_end": total_tokens,
            "mean_negative_log_likelihood": mean_loss,
            "perplexity": math.exp(min(mean_loss, 50.0)),
            "split": "validation",
            "training_data_used_for_evaluation": False,
        }

    def report(self) -> dict[str, Any]:
        return {
            "model_type": "native_research_prototype",
            "architecture": self.architecture,
            "order": self.order,
            "smoothing": self.smoothing,
            "context_count": len(self._counts),
            "vocabulary_size": len(self._vocabulary),
            "trained_documents": self._trained_documents,
            "trained_characters": self._trained_characters,
            "skipped_context_updates_at_memory_limit": self._skipped_context_updates,
            "max_contexts": self.max_contexts,
            "distribution_cache_entries": len(self._distribution_cache),
            "distribution_cache_capacity": max(1, min(
                self._distribution_cache_capacity,
                8192 // max(1, len(self._vocabulary)),
            )),
            "external_model_required": False,
            "limitations": [
                "character n-gram baseline; not a Transformer or pretrained foundation model",
                "learns local character continuations, not general semantic reasoning",
                "quality depends on the size, quality and rights of the approved corpus",
                "generated continuations are unverified candidates, not approved PECP answers",
            ],
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "order": self.order,
            "smoothing": self.smoothing,
            "max_contexts": self.max_contexts,
            "trained_documents": self._trained_documents,
            "trained_characters": self._trained_characters,
            "skipped_context_updates": self._skipped_context_updates,
            "trained_document_ids": sorted(self._trained_document_ids),
            "vocabulary": sorted(self._vocabulary),
            "counts": {
                context: dict(sorted(counter.items()))
                for context, counter in sorted(self._counts.items())
            },
        }
        _atomic_write_json(destination, payload)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "NativeCharacterLanguageModel":
        payload = _read_json(path)
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("unsupported_native_model_schema")
        model = cls(
            order=int(payload["order"]),
            smoothing=float(payload["smoothing"]),
            max_contexts=int(payload["max_contexts"]),
        )
        vocabulary = payload.get("vocabulary")
        counts = payload.get("counts")
        if not isinstance(vocabulary, list) or not isinstance(counts, dict):
            raise ValueError("invalid_native_model_checkpoint")
        if len(counts) > model.max_contexts:
            raise ValueError("checkpoint_exceeds_context_limit")
        model._vocabulary = set()
        for token in vocabulary:
            if not isinstance(token, str) or len(token) > 1:
                raise ValueError("invalid_native_model_vocabulary_token")
            model._vocabulary.add(token)
        if not {_EOS, _UNK}.issubset(model._vocabulary):
            raise ValueError("checkpoint_missing_reserved_tokens")
        model._counts = {}
        for context, entries in counts.items():
            if not isinstance(context, str) or len(context) > model.order:
                raise ValueError("invalid_native_model_context")
            if not isinstance(entries, dict):
                raise ValueError("invalid_native_model_counts")
            counter: Counter[str] = Counter()
            for token, count in entries.items():
                if not isinstance(token, str) or len(token) > 1:
                    raise ValueError("invalid_native_model_token")
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError("invalid_native_model_count")
                if token not in model._vocabulary:
                    raise ValueError("checkpoint_count_token_not_in_vocabulary")
                counter[token] = count
            model._counts[context] = counter
        if "" not in model._counts:
            raise ValueError("checkpoint_missing_root_context")
        for field in ("trained_documents", "trained_characters", "skipped_context_updates"):
            value = payload.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("invalid_native_model_training_metadata")
        model._trained_documents = payload["trained_documents"]
        model._trained_characters = payload["trained_characters"]
        model._skipped_context_updates = payload["skipped_context_updates"]
        document_ids = payload.get("trained_document_ids", [])
        if not isinstance(document_ids, list) or any(
            not isinstance(item, str) or not item or len(item) > 100
            for item in document_ids
        ):
            raise ValueError("invalid_native_model_document_ids")
        model._trained_document_ids = set(document_ids)
        return model


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint_root_must_be_an_object")
    return payload
