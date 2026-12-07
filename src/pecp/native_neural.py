"""PECP-owned byte-BPE tokenizer and compact decoder-only Transformer.

PyTorch is an optional local training dependency. No remote model, API, hosted
inference endpoint, or external language-model provider is used.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Iterable

from .native_model import NativeModelDataset

TOKENIZER_SCHEMA = 1
CHECKPOINT_SCHEMA = 1
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
BYTE_OFFSET = 4


class ByteBPETokenizer:
    """Deterministic UTF-8 byte-level BPE tokenizer with explicit special IDs."""

    def __init__(self, *, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._vocab_size = BYTE_OFFSET + 256 + len(self.merges)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def train(self, texts: Iterable[str], *, vocab_size: int = 512,
              min_frequency: int = 2, max_training_characters: int = 100_000) -> dict[str, Any]:
        if not BYTE_OFFSET + 256 <= vocab_size <= 65_536:
            raise ValueError("vocab_size_must_be_between_260_and_65536")
        if min_frequency < 1 or max_training_characters < 1:
            raise ValueError("tokenizer_training_limits_must_be_positive")
        sequences: list[list[int]] = []
        consumed = 0
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("tokenizer_training_text_must_be_string")
            if not text:
                continue
            encoded = text.encode("utf-8")
            if consumed + len(encoded) > max_training_characters:
                remaining = max_training_characters - consumed
                if remaining > 0:
                    sequences.append([BYTE_OFFSET + b for b in encoded[:remaining]])
                    consumed += remaining
                break
            sequences.append([BYTE_OFFSET + b for b in encoded])
            consumed += len(encoded)
        if not sequences:
            raise ValueError("tokenizer_requires_nonempty_training_text")
        self.merges = []
        while BYTE_OFFSET + 256 + len(self.merges) < vocab_size:
            frequencies: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                frequencies.update(zip(sequence, sequence[1:]))
            if not frequencies:
                break
            pair, count = min(
                frequencies.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if count < min_frequency:
                break
            new_id = BYTE_OFFSET + 256 + len(self.merges)
            self.merges.append(pair)
            updated_sequences = []
            for sequence in sequences:
                merged: list[int] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == pair[0]
                        and sequence[index + 1] == pair[1]
                    ):
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                updated_sequences.append(merged)
            sequences = updated_sequences
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._vocab_size = BYTE_OFFSET + 256 + len(self.merges)
        return {
            "status": "trained",
            "vocab_size": self.vocab_size,
            "merge_count": len(self.merges),
            "training_utf8_bytes": consumed,
            "algorithm": "deterministic_byte_level_bpe",
        }

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("tokenizer_input_must_be_string")
        tokens = [BYTE_OFFSET + byte for byte in text.encode("utf-8")]
        while len(tokens) > 1:
            best_rank = None
            best_pair = None
            for pair in zip(tokens, tokens[1:]):
                rank = self._ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged_id = BYTE_OFFSET + 256 + best_rank
            merged: list[int] = []
            index = 0
            while index < len(tokens):
                if (
                    index + 1 < len(tokens)
                    and (tokens[index], tokens[index + 1]) == best_pair
                ):
                    merged.append(merged_id)
                    index += 2
                else:
                    merged.append(tokens[index])
                    index += 1
            tokens = merged
        if add_special_tokens:
            return [BOS_ID, *tokens, EOS_ID]
        return tokens

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        byte_parts: list[bytes] = []
        token_bytes: dict[int, bytes] = {
            BYTE_OFFSET + value: bytes([value]) for value in range(256)
        }
        for rank, (left, right) in enumerate(self.merges):
            token_bytes[BYTE_OFFSET + 256 + rank] = (
                token_bytes[left] + token_bytes[right]
            )
        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id in {PAD_ID, UNK_ID, BOS_ID, EOS_ID}:
                if skip_special_tokens:
                    continue
                if token_id == UNK_ID:
                    byte_parts.append("�".encode("utf-8"))
                continue
            part = token_bytes.get(token_id)
            if part is None:
                raise ValueError("token_id_outside_tokenizer_vocabulary")
            byte_parts.append(part)
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TOKENIZER_SCHEMA,
            "algorithm": "deterministic_byte_level_bpe",
            "special_tokens": {"pad": PAD_ID, "unk": UNK_ID, "bos": BOS_ID, "eos": EOS_ID},
            "merges": [list(pair) for pair in self.merges],
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ByteBPETokenizer":
        if not isinstance(payload, dict) or payload.get("schema_version") != TOKENIZER_SCHEMA:
            raise ValueError("unsupported_native_tokenizer_schema")
        expected = {"pad": PAD_ID, "unk": UNK_ID, "bos": BOS_ID, "eos": EOS_ID}
        if payload.get("special_tokens") != expected:
            raise ValueError("native_tokenizer_special_token_mismatch")
        raw_merges = payload.get("merges")
        if not isinstance(raw_merges, list) or len(raw_merges) > 65_276:
            raise ValueError("invalid_native_tokenizer_merges")
        merges: list[tuple[int, int]] = []
        available = set(range(BYTE_OFFSET + 256))
        for raw in raw_merges:
            if (
                not isinstance(raw, list) or len(raw) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) for x in raw)
                or raw[0] not in available or raw[1] not in available
            ):
                raise ValueError("invalid_native_tokenizer_merge")
            merges.append((raw[0], raw[1]))
            available.add(BYTE_OFFSET + 256 + len(merges) - 1)
        tokenizer = cls(merges=merges)
        if payload.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("native_tokenizer_vocab_size_mismatch")
        return tokenizer


class NativeDecoderOnlyTransformer:
    """Small causal Transformer; requires the optional local PyTorch package."""

    architecture = "pecp_decoder_only_transformer"

    def __init__(self, *, vocab_size: int, d_model: int = 64,
                 n_heads: int = 2, n_layers: int = 1, max_seq_len: int = 64,
                 dropout: float = 0.1) -> None:
        if vocab_size < 260 or d_model < 16 or d_model > 1024:
            raise ValueError("invalid_transformer_vocabulary_or_width")
        if n_heads < 1 or d_model % n_heads:
            raise ValueError("transformer_width_must_be_divisible_by_heads")
        if not 1 <= n_layers <= 12 or not 8 <= max_seq_len <= 4096:
            raise ValueError("transformer_depth_or_context_out_of_range")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("transformer_dropout_out_of_range")
        self.config = {
            "vocab_size": vocab_size, "d_model": d_model, "n_heads": n_heads,
            "n_layers": n_layers, "max_seq_len": max_seq_len, "dropout": float(dropout),
        }
        self._torch = None
        self._model = None
        self._build_model()

    @staticmethod
    def _torch_module():
        try:
            import torch
            # Render Free exposes a fraction of one CPU core. Prevent PyTorch
            # from creating a large intra/inter-op worker pool on that host.
            if not getattr(torch, "_pecp_cpu_threads_configured", False):
                torch.set_num_threads(1)
                try:
                    torch.set_num_interop_threads(1)
                except RuntimeError:
                    # Another library may already have initialized the pool.
                    pass
                torch._pecp_cpu_threads_configured = True
            from torch import nn
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required for native Transformer training. "
                "Install PECP with the optional 'neural' dependency; no external model is used."
            ) from exc
        return torch, nn

    def _build_model(self) -> None:
        torch, nn = self._torch_module()
        config = self.config

        class CausalBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attention = nn.MultiheadAttention(
                    config["d_model"], config["n_heads"],
                    dropout=config["dropout"], batch_first=True,
                )
                self.norm1 = nn.LayerNorm(config["d_model"])
                self.norm2 = nn.LayerNorm(config["d_model"])
                self.feed_forward = nn.Sequential(
                    nn.Linear(config["d_model"], 4 * config["d_model"]),
                    nn.GELU(),
                    nn.Linear(4 * config["d_model"], config["d_model"]),
                    nn.Dropout(config["dropout"]),
                )
                self.dropout = nn.Dropout(config["dropout"])

            def forward(self, hidden):
                length = hidden.shape[1]
                mask = torch.triu(
                    torch.ones(length, length, dtype=torch.bool, device=hidden.device),
                    diagonal=1,
                )
                attended, _ = self.attention(
                    hidden, hidden, hidden, attn_mask=mask, need_weights=False
                )
                hidden = self.norm1(hidden + self.dropout(attended))
                return self.norm2(hidden + self.feed_forward(hidden))

        class Decoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.token_embedding = nn.Embedding(config["vocab_size"], config["d_model"])
                self.position_embedding = nn.Embedding(config["max_seq_len"], config["d_model"])
                self.blocks = nn.ModuleList([CausalBlock() for _ in range(config["n_layers"])])
                self.final_norm = nn.LayerNorm(config["d_model"])
                self.output = nn.Linear(config["d_model"], config["vocab_size"], bias=False)
                self.output.weight = self.token_embedding.weight
                self.dropout = nn.Dropout(config["dropout"])

            def forward(self, input_ids):
                batch, length = input_ids.shape
                positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
                hidden = self.dropout(
                    self.token_embedding(input_ids) + self.position_embedding(positions)
                )
                for block in self.blocks:
                    hidden = block(hidden)
                return self.output(self.final_norm(hidden))

        self._torch = torch
        self._model = Decoder()

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self._model.parameters())

    def train(self, mode: bool = True):
        self._model.train(mode)
        return self

    def eval(self):
        self._model.eval()
        return self

    def state_dict(self):
        return self._model.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self._model.load_state_dict(state, strict=True)

    def logits(self, input_ids):
        return self._model(input_ids)

    def generate(self, prompt_ids: list[int], *, max_new_tokens: int = 80,
                 temperature: float = 0.8, top_k: int = 40,
                 seed: int = 0) -> list[int]:
        if not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens_out_of_range")
        if not math.isfinite(temperature) or not 0.05 <= temperature <= 2.0:
            raise ValueError("temperature_out_of_range")
        if not 1 <= top_k <= 256:
            raise ValueError("top_k_out_of_range")
        torch = self._torch
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        self.eval()
        generated = list(prompt_ids) or [BOS_ID]
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                window = generated[-self.config["max_seq_len"]:]
                inputs = torch.tensor([window], dtype=torch.long)
                logits = self._model(inputs)[0, -1, :] / temperature
                logits[:EOS_ID] = float("-inf")
                values, indices = torch.topk(logits, min(top_k, logits.numel()))
                probabilities = torch.softmax(values, dim=-1)
                chosen = int(indices[torch.multinomial(probabilities, 1, generator=generator)].item())
                if chosen == EOS_ID:
                    break
                generated.append(chosen)
        return generated[len(prompt_ids):]

    def save_checkpoint(self, path: str | os.PathLike[str], tokenizer: ByteBPETokenizer,
                        *, optimizer_state: dict | None = None,
                        training_state: dict | None = None) -> None:
        torch = self._torch
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "architecture": self.architecture,
            "config": self.config,
            "tokenizer": tokenizer.to_dict(),
            "model_state": self.state_dict(),
            "optimizer_state": optimizer_state,
            "training_state": training_state or {},
        }
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=str(destination.parent))
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load_checkpoint(cls, path: str | os.PathLike[str]):
        torch, _ = cls._torch_module()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema_version") != CHECKPOINT_SCHEMA:
            raise ValueError("unsupported_native_transformer_checkpoint")
        if payload.get("architecture") != cls.architecture:
            raise ValueError("native_transformer_architecture_mismatch")
        tokenizer = ByteBPETokenizer.from_dict(payload.get("tokenizer"))
        config = payload.get("config")
        if not isinstance(config, dict) or config.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("native_transformer_tokenizer_config_mismatch")
        model = cls(**config)
        model.load_state_dict(payload.get("model_state"))
        return model, tokenizer, payload.get("training_state", {}), payload.get("optimizer_state")


class NativeTransformerTrainer:
    """Reproducible supervised next-token trainer with isolated holdout evaluation."""

    def __init__(self, *, vocab_size: int = 384, d_model: int = 64,
                 n_heads: int = 2, n_layers: int = 1, max_seq_len: int = 64,
                 dropout: float = 0.05, learning_rate: float = 3e-4,
                 weight_decay: float = 0.01, gradient_clip: float = 1.0) -> None:
        if not math.isfinite(learning_rate) or not 1e-6 <= learning_rate <= 0.01:
            raise ValueError("learning_rate_out_of_range")
        if not math.isfinite(weight_decay) or not 0 <= weight_decay <= 1:
            raise ValueError("weight_decay_out_of_range")
        if not math.isfinite(gradient_clip) or not 0.01 <= gradient_clip <= 10:
            raise ValueError("gradient_clip_out_of_range")
        self.model_config = {
            "vocab_size": vocab_size, "d_model": d_model, "n_heads": n_heads,
            "n_layers": n_layers, "max_seq_len": max_seq_len, "dropout": dropout,
        }
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.gradient_clip = gradient_clip
        self.model: NativeDecoderOnlyTransformer | None = None
        self.tokenizer: ByteBPETokenizer | None = None
        self.optimizer = None
        self.training_state: dict[str, Any] = {
            "global_step": 0, "epochs_completed": 0, "best_validation_loss": None,
            "external_model_required": False,
        }

    def fit(self, dataset: NativeModelDataset, *, epochs: int = 1, batch_size: int = 2,
            max_steps: int = 20, seed: int = 17, vocab_size: int | None = None,
            max_examples_per_epoch: int = 256, resume: bool = False) -> dict[str, Any]:
        """Train from an in-memory dataset or a re-iterable rights-gated corpus stream."""
        if not hasattr(dataset, "iter_documents") and not hasattr(dataset, "documents"):
            raise TypeError("fit_requires_reiterable_native_dataset")
        if not 1 <= epochs <= 100 or not 1 <= batch_size <= 64:
            raise ValueError("training_epochs_or_batch_size_out_of_range")
        if not 1 <= max_steps <= 100_000 or not 1 <= max_examples_per_epoch <= 100_000:
            raise ValueError("training_step_or_example_limit_out_of_range")
        torch, nn = NativeDecoderOnlyTransformer._torch_module()
        torch.manual_seed(seed)
        rng = random.Random(seed)

        def rows(split: str | None = None):
            iterator = getattr(dataset, "iter_documents", None)
            if callable(iterator):
                return iterator(split)
            return iter(dataset.documents(split))

        train_count = sum(1 for _ in rows("train"))
        validation_count = sum(1 for _ in rows("validation"))
        if not train_count:
            raise ValueError("native_transformer_requires_training_documents")

        if resume:
            if self.model is None or self.tokenizer is None:
                raise ValueError("resume_requires_loaded_native_transformer_checkpoint")
            tokenizer = self.tokenizer
            model = self.model
            optimizer = self.optimizer
            if optimizer is None:
                optimizer = torch.optim.AdamW(
                    model._model.parameters(), lr=self.learning_rate,
                    weight_decay=self.weight_decay,
                )
            tokenizer_report = {
                "status": "reused_existing_tokenizer",
                "vocab_size": tokenizer.vocab_size,
                "merge_count": len(tokenizer.merges),
                "training_utf8_bytes": None,
            }
        else:
            # Fit BPE on a deterministic reservoir of documents spread across the
            # entire corpus, not merely the first shard or first large document.
            tokenizer_sample: list[str] = []
            seen_documents = 0
            for row in rows("train"):
                seen_documents += 1
                if len(tokenizer_sample) < 256:
                    tokenizer_sample.append(row.text)
                else:
                    slot = rng.randrange(seen_documents)
                    if slot < len(tokenizer_sample):
                        tokenizer_sample[slot] = row.text
            tokenizer = ByteBPETokenizer()
            tokenizer_report = tokenizer.train(
                tokenizer_sample,
                vocab_size=vocab_size or self.model_config["vocab_size"],
                max_training_characters=100_000,
            )
            config = dict(self.model_config)
            config["vocab_size"] = tokenizer.vocab_size
            model = NativeDecoderOnlyTransformer(**config)
            optimizer = torch.optim.AdamW(
                model._model.parameters(), lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        config = dict(model.config)
        # Reservoir-sample bounded token windows. Only sampled windows are kept;
        # complete tokenized corpora are never materialized in memory.
        train_windows: list[list[int]] = []
        seen_windows = 0
        for row in rows("train"):
            sequence = tokenizer.encode(row.text, add_special_tokens=True)
            for offset in range(max(1, len(sequence) - 1)):
                chunk = sequence[offset:offset + config["max_seq_len"] + 1]
                if len(chunk) < 2:
                    continue
                seen_windows += 1
                if len(train_windows) < max_examples_per_epoch:
                    train_windows.append(chunk)
                else:
                    slot = rng.randrange(seen_windows)
                    if slot < max_examples_per_epoch:
                        train_windows[slot] = chunk
        if not train_windows:
            raise ValueError("native_transformer_training_sequences_too_short")

        model.train()
        losses: list[float] = []
        step = 0
        for epoch in range(epochs):
            rng.shuffle(train_windows)
            for start_index in range(0, len(train_windows), batch_size):
                selected = train_windows[start_index:start_index + batch_size]
                inputs = [chunk[:-1] for chunk in selected]
                targets = [chunk[1:] for chunk in selected]
                width = max(map(len, inputs))
                input_tensor = torch.full((len(inputs), width), PAD_ID, dtype=torch.long)
                target_tensor = torch.full((len(inputs), width), -100, dtype=torch.long)
                for index, (source, target) in enumerate(zip(inputs, targets)):
                    input_tensor[index, :len(source)] = torch.tensor(source, dtype=torch.long)
                    target_tensor[index, :len(target)] = torch.tensor(target, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                logits = model.logits(input_tensor)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, config["vocab_size"]), target_tensor.reshape(-1),
                    ignore_index=-100,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("non_finite_native_transformer_training_loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model._model.parameters(), self.gradient_clip)
                optimizer.step()
                losses.append(float(loss.detach().item()))
                step += 1
                self.training_state["global_step"] += 1
                if step >= max_steps:
                    break
            self.training_state["epochs_completed"] += 1
            if step >= max_steps:
                break

        self.model, self.tokenizer, self.optimizer = model, tokenizer, optimizer
        validation_sequences = (
            tokenizer.encode(row.text, add_special_tokens=True)
            for row in rows("validation")
        )
        evaluation = self.evaluate_sequences(validation_sequences)
        validation_loss = evaluation.get("mean_loss")
        if validation_loss is not None:
            previous = self.training_state.get("best_validation_loss")
            if previous is None or validation_loss < previous:
                self.training_state["best_validation_loss"] = validation_loss
        dataset_digest = hashlib.sha256()
        all_count = 0
        for row in rows():
            all_count += 1
            text_digest = hashlib.sha256(row.text.encode("utf-8")).hexdigest()
            dataset_digest.update(
                f"{row.split}:{row.document_id}:{row.source}:{text_digest}\\n".encode("utf-8")
            )
        self.training_state.update({
            "last_train_loss": sum(losses) / len(losses) if losses else None,
            "last_validation": evaluation,
            "seed": seed,
            "tokenizer": tokenizer_report,
            "train_documents": train_count,
            "validation_documents": validation_count,
            "total_documents_fingerprinted": all_count,
            "sampled_training_windows": len(train_windows),
            "available_training_windows_seen": seen_windows,
            "dataset_fingerprint": dataset_digest.hexdigest(),
            "training_config": {
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "gradient_clip": self.gradient_clip,
                "batch_size": batch_size,
                "max_steps_per_call": max_steps,
                "max_examples_per_epoch": max_examples_per_epoch,
            },
            "external_model_required": False,
        })
        return {
            "status": "trained",
            "architecture": model.architecture,
            "parameter_count": model.parameter_count,
            "training_steps_this_call": step,
            "train_loss": self.training_state["last_train_loss"],
            "validation": evaluation,
            "tokenizer": tokenizer_report,
            "training_state": dict(self.training_state),
            "external_model_required": False,
        }

    def evaluate_sequences(self, sequences: Iterable[list[int]]) -> dict[str, Any]:
        if self.model is None:
            return {"status": "model_unavailable", "mean_loss": None}
        torch, nn = NativeDecoderOnlyTransformer._torch_module()
        self.model.eval()
        total_loss, total_tokens, document_count = 0.0, 0, 0
        with torch.inference_mode():
            for sequence in sequences:
                document_count += 1
                for offset in range(0, max(1, len(sequence) - 1), self.model.config["max_seq_len"]):
                    chunk = sequence[offset:offset + self.model.config["max_seq_len"] + 1]
                    if len(chunk) < 2:
                        continue
                    inputs = torch.tensor([chunk[:-1]], dtype=torch.long)
                    targets = torch.tensor([chunk[1:]], dtype=torch.long)
                    logits = self.model.logits(inputs)
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, self.model.config["vocab_size"]),
                        targets.reshape(-1), reduction="sum",
                    )
                    total_loss += float(loss.item())
                    total_tokens += targets.numel()
        if document_count == 0:
            return {"status": "no_validation_documents", "mean_loss": None, "perplexity": None}
        if total_tokens == 0:
            return {"status": "no_validation_tokens", "mean_loss": None, "perplexity": None}
        mean_loss = total_loss / total_tokens
        return {
            "status": "evaluated",
            "documents": document_count,
            "tokens": total_tokens,
            "mean_loss": mean_loss,
            "perplexity": math.exp(min(mean_loss, 50.0)),
            "training_data_used_for_evaluation": False,
        }

    def evaluate(self, dataset: NativeModelDataset, *, split: str = "validation") -> dict[str, Any]:
        if self.tokenizer is None:
            return {"status": "model_unavailable", "mean_loss": None}
        if split not in {"validation", "test"}:
            raise ValueError("evaluation_split_must_be_validation_or_test")
        iterator = getattr(dataset, "iter_documents", None)
        rows = iterator(split) if callable(iterator) else iter(dataset.documents(split))
        return self.evaluate_sequences(
            self.tokenizer.encode(row.text, add_special_tokens=True) for row in rows
        )

    def generate(self, prompt: str, *, max_new_tokens: int = 80,
                 temperature: float = 0.8, top_k: int = 40, seed: int = 0) -> dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            return {"status": "model_unavailable", "text": "", "is_verified_answer": False}
        encoded_prompt = self.tokenizer.encode(prompt, add_special_tokens=False)
        prompt_ids = [BOS_ID, *encoded_prompt[-(self.model.config["max_seq_len"] - 1):]]
        new_ids = self.model.generate(
            prompt_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, seed=seed,
        )
        return {
            "status": "generated",
            "text": self.tokenizer.decode(new_ids),
            "generated_token_count": len(new_ids),
            "architecture": self.model.architecture,
            "is_verified_answer": False,
            "external_model_required": False,
        }

    def save_checkpoint(self, path: str | os.PathLike[str]) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("native_transformer_not_trained")
        self.model.save_checkpoint(
            path, self.tokenizer,
            optimizer_state=self.optimizer.state_dict() if self.optimizer is not None else None,
            training_state=self.training_state,
        )

    def load_checkpoint(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        model, tokenizer, state, optimizer_state = NativeDecoderOnlyTransformer.load_checkpoint(path)
        self.model, self.tokenizer = model, tokenizer
        self.training_state = dict(state)
        saved_config = self.training_state.get("training_config", {})
        self.learning_rate = float(saved_config.get("learning_rate", self.learning_rate))
        self.weight_decay = float(saved_config.get("weight_decay", self.weight_decay))
        self.gradient_clip = float(saved_config.get("gradient_clip", self.gradient_clip))
        optimizer = NativeDecoderOnlyTransformer._torch_module()[0].optim.AdamW(
            model._model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        self.optimizer = optimizer
        return self.report()

    def report(self) -> dict[str, Any]:
        return {
            "status": "ready" if self.model is not None else "untrained",
            "architecture": NativeDecoderOnlyTransformer.architecture,
            "tokenizer": self.tokenizer.to_dict() if self.tokenizer else None,
            "model_config": dict(self.model.config) if self.model else dict(self.model_config),
            "parameter_count": self.model.parameter_count if self.model else None,
            "training_state": dict(self.training_state),
            "external_model_required": False,
        }
