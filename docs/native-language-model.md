# PECP Native Language Model — Initial Research Foundation

## Purpose

PECP now has a first native language-model research component. It is deliberately separate from PECP's trusted knowledge, six-faculty governance, and production dialogue response. It can learn local character continuations from an explicitly authorized corpus without contacting an external model provider.

The initial implementation is a bounded character n-gram model with interpolated backoff. This is a transparent CPU-only baseline, **not** a Transformer, pretrained foundation model, semantic reasoner, or general-purpose assistant. It is a measurable first step toward a future PECP-owned neural language model.

## Architecture and authority boundaries

- `NativeModelDataset` stores separately authorized training and validation documents.
- `NativeCharacterLanguageModel` learns character-continuation statistics from the training partition only.
- `predict_next` exposes next-character candidates and probabilities.
- `generate` creates a bounded continuation marked `is_verified_answer: false`.
- `score` reports character-level negative log-likelihood and perplexity.
- `evaluate` reads only the held-out validation partition.
- `save` / `load` persist versioned, portable JSON checkpoints.
- `PECPRuntime` exposes explicit methods for adding documents, training, evaluating, generating research candidates, and saving/restoring artifacts.

The native model does not govern PECP, update trusted facts, execute tools, or decide what PECP should answer. The model is subordinate to the existing PECP runtime and governance architecture. Generated text is research output, not trusted knowledge.

## Explicit data authorization

No live message, browser transcript, journal entry, memory, or user conversation is automatically collected for model training.

A caller must pass `authorization_granted=True` when adding each document. Use only text for which training use is authorized and appropriate. The source description is retained for auditability. The dataset separates training and validation by a deterministic content hash unless a split is explicitly supplied.

For small experiments, specify the split explicitly so a test document is not accidentally placed into the training partition:

```python
from pecp import NativeModelDataset, NativeCharacterLanguageModel

dataset = NativeModelDataset()
dataset.add_document(
    "あいうあいうあいう",
    source="operator-approved-synthetic-fixture",
    authorization_granted=True,
    split="train",
)
dataset.add_document(
    "別に用意した評価文",
    source="held-out-evaluation-fixture",
    authorization_granted=True,
    split="validation",
)

model = NativeCharacterLanguageModel(order=4)
training = model.fit(dataset)
evaluation = model.evaluate(dataset)
candidate = model.generate("あい", max_new_characters=40)

assert candidate["is_verified_answer"] is False
print(training)
print(evaluation)
print(candidate["text"])
```

The model does not silently promote validation documents into training data. Repeated incremental training with `reset=False` skips documents already represented in the checkpoint. Call `reset()` or use the default `reset=True` to rebuild from the current training partition.

## Runtime interface

```python
from pecp import PECPRuntime

pecp = PECPRuntime()
pecp.add_native_model_document(
    "承認済みの学習用文章",
    source="operator-approved-corpus",
    authorization_granted=True,
    split="train",
)
pecp.train_native_language_model()
report = pecp.evaluate_native_language_model()
candidate = pecp.generate_native_language_candidate("入力", max_new_characters=80)

pecp.save_native_language_artifacts(
    "data/native_dataset.json",
    "data/native_model.json",
)
```

Restore previously saved artifacts using `load_native_language_artifacts(dataset_path, checkpoint_path)`. Paths are operator-supplied. The default runtime stores this research component in memory until explicit save/restore calls are made.

## Resource and deployment constraints

The implementation uses only the Python standard library and bounded in-memory count tables. The model does not require a GPU, external API key, paid inference endpoint, or heavyweight ML package. The dataset has document and total-character limits, while the model is bounded by `max_contexts`; generation and scoring also have input/output length limits. Identical document content is assigned to one split even when source labels differ, preventing a direct train/validation duplicate leak.

A local checkpoint written to a Render Free instance's filesystem is not durable across all restarts, rebuilds, or instance replacement. Durable model continuity requires an independently configured persistent storage target. This change does not create a paid database, disk, or external service.

## Current limitations

1. Character-level tokenization is inefficient for long texts and does not model semantic units well.
2. N-gram context is local; it cannot reliably maintain long-range discourse or follow complex instructions.
3. Generated text is only a statistical continuation and may be repetitive, incoherent, or factually wrong.
4. Perplexity measures token prediction on a defined corpus; it is not a general intelligence or conversation-quality score.
5. No production dialogue route consumes generated candidates yet.
6. No claim is made that this model approaches ChatGPT, an AGI system, or ASI.

## Research gates before dialogue integration

The model must not be placed in the user-facing answer path until it demonstrates measurable gains under all of the following:

- Clean, permissioned, versioned corpus with domain and source provenance.
- Frozen training/validation/test partitions and contamination checks.
- Reproducible next-token loss and perplexity against a simple baseline.
- Blind human review of relevance, fluency, coherence, and instruction adherence.
- Multi-turn memory, correction, ambiguity, and topic-shift evaluations.
- Factuality and uncertainty calibration tests.
- Regression checks across PECP's six faculties and governance invariants.
- A safe fallback when confidence, context coverage, or resource limits are inadequate.

## Next research stages

1. Benchmark and improve the transparent n-gram baseline.
2. Design a compact subword tokenizer and a small neural causal language model behind an optional ML dependency boundary.
3. Build a permissioned, deduplicated, quality-filtered corpus with strict holdout isolation.
4. Train and evaluate the neural model on available compute; use CPU/GPU resources only when explicitly configured.
5. Add PECP-governed candidate ranking and verification without allowing model-generated content to self-certify.
6. Integrate only the domains that pass the gates, while keeping the rest of PECP functional without the native model.

The present implementation completes the initial baseline and API foundation only. It does not complete the neural-model or general conversation objectives.
