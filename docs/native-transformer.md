# PECP Native Subword Transformer

## Scope

This is PECP's first native neural language-model training path. It contains:

- A deterministic byte-level BPE tokenizer trained only on the authorized training split.
- A compact causal decoder-only Transformer with learned positional embeddings, causal self-attention, residual blocks, GELU feed-forward layers, and tied input/output token embeddings.
- A local next-token training loop using AdamW, gradient clipping, deterministic seeds, bounded reservoir-sampled token windows, and streaming held-out validation.
- Autoregressive sampling with bounded context, token count, temperature, and top-k.
- Atomic model checkpoints containing model weights, tokenizer merges, architecture configuration, optimizer state, and training metadata.
- A runtime bridge that runs PECP's six-faculty analysis before generation and again over the generated candidate.

No external language model, API, hosted inference endpoint, or external model provider is used. PECP owns the tokenizer vocabulary, model architecture, learned weights, optimizer state, and checkpoint lifecycle.

## Installation

The core PECP package does not require PyTorch. On a CPU-only machine, install the framework from the official CPU wheel index when training is intended:

~~~bash
python -m pip install -e .
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
~~~

This installs the PyTorch framework, not a pretrained model. No model weights are downloaded from a model provider. Training starts from random initialization and requires an explicitly authorized local corpus. The initial implementation uses CPU tensors; CUDA libraries and a GPU are not required.

## Data policy and leakage prevention

The Transformer consumes the existing NativeModelDataset. Every document must have explicit training authorization. The training partition alone is used to fit BPE merges and update model weights. The validation partition is used only for loss/perplexity evaluation. Live messages, browser transcripts, memory-journal entries, and user conversations are never added automatically.

Use a genuinely separate validation corpus. Near-duplicates and paraphrase leakage still require dataset curation beyond exact-text deduplication.

## Train a compact model

~~~python
from pecp import PECPRuntime

pecp = PECPRuntime()
pecp.add_native_model_document(
    "PECPは自分で観測し、推論し、検証し、知識を統合します。",
    source="operator-approved-training-corpus",
    authorization_granted=True,
    split="train",
    document_id="train-001",
)
pecp.add_native_model_document(
    "独立した評価用の文章です。",
    source="operator-approved-heldout-corpus",
    authorization_granted=True,
    split="validation",
    document_id="validation-001",
)

result = pecp.train_native_transformer(
    epochs=1,
    batch_size=2,
    max_steps=100,
    seed=17,
    vocab_size=512,
)
print(result["train_loss"])
print(result["validation"])
pecp.save_native_transformer_artifacts(
    "data/pecp-native-dataset.json",
    "data/pecp-native-transformer.pt",
)
~~~

Defaults are intentionally small: 128-dimensional embeddings, 2 decoder blocks, 4 attention heads, and a 128-token context. Larger models need proportionally more memory and compute; no claim is made that the defaults are competitive with production foundation models.

## Resume and generate a research candidate

~~~python
from pecp import PECPRuntime

pecp = PECPRuntime()
pecp.load_native_transformer_checkpoint("data/pecp-native-transformer.pt")

candidate = pecp.generate_native_transformer_candidate(
    "PECPの次の研究段階は",
    max_new_tokens=80,
    temperature=0.8,
    top_k=40,
)
assert candidate["is_verified_answer"] is False
~~~

The checkpoint includes optimizer state and training metadata. After restoring it, call train_native_transformer(..., resume=True) to continue from the saved weights, tokenizer, optimizer state, and global step. Resume mode keeps the existing tokenizer fixed; new text is represented through its byte fallback rather than silently changing token IDs. It does not automatically collect new examples.

## Six-faculty integration

think_with_native_transformer provides a bounded integration path:

1. The six faculties analyze the user's input, retrieve relevant PECP memory, run supported formal reasoning, generate hypotheses, assess uncertainty, and update the operational self-model.
2. The PECP-owned Transformer generates a bounded candidate using its own learned weights.
3. If nonempty, the candidate is sent through the six-faculty runtime for a second analysis pass.
4. Governance explicitly defers factual promotion because language-model fluency and token-level validation loss do not prove correctness.
5. The result exposes both six-faculty reports, the generated candidate, and its unverified epistemic status.

~~~python
result = pecp.think_with_native_transformer(
    "継続学習の仕組みを説明してください。",
    session_id="research-session",
)
print(result["candidate"]["text"])
print(result["six_faculty_pre_generation"])
print(result["six_faculty_candidate_audit"])
print(result["governance"]["decision"])
~~~

This is an orchestration and audit bridge, not proof that the Transformer has acquired all six faculties. The symbolic, memory, emergence, governance, and self-model components remain PECP's existing authorities. The neural model cannot self-certify its output, promote its own text into trusted facts, or execute generated actions.

## Evaluation and checkpoint controls

- Training loss is computed only on training windows.
- Validation loss and perplexity use only the validation partition.
- The tokenizer is trained only on training documents.
- The training window sampler uses bounded reservoir sampling rather than materializing every possible window.
- Gradient norms are clipped.
- Generation has explicit limits on new tokens, context, temperature, and top-k.
- Checkpoints are written atomically and loaded with PyTorch's restricted weights_only deserialization.
- The checkpoint records the tokenizer, model configuration, optimizer state, seed, training steps, and validation metrics.

A lower validation perplexity means better next-token prediction on that specific held-out corpus. It does not establish semantic understanding, factuality, reasoning quality, instruction following, or general intelligence. A held-out corpus must be large, representative, rights-cleared, and free of contamination before its scores can support broader claims.

## Compute and deployment

The model is trained locally by default and runs on CPU unless the implementation is extended/configured for another device. The initial implementation deliberately uses CPU tensors and does not require a GPU. Training should be an explicit operator action, not part of each web request or the Render Free service startup path.

Render Free's local filesystem is not durable. Store checkpoints in a durable location under the operator's control if continuity across restarts is required. This change does not provision a paid disk, database, GPU, or hosted model service.

## Guarded chat-path integration

The web server can load a PECP-owned checkpoint when the operator sets
`PECP_NATIVE_TRANSFORMER_CHECKPOINT` to an existing checkpoint path before
startup. The authenticated health response reports whether the model is loaded.
When loaded, each chat request runs a bounded shadow-generation pass and sends
the candidate through PECP's six-faculty analysis. The candidate is marked
unverified and is never substituted for the visible answer. This is deliberate:
next-token loss alone does not establish dialogue quality, factuality, or safe
instruction following.

The visible answer remains on the deterministic PECP dialogue path until an
independent evaluation suite passes. The checkpoint must be stored on durable
storage; Render Free's local filesystem is not durable. No checkpoint is
currently bundled with the repository, and no model is automatically trained
at service startup.

## Large-corpus training readiness

The current implementation is a research baseline, not yet a large-corpus
training system. The dataset has conservative in-memory limits, tokenizer
merge training is capped by its configured byte budget, and the trainer
materializes tokenized documents before sampling windows. Raising the limits
without changing the data pipeline would increase memory pressure and is not
an acceptable way to scale training on a small web instance.

The candidate-source and rights register is maintained in
[docs/corpus-acquisition.md](corpus-acquisition.md). In particular, modern
Japanese corpora may have commercial-use review conditions, and public-domain
status must be checked under the applicable jurisdiction and for each item.

A real Japanese/English training run requires:
- A source manifest recording exact URL, publisher, license, access date,
  attribution requirements, and redistribution/training permissions.
- Corpus-level language identification, normalization, deduplication,
  near-duplicate detection, quality filtering, and contamination checks.
- Frozen train/validation/test splits made by source/document family, not
  random adjacent chunks.
- A streaming or sharded dataset reader, resumable training, bounded
  checkpoints, and monitored compute/memory budgets.
- Held-out Japanese and English dialogue, multi-turn coreference, short
  acknowledgement polarity, factuality, instruction-following, and
  regression benchmarks.

No large corpus is currently present in the repository. Therefore no
large-scale Japanese/English training run or resulting quality improvement is
claimed by this change. Do not ingest private conversations or browser history
into model training automatically.

## Current limitations

- The tokenizer is byte-level BPE, not yet a linguistically optimized Japanese tokenizer. It is trained from a bounded, deterministic sample of the training corpus.
- The Transformer is randomly initialized and has no pretrained knowledge.
- A small corpus and short training run will produce low-quality, often incoherent output.
- No large-scale corpus is bundled or automatically downloaded. Streaming JSONL ingestion is implemented, but distributed training, mixed precision, and GPU acceleration are not included.
- The six-faculty bridge audits candidate text but does not turn token prediction into semantic reasoning.
- The model is connected to the chat request path only as a shadow candidate: when an explicitly configured checkpoint is loaded, PECP generates a bounded candidate and audits it with the six faculties. The candidate is not promoted to the visible answer until independent quality gates pass.
- No claim is made that PECP currently matches ChatGPT, demonstrates AGI, or demonstrates ASI.

## Next gates

Before enabling this model as a normal conversation response source, require a rights-cleared corpus with frozen train/validation/test splits, contamination checks, reproducible baselines, held-out instruction-following and multi-turn tests, factuality and calibration review, blind human evaluation, and regression tests for all six faculties. Only separately validated domains should be integrated; uncertain candidates must remain unverified.


For a full restart-safe training bundle, use save_native_transformer_artifacts(dataset_path, checkpoint_path) and load_native_transformer_artifacts(dataset_path, checkpoint_path). The dataset file retains explicit provenance and train/validation assignments; the model checkpoint retains weights, tokenizer, optimizer state, and the dataset fingerprint. Store both files on durable storage when running on an ephemeral host.
