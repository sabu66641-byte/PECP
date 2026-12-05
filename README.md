# PECP — Perpetual Emergence Control Protocol

**永久創発統制プロトコル**

PECP is a model-independent protocol and runtime for continuously proposing, governing, and integrating improvements while keeping evolutionary authority separate from approval authority.

## v0.2 implementation

The repository now contains an asynchronous three-tier reference core:

1. **Emergence Layer (P.A.E.M.)** — parallel, role-specialized proposer agents with criteria-driven task splitting behind a provider-neutral interface.
2. **Control & Governance Layer (P.U.C.M.)** — hard invariant checks, risk routing, transparent candidate ranking, and explicit human-review states.
3. **Perpetual Integration Loop** — SQLite persistence, approved-only trusted memory, and a tamper-evident hash-chained audit log.

Provider adapters are included for OpenAI Responses, Anthropic Messages, and Google Gemini generateContent. The source-host allowlist is fail-closed and must be configured in the mission contract. Provider calls only generate structured text; the v1 runtime does not expose tools or execute model-generated code.

## Key design decision: continuous adaptation is not one mechanism

PECP separates:

- **Knowledge refresh:** versioned evidence and retrieval can update without retraining base-model weights.
- **Strategy adaptation:** bounded strategy/configuration changes require an isolated evaluation and release process.
- **Model training:** a separate, infrequent training pipeline; never an automatic side effect of agent reflection.

A retrieval memory does not itself improve a base model's general reasoning. It reduces stale-fact pressure and creates a durable, reviewable memory plane.

## Quick start

Requires Python 3.11+.

```bash
python -m pip install -e ".[dev]"
pytest
python -m pecp.demo
```

The default demo uses synthetic deterministic provider output and does not make API calls.

### Connect a provider

Set the provider and model, then run the live demo:

```bash
# OpenAI Responses API
export PECP_PROVIDER=openai
export PECP_MODEL="<provider-model-id>"
export OPENAI_API_KEY="<secret>"
python -m pecp.demo --live

# Or Anthropic Messages API:
# PECP_PROVIDER=anthropic, ANTHROPIC_API_KEY=...

# Or Google Gemini Interactions API:
# PECP_PROVIDER=gemini, GEMINI_API_KEY=...
```

Never commit provider keys. Use a secret manager in deployed environments. API requests may incur provider charges.

## Architecture and protocols

- [System architecture and data flow](docs/system-architecture-v1.md)
- [Governance kernel and invariants](docs/governance-kernel-v1.md)
- [Benchmark and evaluation protocol](docs/evaluation-protocol-v1.md)
- [Chaos–Cosmos research protocol](docs/chaos-cosmos.md)
- [Human cognition and self-formation research map](docs/self-formation-and-intelligence.md)

## Current implementation boundary

The v0.2 code is an executable **single-node reference core**, not yet a production multi-node deployment. SQLite provides local durable state. The bounded async runner is in-process. Production rollout still requires authenticated service identities, PostgreSQL, durable broker delivery (e.g. JetStream/Kafka), separate database roles, signed human approval, a sandbox service, observability, and operational recovery drills.

The scoring function is a heuristic ranking function, not a measure of truth or safety. HTTPS references establish provenance shape only; they do not prove that a source is authoritative or that a claim is true. High/critical-risk changes and ambiguous labels are not automatically promoted.

No system can honestly guarantee zero mistakes. PECP's target is to make unsafe state transitions structurally difficult, observable, and reversible—and to measure residual failures rather than declare them impossible.

## Development principles

1. Protect the mission contract outside the authority of proposer agents.
2. Separate proposal generation, authorization, and integration.
3. Fail closed on missing evidence, validation errors, and unavailable governance.
4. Keep model weights immutable in ordinary operation.
5. Preserve replayable decisions, provenance, and audit history.
6. Tune Chaos–Cosmos parameters empirically, without weakening hard invariants.

## Persistent development experience

PECP keeps operational history and development experience separate from trusted
knowledge. The reference runtime can import the versioned JSONL journal at
`docs/development-memory.jsonl` (or the path configured by
`PECP_DEVELOPMENT_JOURNAL`) when the demo starts.

Each entry records an objective, observations, actions, outcome, lesson, and
source reference. Import is idempotent by `experience_id`. These records are
always labeled as **untrusted development observations**: they may inform
P.A.E.M.'s future proposals, but they do not become trusted facts, alter the
mission contract, or grant authority. Any resulting knowledge proposal must
still pass P.U.C.M.'s independent governance checks before promotion.

Record the result of a development cycle, including failed attempts and
regressions. Do not record secrets, credentials, or private personal data.
An imported journal is not evidence that a lesson is correct; retain the
source reference and validation status in the entry's outcome.

## License

No license has been selected. All rights reserved by default.

## Self-formation prototype

The initial self-formation subsystem provides a stable mission-bound identity, a provisional capability model, measured computational drive signals, and bounded learning-goal candidates. Runtime telemetry is recorded as operational evidence; it is not treated as proof of general intelligence. Only explicitly verified observations update capability estimates. Self-generated goals are persisted as unauthorized proposals and are passed to P.A.E.M. as untrusted context. They cannot execute themselves, modify the mission contract, or bypass P.U.C.M.

This is functional self-representation, not a claim of biological life, emotion, subjective experience, or consciousness. The taxonomy, implemented boundaries, research gaps, and evaluation requirements are documented in [docs/self-formation-and-intelligence.md](docs/self-formation-and-intelligence.md).

## Complete cognitive systems research increment

The `PECPIntelligenceRuntime` facade now composes persistent episodic/semantic/procedural/prospective memory, governed skill execution, persistent metacognition, evidence-separated social cognition, interventional causal world models, a simulated sensor/action loop, a durable P.U.C.M.-gated learning queue, and an actually trainable low-rank adapter for PECP's local numeric model. It also adds the Counterfactual Self-Continuity (CSC) preregistered consciousness research harness. See [Complete Cognitive Systems v1](docs/complete-cognitive-systems-v1.md).

This is not a claim that PECP has subjective consciousness. The CSC experiment tests causal functional self-continuity and always leaves phenomenal consciousness undetermined. Physical actuation is disabled. The local adapter learner does not update hosted LLM weights.

The next cognitive research increment adds a bounded global workspace, evaluator-attested self-observations, metacognitive calibration metrics, and a theory-relative consciousness evidence ledger. See [Cognitive Self-Formation v0.3](docs/cognitive-self-formation-v0.3.md). The new ledger and workspace are research primitives; they do not confer subjective experience or authorize autonomous task execution.
