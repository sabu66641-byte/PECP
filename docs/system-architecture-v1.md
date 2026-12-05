# PECP System Architecture — v1.0

## 1. Scope

PECP is a model-independent control and integration protocol. The initial executable core runs asynchronous proposer agents, validates structured proposals, and atomically integrates approved knowledge into versioned long-term memory.

It does **not** claim to create subjective consciousness, prove semantic truth, or guarantee zero errors. "Self-awareness" is operational introspection: the system can inspect its own execution history, failures, latency, memory usage, and benchmark outcomes.

## 2. Three-tier architecture

### Tier A — Emergence Layer (P.A.E.M.)

Responsibilities:
- bounded task decomposition / role-specific proposal generation;
- concurrent, heterogeneous model-provider calls;
- reflection over trusted memory and prior execution outcomes;
- generation of typed, evidence-bearing candidate knowledge;
- isolated experiments for future strategy or code changes.

Authority restrictions:
- no direct production writes;
- no ability to approve proposals;
- no credentials or secret-bearing context by default;
- no arbitrary shell, Python, browser, or tool execution in the v1 core;
- no direct access to mission contracts or governance trust roots.

### Tier B — Control & Governance Layer (P.U.C.M.)

Responsibilities:
- validate schema, scope, provenance shape, risk tier, iteration count, and resource limits;
- evaluate hard invariants before ranking;
- score only candidates that pass hard checks;
- route high-impact or ambiguous candidates to human review;
- emit a structured, auditable decision.

A score is a ranking heuristic. It is not a proof of safety or factual correctness. A hard invariant violation cannot be compensated for by a high score.

### Tier C — Perpetual Integration Loop

Responsibilities:
- persist every proposal and decision;
- promote only approved knowledge;
- preserve source references, excerpts, version, timestamp, and decision metadata;
- maintain tamper-evident audit events;
- retrieve trusted memory for later tasks;
- support supersession and revocation in the production store adapter.

The v1 SQLite store is a durable single-node reference implementation. It is not a distributed database.

## 3. End-to-end data flow

```mermaid
flowchart TD
    T["Task ingress"] --> Q["Bounded task stream / durable broker"]
    Q --> E["P.A.E.M. Emergence Layer"]
    E --> A1["Agent A: researcher"]
    E --> A2["Agent B: critic"]
    E --> A3["Agent C: alternative hypothesis"]
    A1 --> C["Typed candidate proposals"]
    A2 --> C
    A3 --> C
    C --> S["Quarantine / candidate persistence"]
    S --> G["P.U.C.M. Governance Kernel"]
    G --> H{"Hard invariants pass?"}
    H -->|No| R["Reject + audit"]
    H -->|Yes| V{"Score / risk tier"}
    V -->|Low risk + threshold| I["Atomic integration"]
    V -->|High impact / ambiguous| M["Human review queue"]
    V -->|Below threshold| R
    M -->|Approved by authorized reviewer| I
    M -->|Rejected / expired| R
    I --> K["Versioned trusted memory"]
    K --> F["Retrieval + execution context"]
    F --> E
    R --> L["Audit + telemetry"]
    I --> L
```

## 4. Proposed production deployment topology

```text
pecp/
├── apps/
│   ├── api/                 # authenticated task ingress and read APIs
│   └── worker/              # emergence / governance / integration workers
├── src/pecp/
│   ├── core.py              # protocol contracts and runtime orchestration
│   ├── providers.py         # model-provider adapters
│   ├── store.py             # SQLite reference persistence
│   ├── metrics.py           # benchmark metric aggregation
│   ├── adapters/
│   │   ├── postgres.py      # production transactional store (next stage)
│   │   ├── jetstream.py     # durable broker adapter (next stage)
│   │   └── vector.py        # embedding retrieval adapter (next stage)
│   ├── sandbox/             # isolated candidate evaluation (next stage)
│   └── api/                 # authenticated service API (next stage)
├── configs/
│   ├── mission.example.toml
│   └── risk-tiers.example.toml
├── docs/
├── examples/
├── tests/
├── benchmarks/
└── pyproject.toml
```

### Production service boundaries

| Plane | Recommended component | Consistency / failure model |
|---|---|---|
| Task transport | NATS JetStream or Kafka | Durable delivery, consumer groups, redelivery |
| Authoritative state | PostgreSQL | Transactions, uniqueness, row-level access control |
| Search memory | pgvector or a separately indexed vector service | Rebuildable index; relational store remains authoritative |
| Artifact storage | S3-compatible object store | Immutable, content-addressed, versioned artifacts |
| Secrets | Platform secret manager | Never included in prompts or model output |
| Telemetry | OpenTelemetry + metrics backend | Correlated trace IDs and bounded-cardinality metrics |
| Isolation | Separate sandbox workers / containers | No production credentials, restricted egress, CPU/memory/time quotas |

The v1 runtime currently provides a bounded in-process async runner and a SQLite persistence adapter. JetStream/Kafka, PostgreSQL, API authentication, distributed leases, and sandbox infrastructure remain explicit production integration milestones; they must not be represented as already implemented.

## 5. State model

Proposal lifecycle:

`GENERATED → QUARANTINED → {REJECTED, PENDING_REVIEW, APPROVED} → INTEGRATED`

Only `APPROVED` proposals enter trusted memory. `PENDING_REVIEW` is not retrievable as trusted context. State transitions are monotonic in v1; corrections are represented as new versions or revocation events, not silent mutation.

## 6. Continuous learning boundary

PECP distinguishes:

1. **Knowledge refresh:** append evidence and retrieve updated trusted information without changing base-model weights.
2. **Strategy adaptation:** evaluate bounded configuration changes against held-out benchmarks before activation.
3. **Model training:** a separate, infrequent training/release process with regression, retention, and safety evaluations.

A RAG store prevents neither false evidence nor all forms of forgetting. It reduces the need to retrain a base model merely because facts have changed. It does not automatically improve general reasoning ability.

4. **Development experience:** append-only work records preserve objectives, observations, actions, outcomes, lessons, and source references. They are retrieved into P.A.E.M. as explicitly untrusted context. They are not inserted directly into trusted factual memory, cannot change the mission contract, and cannot authorize deployments. A resulting proposal must pass the ordinary P.U.C.M. decision path.

The repository's `docs/development-memory.jsonl` is a version-controlled seed journal. The reference demo imports it idempotently into the SQLite experience table. This provides durable, reviewable experience capture; it is not autonomous motivation, subjective desire, or proof of learning. Actual autonomous initiative remains a separate capability requiring an explicit task source, budget, policy, and stop condition.

## 7. Runtime invariants

- Model output is untrusted input.
- Proposers and approvers are separate trust domains.
- No generated code is executed by the v1 core.
- Missing evidence, invalid provenance, timeout, parser failure, and unknown risk tags fail closed or require review.
- All state changes are correlated with proposal IDs and audit records.
- No self-generated policy change can alter the mission contract.
- A production rollout must be reversible and must retain the previous known-good memory/policy version.
## 8. Self-formation subsystem (initial prototype)

The reference runtime now forms a provisional operational self-model tied to the immutable mission identity. It consists of:

- a stable identity anchor and non-self-editable commitments;
- a capability inventory that distinguishes available, limited, unassessed, disconnected, and unimplemented functions;
- Beta-prior capability estimates that update only from explicitly verified observations;
- append-only SQLite snapshots with consecutive generations and mission-identity checks;
- transparent computational priority signals for curiosity, competence gaps, uncertainty reduction, and runtime-reliability repair;
- bounded learning-goal candidates, stored against the self-model generation that produced them;
- self-model and goal context passed to P.A.E.M. explicitly as untrusted data.

The initial runtime evidence is restricted to directly measured orchestration and provider-failure telemetry. It does not infer task competence from proposal acceptance. External task evaluators must supply verified observations before estimates for reasoning, planning, transfer, or other cognitive domains can change.

Every self-generated learning goal is non-executable, limited to one attempt and five minutes by default, and requires P.U.C.M. governance. Goal generation does not create permission to run tools, modify code, alter the mission, or approve proposals. No self-preservation or privilege-expansion drive is implemented.

The module does not implement biological metabolism, cell-level homeostasis, reproduction, physical embodiment, human emotions, or base-model weight updates. It does not claim subjective consciousness. A detailed taxonomy and research backlog live in [self-formation-and-intelligence.md](self-formation-and-intelligence.md).

The SQLite tables self_model_snapshots and self_learning_goals are append-only at the application boundary. Snapshot generations must be consecutive; mission identity is fixed; identifier reuse with different payloads fails closed; all writes add hash-chained audit events. This is a single-node reference implementation, not a cryptographically isolated production trust boundary.
