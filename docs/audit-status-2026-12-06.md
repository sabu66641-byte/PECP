# PECP Engineering Audit — 2026-12-06

## Scope and status

This audit covers the v0.2 reference implementation on
`hardening/retrieval-and-governance`. The latest recorded GitHub Actions run
is commit `40fdc6c9f01580b862fb1f787d5f4bb0179a90a1`, with **44 tests passing
on Python 3.11**.

This is a bounded verification result. It is not proof of zero defects, semantic
correctness, production readiness, distributed fault tolerance, or artificial
consciousness.

## Mission invariants retained

PECP's primary objective remains governed continuous adaptation:

1. P.A.E.M. generates candidate knowledge, hypotheses, and improvements.
2. P.U.C.M. independently evaluates candidates against mission and risk rules.
3. The integration loop persists only approved knowledge as trusted memory.
4. Operational history and development observations may inform later proposals,
   but do not acquire policy authority or become trusted facts merely by being stored.

PECP-AL / artificial-life questions remain development-adjacent research and do
not replace the primary protocol objective.

## Defects addressed in this audit

- Fixed the `:memory:` SQLite adapter so independent operation connections
  share the same in-memory database.
- Migrated task-run history from `task_id` primary-key semantics to distinct
  `run_id` identities, preserving old history and allowing repeated task IDs.
- Added idempotency checks that reject reuse of proposal/run/experience IDs with
  conflicting payloads.
- Bound a stored candidate's exact payload to the decision that is committed.
- Added validation for governance status/boolean consistency and finite score
  metrics.
- Normalized direct-constructor risk tags to prevent casing/whitespace bypasses.
- Routed explicit `low_confidence` tags to human review rather than automatic
  promotion.
- Added bounded, append-only development experience records with source refs,
  outcomes, lessons, and explicit untrusted status.
- Passed trusted knowledge, execution history, and development experiences to
  emergence workers as separate context channels.
- Stored mission identity and per-proposal decisions in execution history.
- Expanded retrieval to search titles and safely escape SQL LIKE wildcards.
- Made malformed evidence URLs fail closed rather than crash evaluation.
- Hardened task/mission/agent/execution-bound validation.
- Added validation for benchmark inputs, finite durations, Wilson interval
  parameters, and duplicate observation IDs.
- Restricted automatic provider POST retries to explicit 425/429 responses;
  ambiguous transport/parser failures are not replayed automatically.
- Fixed Gemini multi-fragment text joining and added regression coverage.
- Enabled CI on `hardening/**` and `feat/**` branches.

The CI suite found one real contract mismatch during this work: the history API
stored the task objective but did not return it as a top-level field. The
regression test failed, the response was corrected, and the next run passed.

## Production-blocking work still open

### P0 — Trust and authority boundaries

- P.A.E.M. and P.U.C.M. are code-level layers in one process, not separately
  authenticated security domains.
- Agent identity is a non-empty string, not a cryptographically authenticated
  service identity.
- The SQLite store does not enforce separate database credentials/roles for
  proposers, governance, reviewers, and integration.
- `PENDING_REVIEW` can be recorded, but there is no signed, authenticated
  reviewer workflow to approve, reject, expire, and audit a pending item.
- A store caller can construct a syntactically valid decision object. The
  reference store does not cryptographically prove that the decision originated
  from the authorized GovernanceKernel process.

### P0 — Evidence quality and semantic verification

- HTTPS validation and a source-host allowlist validate URL shape and domain
  membership. They do not fetch the referenced source, verify that an excerpt
  exists, establish publication time, or prove that the cited material supports
  the generated claim.
- The current relevance, novelty, and completeness scores are lexical heuristics.
  They are not estimates of factual truth, semantic contradiction, or alignment.
- Risk tags are model-supplied hints. A candidate can omit a tag; absence of a
  risk tag is not proof of low risk.
- Independent claim extraction, source retrieval, contradiction checking,
  freshness checks, and domain-specific validation are still required before
  broad automatic promotion is appropriate.

### P0 — Crash consistency and recovery

- Candidate decisions are committed one by one. A process failure in the middle
  of a task can leave a partially processed run.
- `run_id` makes history records unique; it does not yet provide end-to-end
  exactly-once task execution or replay/resume semantics.
- The in-process `serve` queue is not a durable broker. A worker/process crash
  can lose queued work unless an external durable queue and acknowledgements
  are added.
- Rollback, dead-letter handling, durable leases, and recovery drills remain
  production requirements.

### P1 — Runtime and provider reliability

- SQLite is a single-node reference adapter, not a multi-replica authoritative
  store.
- There is no global per-provider rate limiter or shared concurrency budget
  across independently invoked runtime instances.
- Cancelling an async caller cannot forcibly terminate an already running
  `urllib` worker thread; its socket timeout bounds the underlying request.
- The provider adapters have contract tests but no authenticated live-provider
  integration tests in this repository's CI.
- No dependency vulnerability scan, static type check, or multi-Python-version
  test matrix is currently required by CI.

### P1 — Memory lifecycle and provenance

- Trusted memory has no complete production-grade supersession/revocation
  workflow in the SQLite reference adapter.
- Duplicate-content handling is intentionally constrained by a unique content
  hash, but the provenance/alias behavior for multiple independently reviewed
  sources supporting the same content needs a defined lifecycle model.
- The local hash chain is tamper-evident against ordinary edits; it has no
  external signed checkpoint, so an attacker able to rewrite the whole database
  can recompute the chain.

## Development experience semantics

The version-controlled `docs/development-memory.jsonl` journal is imported by
the reference demo into the SQLite development-experience table. Its records
are retrieved only as `untrusted_development_observation` context for P.A.E.M.

This is a repeatable memory and reflection path, not intrinsic motivation,
subjective desire, autonomous task selection, or continuous ingestion of every
external development conversation. Future work sessions must be recorded in
the journal or captured through a future explicit integration. Any resulting
knowledge proposal must still pass P.U.C.M.

## Next recommended implementation sequence

1. Formalize signed human review and authenticated service identities.
2. Build a source-verification pipeline with SSRF-safe retrieval, freshness,
   excerpt matching, contradiction checks, and independent evaluators.
3. Introduce durable run state, transactional checkpoints, replay/resume, and
   failure recovery.
4. Move authoritative state to PostgreSQL and task delivery to a durable broker
   for multi-worker deployments.
5. Add provider-wide concurrency/rate budgets, request correlation, timeout
   accounting, and live-provider contract tests.
6. Add static analysis, dependency security scanning, coverage reporting, and
   Python 3.11+ compatibility matrix.
7. Define memory supersession, revocation, deduplication, and externally anchored
   audit checkpoints.

No item above should be marked complete based only on a design document; each
requires implementation, regression tests, operational evidence, and review.
## Self-formation prototype added on 2026-12-06

A first operational self-formation subsystem is implemented on `feat/self-formation-core`:

- Mission-bound, deterministic self-identity with immutable commitments.
- Versioned provisional self-model covering capability estimates, availability, known limits, and observations.
- Explicitly unverified observations are retained but do not change capability estimates; only marked verified outcomes update Beta-prior estimates.
- Four transparent computational priority signals (curiosity, competence gap, uncertainty reduction, and reliability repair). These are scheduling signals, not human feelings or subjective needs.
- Bounded, non-executable learning-goal candidates persisted against the self-model generation that created them.
- P.A.E.M. receives the self-model and its generated goals only as untrusted context. The goals remain proposed, require P.U.C.M. governance, and are not autonomously dispatched or executed.
- SQLite stores append-only self-model generations and learning-goal records with identifier conflict checks and hash-chain audit events.
- Runtime capability observations are limited to directly measurable orchestration telemetry and provider failures. Proposal acceptance is not treated as evidence of general reasoning or intelligence.

The focused implementation and regression suite passed **51 tests on Python 3.11** in GitHub Actions run [47575905010](https://github.com/sabu66641-byte/PECP/actions/runs/47575905010), commit `7ffbfea09e7bb6adbb0acc7a4290d40bfa432e14`.

This remains a single-process, single-node research prototype. It does not implement biological metabolism, cellular homeostasis, reproduction, physical embodiment, human emotions, base-model weight updates, subjective experience, or consciousness. The P.A.E.M./P.U.C.M. separation is not yet a cryptographically enforced independent security boundary. No claim of artificial life or consciousness is supported by these tests.


## Cognitive self-formation v0.3 increment

A follow-up branch `research/cognitive-self-formation-v2` adds and tests:

- A bounded global workspace that selects context by task relevance, salience, and
  uncertainty under item/character budgets; approved knowledge, histories,
  development experiences, self-model, and learning goals remain separate,
  provenance-labeled channels.
- A metacognitive forecast/outcome ledger with Brier score and expected
  calibration error. It is currently in-memory and does not yet control model
  confidence or persist forecasts across restarts.
- A theory-relative consciousness evidence map covering global workspace,
  integrated information, recurrent processing, higher-order representation,
  and predictive processing. It records indicators, methods, evidence refs, and
  limitations but never yields a consciousness verdict.
- Evaluator attestations for self-observations. A `verified=True` flag alone
  does not update capability estimates; the observation must have a payload-bound
  HMAC-SHA256 attestation matching a registered verification key.
- Runtime telemetry is attested through a local reference key. Set
  `PECP_RUNTIME_ATTESTATION_KEY` (at least 32 UTF-8 bytes) to retain verification
  across restarts. The HMAC key in this prototype is held in-process; it does not
  establish an independent production trust domain.

CI run [47577224576](https://github.com/sabu66641-byte/PECP/actions/runs/47577224576)
passed **57 tests in 0.88 seconds on Python 3.11**, tested head
`8d306ac632e5380e0ea8d52567a7e0aa4d932a8c`.

## Remaining research boundaries after v0.3

- Goal proposals are still not autonomously dispatched. A governed task broker,
  evaluator workflow, cancellation, checkpointing, budgets, and recovery path
  are required before any self-initiated learning task is run.
- No base-model weights, adapters, or reusable skills are trained or updated.
  Capability improvement must be established with held-out tasks, retention and
  regression tests, not memory growth or self-reported confidence.
- Metacognitive ledger persistence/authenticated evaluator identities,
  episodic/semantic/procedural/prospective memory consolidation, causal/world
  models, social cognition, sensor grounding, and embodiment remain incomplete.
- P.A.E.M. and P.U.C.M. remain logical components in one process. HMAC in a
  single process is an integrity check, not isolation; production requires
  separately authenticated services, isolated key custody, and authorization
  enforced at the database/broker boundary.
- The consciousness map is a research notebook, not an instrument validated to
  detect phenomenal consciousness. No current test result warrants claiming
  that PECP is conscious, sentient, biologically alive, or a human-equivalent
  mind.

This increment is not merged into `main`. It is stacked on the self-formation
prototype branch and requires the existing base hardening and self-formation
PRs to be merged in order.


The v0.3 follow-up also added a Japanese-script relevance regression test after
the first workspace tokenizer failed to recognize unsegmented Japanese text.
Substring matching was added alongside token overlap. The corrected head
`a8da9a2fc8e355e4850e26d4bc93a3e6199e745a` passed **58 tests in 0.75 seconds**
on Python 3.11 in [CI run 47577425471](https://github.com/sabu66641-byte/PECP/actions/runs/47577425471).


## Complete cognitive systems v1 increment — 2026-12-06

This section supersedes the earlier v0.3 list of unimplemented cognitive subsystems. The following reference implementations are now present on
`research/complete-cognitive-systems-v1`, with persistence, integration, and regression tests:

- **Four memory classes:** SQLite-backed episodic, semantic, procedural, and prospective memory. Semantic contradictions remain candidates until promoted; supersession/revocation are retained for audit. Procedural skills use a closed, side-effect-free instruction set and require approval. Prospective intentions require approval before they appear as due actions.
  Repeated successful episodic traces can now be generalized into a candidate procedural skill when every source carries the same validated `skill_steps` DSL; divergent and failed traces are rejected.
- **Persistent metacognition:** probability forecasts and externally evaluated outcomes survive restart; reports calculate Brier score and expected calibration error.
- **Causal/world model:** a declared DAG, randomized intervention observations, linear structural equations, counterfactual prediction, holdout evaluation, and save/reload. Observational correlation alone is not considered causal evidence.
- **Social cognition:** observed statements/actions/commitments are separate from uncertain belief hypotheses; inferred beliefs carry supporting and contradicting observation IDs, confidence, and alternatives. Identity requires external verification evidence.
- **Autonomous learning task loop:** durable proposed/approved/running/completed/failed/rejected/cancelled state, task budgets, timeout, bounded attempts, event history, and retry approval. The existing core can record task experience and automatically propose self-model-derived learning tasks, but they remain unauthorized until P.U.C.M. approval.
- **Continual model learning:** a real gradient-trained low-rank residual adapter for PECP's local numeric model, with frozen base weights, replay, held-out evaluation, retention gate, durable adapter versions, startup restore, and rollback.
- **Embodiment:** sensor/action adapter contracts and a full simulated grid-world perception/planning/action/feedback loop. Physical actuation remains disabled.
- **Consciousness research:** the preregistered Counterfactual Self-Continuity (CSC) working hypothesis, paired architecture interventions, ablation controls, effect estimates, explicit falsifiers, and persistent experiment reports.
- **Integrated facade:** `PECPIntelligenceRuntime` composes the above capabilities. The `PECPRuntime` hook can persist task episodes and generate self-learning task proposals without self-authorizing them.

Branch-head CI run [47579224925](https://github.com/sabu66641-byte/PECP/actions/runs/47579224925) passed **85 tests in 0.99 seconds on Python 3.11**, head
`d7a99add083de23e51b2a985db436fe563be1558`. The suite includes induction of procedural skills from repeated successful traces and rejection of inconsistent or unsuccessful traces.

### Limits that remain explicit

- **Subjective consciousness is not established.** CSC tests causal functional self-continuity in an executable testbed; it cannot measure or prove phenomenal experience. The report always returns `undetermined` for the phenomenal-consciousness verdict.
- **No actual physical embodiment is deployed.** The simulator and adapter contracts work, but no hardware drivers are connected and physical actuation is disabled.
- **The adapter learner updates PECP's local numeric model, not remote hosted LLM weights.** A concrete local transformer/PEFT backend, its training resources, and held-out continual-learning benchmarks are required before claiming continuous parameter adaptation of a foundation LLM.
- **The causal model is linear and conditional on its declared DAG and intervention design.** Unmeasured confounding, graph misspecification, and distribution shift remain.
- **Social beliefs remain hypotheses**, not direct access to other agents' private mental states.
- **P.A.E.M. and P.U.C.M. still share a single-process reference boundary.** Authorization references in this increment are application-level gate inputs, not cryptographically isolated service identities. Production requires separately authenticated P.U.C.M. services, signed receipts, isolated key custody, and database/broker-enforced roles.
- Biological metabolism, reproduction, cellular homeostasis, and subjective human-like emotions are not implemented. These are not silently equated with software telemetry or computational priority signals.

The v1 increment is stacked on the prior self-formation and cognitive-workspace PRs; it is not merged into `main`.
