# PECP Architecture — v0.1

## 1. Objective

Reduce dependence on full model retraining for every knowledge change by separating three kinds of change:

| Change class | Mechanism | Typical cadence |
|---|---|---|
| New facts and references | Versioned evidence store + retrieval | Continuous / event-driven |
| Task behavior and strategies | Bounded configuration or task adapters | After evaluation |
| Core model capability / weights | Dedicated training pipeline | Infrequent, when evidence justifies it |

This separation prevents a common category error: a system can know newly verified information without changing its base-model weights. Retrieval is not equivalent to learning new general reasoning ability, and PECP must report that distinction honestly.

## 2. Authority boundaries

### PECP Core
Owns the mission contract, invariants, policy version, and the rules by which lower layers are allowed to operate. The runtime should load this from a separately protected source and verify its integrity. An ordinary agent process must not have write authority over this source.

### P.A.E.M. — Perpetual Autonomous Evolution Matrix
May:
- observe outcomes and propose hypotheses;
- collect candidate evidence with provenance;
- propose memory, strategy, or model changes;
- run experiments in isolated environments;
- submit evaluation results.

May not:
- approve its own proposals;
- rewrite PECP Core or its trust roots;
- directly promote unverified knowledge to trusted memory;
- deploy model or policy changes to production.

### P.U.C.M. — Perpetual Unified Control Matrix
Evaluates proposals against mission invariants, provenance requirements, tests, risk limits, and deployment policy. Its decisions are themselves logged and auditable. It cannot rewrite the protected mission contract.

### Human-controlled trust boundary
High-impact policy changes, trust-root changes, model-weight releases, and recovery from governance failure require an explicitly authorized human release process. No subsystem may grant itself this authority.

## 3. Continuous update lifecycle

1. **Observe:** capture a result, new source, correction, or user feedback.
2. **Quarantine:** store it as a candidate, not as trusted knowledge.
3. **Validate:** check provenance, freshness, consistency, and evidence quality.
4. **Evaluate:** run relevant tests and compare against a baseline.
5. **Authorize:** P.U.C.M. checks policy and release criteria.
6. **Apply:** promote a versioned knowledge item or bounded strategy change.
7. **Monitor:** measure retrieval quality, task outcomes, regressions, and drift.
8. **Revert:** deactivate a promoted version if monitoring detects regression.

A failed or uncertain stage must not silently advance to the next stage.

## 4. Knowledge, behavior, and weights

PECP must keep these stores and release paths distinct:

- **Candidate knowledge:** untrusted, incomplete, or not-yet-reviewed evidence.
- **Trusted knowledge:** evidence that passed explicit validation; always carries source and version metadata.
- **Task adaptation:** bounded parameters or strategies with a known scope and rollback point.
- **Model weights:** immutable in normal operation; updated only through a separate training and release workflow.

A retrieval system can still return incorrect or stale material. Therefore every knowledge item needs provenance, timestamp, confidence/evidence metadata, and a way to supersede or revoke it.

## 5. Fail-closed behavior

When provenance is missing, policy evaluation is unavailable, tests are inconclusive, or a required invariant cannot be checked, PECP must defer promotion. It may continue in a read-only or restricted mode where appropriate. “Fail closed” means refusing the risky state transition, not necessarily shutting down every unrelated function.

## 6. Required measurements

- factual freshness and retrieval precision;
- source coverage and provenance completeness;
- correction latency;
- task success and regression rate;
- false promotion and false rejection rates;
- policy violations (target: zero observed; not a proof of impossibility);
- rollback time and recovery success;
- compute and storage cost per accepted update.

## 7. Non-goals of v0.1

- self-modifying production code;
- autonomous changes to the mission or trust roots;
- automatic unrestricted model-weight updates;
- claims of perfect safety, perfect knowledge, or guaranteed correctness.
