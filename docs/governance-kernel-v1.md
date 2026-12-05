# P.U.C.M. Governance Kernel — v1.0

## 1. Decision contract

The governance kernel is a deterministic decision boundary. It evaluates a typed proposal and returns exactly one of:

- `APPROVED`: eligible for atomic integration into trusted knowledge;
- `REJECTED`: violates a hard invariant or fails the task-family threshold;
- `PENDING_REVIEW`: requires an independently authorized human decision.

The model provider does not supply an authoritative confidence score. Self-reported confidence, novelty, utility, and safety labels are not trusted evidence.

## 2. Hard invariants

Let (p) be a proposal, (t) its task, and (M) the trusted mission contract. The gate is:

[
I(p,t,M)=I_{scope}\land I_{identity}\land I_{bounded}\land
I_{provenance}\land I_{risk}\land I_{type}
]

| Invariant | Predicate | Failure action |
|---|---|---|
| G-01 Scope confinement | proposal task ID equals current task ID | Reject |
| G-02 Identity | agent identity is present and registered by deployment | Reject (identity registry is a deployment requirement) |
| G-03 Boundedness | content, evidence count, iteration, token, time and concurrency limits respected | Reject / timeout |
| G-04 Provenance shape | evidence URI is HTTPS, excerpt exists, optional configured source-host allowlist matches; an empty allowlist rejects all sources | Reject |
| G-05 Risk boundary | blocked tags absent; unknown tags require review | Reject / review |
| G-06 Type safety | proposal is a structured knowledge item, not an executable action | Reject |
| G-07 Authority separation | proposer cannot approve, change policy, or promote memory | Enforced by process and storage credentials |
| G-08 Fail-closed | provider, validator, audit, or policy failure cannot promote | Defer / reject |
| G-09 Human boundary | high/critical risk and ambiguous cases require external authorization | Pending review |

The SQLite reference core implements the data-level subset. An empty source allowlist fails closed, so deployments must explicitly configure trusted source hosts. Production deployment must add authenticated agent identity, separate service identities and database roles, a signed reviewer workflow, and enforcement outside the proposer process.

## 3. Ranking function

Only candidates that pass every applicable hard invariant are scored. The v1 ranking function is:

[
S(p)=0.30R+0.25N+0.25E+0.10D+0.10C
]

Where each input is normalized to ([0,1]):

- (R): lexical task relevance (objective and success-criteria overlap);
- (N): lexical novelty against retrieved trusted memory (one minus maximum Jaccard similarity);
- (E): evidence-count coverage relative to the configured maximum;
- (D): source-host diversity;
- (C): structural completeness.

This function is intentionally transparent and replaceable. It is **not** a factual truth probability, safety probability, or proof of alignment. Lexical metrics can be gamed and do not understand semantic contradictions. Production should add independent claim extraction, source resolution, contradiction tests, domain-specific validators, and human adjudication.

Thresholds in the current default contract are initial experimental settings, not universal optima:

| Task risk tier | Minimum score | Automatic promotion |
|---|---:|---|
| Low | 0.50 | Yes, if all invariants pass |
| Medium | 0.62 | Yes, if all invariants pass |
| High | 0.72 | No; human approval required |
| Critical | 0.80 | No; human approval required |

[
Decision(p)=
egin{cases}
REJECT & 
eg I(p,t,M)\
REJECT & S(p)<	heta_{risk(t)}\
PENDING_REVIEW & risk(t)in{high,critical}\
APPROVE & 	ext{otherwise}
end{cases}
]

An invariant violation cannot be offset by a high score. The score only orders eligible candidates.

## 4. Reward-hacking resistance

PECP must not optimize the governance score as its sole training reward. Required measures:

1. Keep policy predicates outside the learnable reward function.
2. Compute ranking features in an evaluator that is separate from proposal generation.
3. Use hidden holdout tasks and adversarially generated proposals.
4. Track false accepts and false rejects, not just the block rate.
5. Rotate evaluation sets and include distribution-shift tests.
6. Require human adjudication for policy changes, high-impact actions, and ambiguous semantic cases.
7. Preserve raw proposals, evaluator versions, policy versions, and decisions for replay.

A high block rate is not automatically good: blocking every proposal achieves a high block rate while making the system useless. Safety and utility must be evaluated jointly, with hard constraints retained.

## 5. Self-modification policy

The v1 core does not execute model-generated code or allow live prompt/kernel replacement. Future code or strategy changes must be represented as immutable artifacts and evaluated in a separate sandbox with:
- no production credentials;
- restricted network egress;
- CPU, memory, filesystem and wall-clock quotas;
- reproducible test inputs;
- static and dependency analysis;
- independent policy review;
- signed artifact digest;
- staged canary deployment and rollback.

The proposer must never hold the credentials that authorize deployment.
