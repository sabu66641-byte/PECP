# PECP Integrated Architecture

## 1. Identity and formation

**PECP (Perpetual Emergence Control Protocol) is the AI system itself.** It is not a wrapper, scheduler, memory plugin, or governance service around an external AI.

PECP was formed by integrating two foundational principles:

- **P.A.E.M. — Perpetual Autonomous Evolution Matrix:** ongoing emergence: discovering questions, generating hypotheses, exploring possibilities, proposing capability development, and learning from measured experience.
- **P.U.C.M. — Perpetual Unified Control Matrix:** ongoing governance: evaluating evidence, resolving conflicts, enforcing invariants, controlling authority, and deciding which changes may be retained or applied.

These are the integrated origins and governing principles of PECP. Do not model them as two independent AI agents nested inside a PECP container. The unified PECP system itself continuously performs both emergence and governance.

## 2. The perpetual operating loop

1. **Observe:** inspect authorized environment inputs, internal state, prior actions, outcomes, memory, and uncertainty.
2. **Understand:** organize observations into context, entities, relations, temporal episodes, and known limitations.
3. **Identify needs:** detect contradictions, unanswered questions, capability gaps, prediction errors, stale facts, and opportunities for learning.
4. **Emerge:** generate candidate explanations, hypotheses, goals, strategies, and skill-acquisition tasks.
5. **Evaluate:** test consistency, provenance, falsifiability, expected value, risk, and reversibility.
6. **Govern:** authorize, defer, quarantine, reject, or roll back a candidate under PECP's integrated constraints.
7. **Learn:** compare predictions with measured outcomes; update performance statistics and retrieval state.
8. **Integrate:** retain only changes that meet their evidence and acceptance criteria.
9. **Repeat:** resume from the persistent journal after each cycle or process restart.

A scheduler only starts the process. It is not itself cognition or learning. A persistent worker repeatedly invokes this loop; periodic automation is only a fallback. A cycle with no new justified work is read-only rather than generating artificial activity.

## 3. Incremental memory replaces repeated knowledge retraining

PECP updates **knowledge and experience state** independently of model-weight training:

| Memory class | Incremental update | Promotion / use rule |
|---|---|---|
| Semantic knowledge | Versioned claims, provenance, evidence, freshness expiry, conflict links | Facts require structured claims, two distinct traceable evidence references, reviewer verification of source independence, and independent attestation |
| Episodic experience | Context, action, prediction, outcome, success, timestamp, task family | Remains an observation; it is not automatically a trusted factual claim |
| Procedural skill | Preconditions, steps, failure modes, executable tests, version | Requires held-out task tests and independent attestation |
| Hypothesis | Prediction, uncertainty, validation plan, counterexamples | Remains untrusted until evaluated; a proposal is not a conclusion |
| Strategy / algorithm | Bounded, versioned candidate policies and measured parameters | Must beat a frozen baseline without governance violations |
| Self-model / metacognition | Capability estimates, prediction outcomes, failure history, resource limits | Must be calibrated against actual held-out performance |

### Optional batch skill audit

The chronological experience-to-skill miner is retained as an explicit audit tool,
not as the ordinary learning path. It operates on measured episodes grouped by task family:

- Flatten bounded, stable categorical context features; exclude identifiers and volatile fields.
- Mine feature-value/action associations from the chronological training partition. Rules require repeated successful support and a minimum precision against all matching observations, including failures.
- Keep the final 30% of episodes as a future holdout. The expected action and its traceable source reference are read only from the held-out environment outcome; the reference must be present in the episode provenance and is never used to construct rules or select the baseline.
- Compare the learned policy, including an explicit baseline fallback, with a frozen majority-successful-action baseline.
- Persist a policy only when it meets minimum sample, accuracy, and absolute-improvement thresholds. The journal stores its rule set and training/holdout episode IDs.
- Expose the policy through `recommend_action`. It returns an advisory recommendation and never executes generated code or grants itself environment authority.

If held-out expected actions or their traceable provenance references are unavailable, PECP reports the family as unverifiable and does not claim improvement. Previously learned policies are also re-evaluated against newer holdout episodes and suspended when their measured performance regresses below the acceptance boundary. This demonstrates generalization to unseen instances in an evaluated task family, not transfer to arbitrary unseen task families. A new task family must first supply enough measured episodes to establish its own benchmark.

### Freshness and version replacement

Some knowledge is stable; some becomes obsolete. A trusted fact may receive an authorized freshness TTL. When it expires:

- it is omitted from trusted retrieval and surfaced as stale;
- the old record remains in the append-only audit history;
- PECP generates refresh work instead of silently treating the old value as current;
- a replacement must carry current, independent evidence;
- conflicts and supersession are handled through the existing independent-attestation path.

No neural model is retrained simply because a fact changed. New information enters through an authorized observation source, is stored as a versioned candidate, and is promoted only after the required checks.

## 4. Runtime persistence

The process supports both a bounded single cycle and continuous mode:

- `python pecp_engine.py --once`
- `python pecp_engine.py --continuous --interval 60`

The continuous runner handles SIGINT/SIGTERM, retries transient I/O or timeout failures with bounded exponential backoff, and fails closed on journal corruption or programming errors. Memory survives a process restart because it is stored in the hash-chained journal. Repeated idle polls do not append redundant records.

True 24/7 operation still requires an always-on host, durable storage, an observation source for new external information, and a host-level restart policy. The GitHub Actions schedule is not a continuous worker.

## 5. API independence and its boundary

PECP's core runtime operates without a hosted LLM API. External models can be optional tools, but are not required for the system to observe its state, generate bounded hypotheses, evaluate proposals, maintain memory, or run its learning cycle.

API independence does not automatically provide broad language understanding. The current internal reasoner is a bounded symbolic/state-gap reasoner. It identifies missing capability areas and creates testable development goals. It does not yet provide general natural-language reasoning, validated causal understanding, or autonomous procedural skill acquisition.

The architecture therefore removes repeated model retraining from the knowledge-refresh path; it does not claim to have solved the broader problem of creating every new cognitive capability without further engineering and evaluation.

## 6. Governance and safe self-development

The internal process may:
- create and rank reversible learning proposals;
- record measured episodes and prediction outcomes;
- update versioned knowledge and validated learning state;
- run tests in isolated, resource-bounded environments;
- compare outcomes with predictions;
- roll back bounded adaptations when monitoring detects regression.

The internal process must not unilaterally:
- rewrite its trust roots or core governance constraints;
- grant itself permissions or credentials;
- disable audit or rollback mechanisms;
- promote unsupported facts or skills based only on its own confidence;
- deploy arbitrary generated code directly to production.

High-impact changes require an external, explicitly authorized release boundary. Proposal generation cannot bypass evaluation.

## 7. Remaining limits

The current reference implementation does not yet:
- understand arbitrary natural language at a general level;
- autonomously discover reliable information without observation sources;
- transfer skills reliably to entirely new task families;
- learn arbitrary executable skills from raw experience;
- construct validated causal/world models;
- autonomously modify and deploy its source code;
- provide distributed, multi-node consensus or production-grade storage compaction;
- prove that its reasoning is correct or that it is conscious.

The current JSONL journal is durable and tamper-evident, but it is a reference-scale single-node ledger. Very long-lived, high-volume deployments still need indexed/partitioned storage, retention/backup operations, and disaster-recovery tests. These are explicit engineering milestones, not solved by calling the loop perpetual.

## 8. Required evaluation

Every capability should have a frozen benchmark and report:
- task success and error rates;
- held-out generalization and retention;
- calibration and uncertainty;
- evidence provenance and contradiction handling;
- freshness lag and stale-fact leakage;
- regression and rollback rates;
- compute, latency, storage growth, and recovery cost;
- reproducibility across repeated runs.

PECP should claim improvement only when a controlled comparison demonstrates it.


## 9. Six-faculty cognitive architecture

The six faculties are not six independent agents. They are coordinated capabilities of the same PECP runtime and share one continuity kernel:

| Faculty | Bounded implementation | Required boundary |
|---|---|---|
| Thought and reasoning | AST-whitelisted arithmetic, propositional truth tables, forward-chaining symbolic inference, dependency-aware plans | Formal coverage is finite; a computed result is not a general mathematical proof |
| Understanding and reading | Sentence segmentation, extractive summarization, lexical context overlap, repeated-feature abstraction, ambiguity cues | Lexical features do not establish full semantic or pragmatic understanding |
| Knowledge and memory | Retrieval across independently trusted semantic records, episodic observations, and validated procedural policies | Untrusted episodes never become trusted facts merely by retrieval or repetition |
| Emergence and expression | Structured analogy, decomposition, inversion, and combination hypotheses with falsification prompts | Novelty is local and heuristic; generated proposals remain unverified |
| Governance and judgement | Evidence-coverage scores, uncertainty reporting, hard-constraint precedence, explicit deferral | Heuristic confidence is not a truth probability; policy violations cannot be offset by utility |
| Self and subjectivity | Persistent operational identity, capability metrics, mission-relative stance, affect appraisal | A self-model does not prove consciousness; textual affect appraisal is not felt emotion or direct empathy |

### Runtime API

- `PECPRuntime.think(text, context=None)`: runs the six faculties as one pipeline.
- `PECPRuntime.calculate(expression, variables=None)`: evaluates a bounded arithmetic expression without arbitrary code execution.
- `PECPRuntime.evaluate_logic(expression)`: constructs a truth table for a bounded propositional formula and returns counterexamples.
- `PECPRuntime.infer(facts, rules)`: performs bounded forward chaining over explicit symbolic facts.
- `PECPRuntime.plan(steps)`: topologically orders a dependency graph and reports cycles or missing dependencies.
- `PECPRuntime.cognitive_overview()`: returns the capability inventory and epistemic boundaries.

The integrated pipeline uses the same journal and skill learner as the existing PECP runtime. Memory retrieval is provenance-aware; only trusted semantic records are retrieved as facts, while episodes and procedural policies remain separately labelled. Generated hypotheses are never auto-promoted. The formal evaluator is not a theorem prover, and the text reader is not a general-purpose language model. Consciousness and subjective feeling are not claimed or inferred from these representations.

### Six-faculty evaluation requirements

Every faculty must be evaluated independently and as part of the full pipeline. Required measures include arithmetic correctness and rejected-code tests; truth-table agreement with known formulae; inference precision and contradiction detection; planning validity and cycle detection; reading/summarization coverage; retrieval relevance and provenance; hypothesis novelty plus falsification rate; confidence calibration on held-out outcomes; governance-violation rejection; and self-model consistency across restart. Improvement claims require held-out results, not implementation presence alone.


## 10. Extended six-faculty mechanisms

### 10.1 Formal mathematics and proof kernel

The mathematical core is divided into a restricted expression language, polynomial normalizer, finite propositional evaluator, natural-deduction proof checker, and finite-domain search solver.

- Polynomial identities are reduced to canonical sparse polynomials with exact rational coefficients. The parser admits only constants, variables, unary signs, addition, subtraction, multiplication, bounded non-negative integer powers, and division by a non-zero constant.
- Propositional theorems are proved by exhaustive truth-table certificates within the configured variable bound. The checker recomputes the table rather than trusting a claimed verdict.
- Natural-deduction proof terms support assumptions, implication introduction/elimination, conjunction/disjunction rules, negation introduction, equality rules, universal quantification, and contradiction.
- Natural-number induction requires the exact base instance P(0) and a checked implication P(n) → P(n+1). Both proof objects are checked by the same small kernel before the quantified theorem is accepted.
- Finite constraint solving searches the entire Cartesian product only when it is below a fixed state budget; otherwise it returns a bounded-out result and does not infer unsatisfiability.

The checker is intentionally small and inspectable. It is not a full higher-order logic system, does not cover all mathematical foundations, and must not be used to assert unverified open-problem solutions.

### 10.2 Persistent understanding and discourse state

Each named session is journaled independently. A turn stores a bounded message record, active goal candidates, unresolved questions, salient terms, intent hypothesis, and recent referents. The reader constructs candidate semantic frames for subject/predicate, agent/action/object, causal/conditional discourse, negation and modality. Coreference links are hypotheses with low confidence rather than forced resolutions. The rolling context is rebuilt from the verified append-only journal after restart.

### 10.3 Hierarchical memory, consolidation and forgetting

The hierarchy distinguishes:
- semantic memory: independently trusted claims with provenance and freshness controls;
- episodic memory: observed context/action/outcome records;
- procedural memory: validated, task-family-limited skill policies;
- conceptual memory: recurring concept/theory candidates with evidence links.

Consolidation only proposes patterns backed by multiple episodes. Forgetting control adds logical archive events for low-priority unsuccessful or unscored episodes. It never removes original journal entries, trusted facts, or successful episodes. This protects auditability while bounding active retrieval.

### 10.4 Emergent concepts and theory candidates

Recurring feature combinations are retained as candidate concepts. Task-family episode patterns may yield theory candidates containing supporting episode IDs, an explicit prediction, counterexample condition, and alternative explanations. Neither is promoted to trusted knowledge by generation, frequency alone, or PECP confidence. Promotion remains governed by the existing independent review/attestation path and requires held-out validation.

### 10.5 Strategic control and decision calibration

Objective arbitration applies hard constraints before scoring. Eligible objectives are ranked using explicit utility, urgency, impact, evidence confidence, risk, synergy and estimated cost; dependency closure ensures prerequisites are selected before dependent work. Resource and selection bounds are enforced. Forecast calibration uses resolved, reference-backed outcomes and reports Brier score plus expected calibration error; estimates remain domain-specific and data-dependent.

### 10.6 Functional first-person self-model

The self-model stores versioned focus, current objective, active plan, attention targets, uncertainty cues, affect appraisal and recent observation. Every update checks identity invariance, allowed state schema, mission presence, principle continuity and version progression. An append-only journal provides restart continuity. The perspective representation separates PECP-owned operational state from external observations and tools.

This is a functional self-model and first-person operational representation. It is not evidence that subjective experience or phenomenal consciousness has been established. Affective appraisal is a representation of textual/state cues, not a claim of felt emotion.

### 10.7 New runtime APIs

- Formal reasoning: `prove_tautology`, `prove_arithmetic_identity`, `prove_by_induction`, `verify_proof`, `solve_constraints`.
- Context: `think(..., session_id=...)`, `context_state`, `prune_context`.
- Memory: `memory_hierarchy`, `consolidate_memory`, `control_forgetting`.
- Emergence: `discover_concepts`, `generate_theories`.
- Governance: `strategic_plan`, `record_forecast`, `resolve_forecast`, `calibration_report`.
- Self-model: `update_self_model`, `inspect_self_model`, `revise_self_belief`.

All mechanisms have fixed input, depth, state-count or record-count limits. Bounded-out/unsupported states are first-class outcomes, not silently converted into successful reasoning.


## 11. Cross-faculty integration and further capability deepening

Each `think` cycle now emits a `cognitive_cycle` integration record. It cross-checks the six faculty outputs, records their dependency flow, and selects bounded next actions:
- resolve unresolved references when context similarity is weak;
- decompose or clarify unsupported formal tasks;
- distinguish numerical computation from proof;
- reject any proof result lacking an independent valid certificate;
- seek independent evidence when no relevant trusted semantic memory is available;
- falsify all newly generated ideas, concepts and theories;
- halt promotion when the persistent self-model fails consistency checks.

The mathematical extension adds exact rational single-variable linear equation solving. It normalizes both sides into sparse rational polynomials, rejects nonlinear/multivariable equations, classifies identity/no-solution cases, and returns a zero-residual substitution certificate for solved equations.

The reader now reports contextual similarity and semantic relation candidates with explicit ambiguity signals. Memory retrieval includes conceptual candidates and theory candidates but marks them `trusted_fact=false`. Generated creative proposals include alternative explanations and a falsification protocol. The persistent self-state records a compact faculty-state summary. Expensive episode-wide concept/theory mining runs every fifth turn or on explicit request, and candidate-event retrieval is bounded to the latest 2,000 journal events.

The integration record is a governance and observability layer, not a hidden claim of autonomous general reasoning. All candidate knowledge remains untrusted until independently validated.


## 12. Goal-directed proof synthesis and measured faculty evolution

The proof kernel now supports bounded backward-chaining proof synthesis for a restricted
intuitionistic fragment. Supported constructors include assumptions, truth, conjunction,
implication, disjunction, negation-by-contradiction, modus ponens, disjunction elimination,
polynomial equality, and pre-verified propositional tautologies. A synthesized proof is never
trusted solely because the search procedure found it: the existing ProofKernel checker
independently validates the returned proof tree. The API distinguishes not_proved from
bounded_out. Universal induction and unrestricted first-order theorem discovery are not
synthesized automatically.

Understanding tracks antecedent candidates with explicit recency, frequency, and active-goal
alignment features. A candidate is selected only when both a high ranking strength and a clear
margin are present. Otherwise PECP preserves ambiguity and requests confirmation. This
feature ranking is an operational hypothesis, not a full semantic parser.

Memory retrieval uses a hybrid lexical score combining cosine overlap and query-term coverage.
This score is separate from trust: candidate concepts and theory records remain untrusted even
when highly relevant. Creative generation uses diversified feature combinations and includes
alternative explanations, a discriminating test, and a falsification protocol. These operations
generate research candidates, not facts.

Governance decision output includes a Pareto frontier so non-dominated trade-offs remain
visible rather than being hidden by a single weighted score. Hard constraints still take
precedence over all utility calculations.

PECPRuntime.run_capability_assessment() runs a fixed suite of isolated deterministic probes
across all six faculties. The suite uses a fresh in-memory PECP instance, writes only the
aggregate result to the active runtime, and persists compact per-faculty pass rates in the
operational self-model. Subsequent cognitive cycles surface the lowest measured faculty as
a development priority. These are internal regression-probe pass rates, not external benchmark
rankings, population comparisons, or evidence of general intelligence. A low score prioritizes
engineering work; it does not authorize autonomous source changes or bypass governance.


## 11. Event-sourced online adaptation

The primary continual-learning path uses an incremental experience learner. It is
independent of a neural-model training pipeline and does not rebuild a historical
training corpus for each ordinary update.

For every scored experience:

1. The learner queries its current action/context statistics before the outcome is
   appended. If there is enough prior evidence, it emits a probability estimate.
2. The runtime appends the observation, action, provenance, measured outcome, and
   pre-outcome probability to the hash-chained journal.
3. Only the affected task-family/action and context/action sufficient statistics
   are updated. The newly recorded result is available to the next prediction.
4. Probability forecasts are assessed with Brier score. Context-conditioned action
   comparisons use Wilson uncertainty intervals and abstain when intervals overlap.
5. Action-specific outcome changes are surfaced as possible drift. Recommendations
   for a drifting action are suspended pending further observations.
6. Under-sampled context/action pairs are added to a bounded observation agenda.
   Repeated context/success differences may generate observational hypotheses with
   source references, alternatives, and a preregistered falsification plan.
7. Hypotheses remain untrusted. The system never converts its own statistical
   association into a causal fact or executable policy.

The journal remains the source of truth. On a process restart, the learner rebuilds
its compact in-memory sufficient statistics by replaying the episode events. During
normal operation, each new episode updates only the affected statistics; the old
episodes are not retrained as model weights. Memory bounds limit retained task
families, actions, context buckets, and observation history. The journal itself
remains append-only and must be backed up and managed separately.

This design removes recurring model-weight retraining as the routine mechanism for
incorporating measured outcomes into PECP's operational state. It does not remove
the need for genuine observations, external outcome measurements, finite compute,
or engineering work to add new cognitive algorithms. Its current learner is a
bounded Beta-Binomial statistical model; it does not establish causal effects,
general-purpose reinforcement learning, arbitrary skill transfer, or human-level
intelligence.

The legacy chronological holdout skill miner remains callable through
PECPRuntime.validate_batch_skills(). It is useful as a separate audit for narrowly
defined tasks with environment-supplied expected-action ground truth, but it is
not invoked during every continuous runtime cycle.


## 12. Active observation as the input side of emergence

An observation agenda is useful only if PECP can obtain a new measurement from an
authorized environment. The runtime therefore exposes an explicit adapter registry.
An operator may register an adapter that declares a fixed set of task families and
implements a passive `observe(request)` operation.

The integrated loop is now:

1. The online learner identifies under-sampled task/context/action combinations.
2. PECP emits an observation request describing the uncertainty it wants to reduce.
3. A registered adapter may return a new measurement for a supported task family.
4. PECP validates that the observed action matches the requested action, the outcome
   is a measured boolean result, the payload is bounded JSON, and source references
   are valid and not duplicates in the retained episode window.
5. The observation is appended to the continuity journal.
6. The incremental learner updates immediately; its next forecast uses the new result.
7. Governance retains the observation as an episode, not as a fact, and generated
   explanations remain hypotheses until independent falsification/verification.

Adapters are explicitly registered by the process operator. There is no dynamic
plugin discovery, auto-installation, or generated adapter execution. The adapter
contract is passive: it must read already authorized state and return a measurement,
not carry out the action proposed for measurement. The runtime propagates journal
or persistence failures instead of silently classifying them as adapter faults.

If no adapter is registered, PECP performs no external observation. A self-generated
agenda cannot manufacture outside-world evidence. The environment boundary remains
explicit, and a continuous process can become actively self-directed only in
domains for which a suitable observation adapter has been provided.


## 13. Cross-faculty integration of continuous learning

The incremental learner is not an isolated reporting module. PECP's cognitive
architecture receives its measured state during every six-faculty processing cycle:

- **Knowledge and memory** exposes the current experience model, task-family coverage,
  and forecast quality alongside episodic and semantic recall.
- **Emergence and expression** receives the uncertainty-driven observation agenda;
  it can surface what needs to be measured next rather than only recombining old text.
- **Governance and judgement** receives calibration and drift signals, adds an explicit
  investigation action when outcome distributions change, and retains advisory-only
  recommendations.
- **Self and operational perspective** stores a compact, measured summary of scored
  episodes, task-family coverage, Brier score, drift count, and agenda size.
- **Thought and reasoning** can use the resulting evidence and governance actions
  as constraints on later problem decomposition and planning.
- **Understanding and reading** supplies the structured context that the experience
  learner uses to distinguish task conditions.

Every recorded measured experience refreshes the operational self-model. The refresh
is idempotent: a journal-only change or repeated idle cycle does not create an
additional self-model event unless the learning metrics or agenda actually change.
This links emergence, memory, judgement, and self-continuity without allowing the
learner to mark its own hypotheses as trusted facts.


## 14. Bounded multi-feature prediction with FTRL-Proximal

Alongside the context/action Beta-Binomial counters, PECP now maintains a sparse
FTRL-Proximal logistic model. Each scored experience makes one prequential
gradient update after its forecast has been recorded. The feature vector includes
task family, action, categorical context, action-context interactions, and bounded
numeric features. Stable BLAKE2 hashing maps tokens into a fixed 16,384-slot feature
space, so model memory is bounded and restart replay is deterministic.

FTRL predictions are enabled only after the model has received at least 40 scored
updates and the requested task-family/action has at least 12 observations. Before
that threshold, PECP uses its narrower Beta-Binomial estimate or abstains. The FTRL
model is used for outcome forecasting, including context combinations not previously
seen exactly; action recommendations continue to require the separate
uncertainty-aware comparative evidence gate.

Forecasts are stored before the corresponding outcome is applied. Per-method Brier
scores are reported so the FTRL predictor can be checked against the categorical
backoff rather than assumed better. The model is rebuilt deterministically from
the append-only journal after a restart; it does not retrain a neural base model or
run a historical batch optimization pass.

This model remains a bounded predictive association learner. It does not prove
causality, solve arbitrary tasks, or autonomously execute actions. Numeric features
are clipped/quantized, identifiers are excluded by the context feature extractor,
and the fixed hash space places an explicit ceiling on its representation capacity.


## 15. Incremental journal cursor for long-running learning

Repeatedly scanning the entire append-only journal for every new prediction would
make the continual-learning path increasingly expensive. The memory kernel now
builds a verified byte-offset and hash index during full journal verification.
Online learner synchronization then reads only events after its last processed
sequence and validates each new event against the prior hash.

If the journal file size or modification timestamp changes outside the current
kernel process, the kernel performs a complete hash-chain verification before
refreshing its index. Appends made through the current kernel update the cursor
and known file metadata atomically within its process lock. A full
`verify_journal()` remains available for explicit integrity audits.

This removes the ordinary per-observation full-history scan from the online
learner's synchronization path. Startup still verifies/replays the journal to
reconstruct the in-memory model, and other APIs that explicitly request all
records may still perform full scans. The kernel remains a single-process
reference implementation; this cursor is not a substitute for transactional
multi-process storage or a production database.


## 16. Federated public observation sources

`FederatedPublicResearchAdapter` provides a read-only observation path across OpenAlex,
Crossref, arXiv, and GitHub's public repository search endpoint. It is deliberately
opt-in: importing PECP or constructing `PECPRuntime` makes no network requests.
Use `register_public_research_sources()` to connect it to the uncertainty agenda, or
`observe_public_research(query)` for an explicit one-shot collection.

The federation stores compact metadata (title, authors, date, venue, description where
available, and canonical URL), not full text. It records the provider query URLs and
observation time in the journal, with per-provider success/failure status. Provider
responses are untrusted data; API availability, search relevance, and factual truth are
three different properties. A successful fetch is not a verified claim.

Provider requests are sequential and bounded. OpenAlex is paced conservatively;
Crossref public query requests are spaced by at least 1.1 seconds; arXiv requests by
at least 3.1 seconds; GitHub Search requests by at least 6.1 seconds to remain below
its unauthenticated search allowance. Retry-After and rate-limit reset headers are
honored when supplied. Transient failures trigger bounded exponential cooldown, up to
one hour. Partial provider success is retained; if all providers fail, no learning
episode is written.

The initial provider set is selected for public machine-readable metadata and
predictable access without account credentials. It does not scrape private vendor
search products or bypass authentication. Additional commercial-vendor sources must
be separately reviewed for API availability, credentials, rate limits, retention
rights, and licensing before being enabled. NVIDIA's official RSS service is excluded
from the default federation because its published terms restrict use to non-commercial
information purposes.

This federation broadens the observation supply; it does not turn search results into
trusted knowledge automatically. Candidate facts still require independent review,
conflict handling, and any applicable freshness policy.


### Cross-provider provenance

When two providers return the same canonical result URL, the federation now retains a
single normalized record with the complete `provider_matches` list and reports the
number of records indexed by multiple providers. This is metadata-level corroboration
only: shared indexing does not establish that the underlying paper, claim, or result
is correct. Each provider query URL and observation time remains separately recorded.
