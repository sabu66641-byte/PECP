# PECP — Perpetual Emergence Control Protocol

**永久創発統制プロトコル**

PECP is the AI system itself: an integrated protocol that continuously generates questions and hypotheses, evaluates its own proposals, learns from measured outcomes, and updates accumulated knowledge and experience under explicit constraints.

PECP was formed by integrating the principles of **P.A.E.M.** (perpetual emergence) and **P.U.C.M.** (perpetual governance). They are the mutually necessary foundations that made PECP possible. They are not two standalone agents or nested submodules inside an external AI manager. PECP itself continuously performs emergence and governance.

## The lifecycle PECP replaces

A conventional foundation-model development lifecycle commonly separates expensive offline model training from release and later retraining. PECP changes the **knowledge-and-experience update path**:

| Conventional lifecycle | PECP's incremental path |
|---|---|
| Collect a large training corpus | Ingest new observations and measured episodes as they occur |
| Train or fine-tune model weights | Append versioned memories; update retrieval and measured learning state |
| Release a model snapshot | Keep the same runtime identity while its approved memory evolves |
| Knowledge becomes stale | Expire time-sensitive facts and create evidence-backed refresh work |
| Retrain to refresh the model's learned information | Verify new sources and integrate approved replacement knowledge without retraining model weights |

This does **not** claim that PECP has eliminated the need to train neural models for capabilities it does not possess. Its current internal reasoner is symbolic and bounded. PECP still needs richer reasoning, causal modeling, and skill acquisition to demonstrate general intelligence. What this architecture removes is the requirement to rebuild model weights every time already-known information changes.

## Continuous learning path

1. **Observe:** ingest an observation, task context, action, prediction, and outcome.
2. **Remember:** append the episode to a persistent, hash-chained journal.
3. **Compare:** measure success and prediction accuracy by task family.
4. **Emerge:** identify capability gaps, repeated failures, poor calibration, and expired factual knowledge.
5. **Propose:** generate bounded, falsifiable, reversible learning goals.
6. **Govern:** evaluate provenance, conflicts, risk, scope, and acceptance criteria.
7. **Integrate:** retrieve only trusted knowledge; keep raw episodes, hypotheses, and proposals separate from trusted facts.
8. **Refresh:** expire time-sensitive facts after an independently authorized freshness window, then require fresh evidence and independent attestation for replacement.
9. **Update online:** incrementally update outcome probabilities for the affected action/context from the new episode; do not refit a historical corpus or neural weights.
10. **Emerge experiments:** surface under-sampled conditions and generate observational hypotheses with explicit alternatives and falsifiers.
11. **Validate and govern:** abstain under uncertainty or detected drift; keep generated hypotheses separate from trusted facts and executable policies.
12. **Repeat:** resume from persistent memory after process restarts. An idle cycle is read-only and does not fill the journal with heartbeat noise.

The key difference is **incremental, versioned state evolution**, not periodic replacement of the entire intelligence model. New experiences alter PECP's operational knowledge state immediately; they do not require a new neural-model release. This is model-independent continual adaptation, not infinite compute or a proof of general intelligence.

## Current implementation

- API-independent bounded symbolic/state-gap reasoning.
- Persistent, append-only, SHA-256 hash-chained memory.
- Episodic records for context, action, outcome, success, and predicted success.
- Rolling success, prediction-accuracy, and Brier-score metrics, including per-task-family breakdowns.
- Event-sourced online learning: each scored episode updates only the affected action/context statistics and performs one bounded FTRL-Proximal gradient update; a restart reconstructs the model from the journal without neural-weight retraining.
- Multi-feature outcome prediction combines Bayesian categorical backoff with a sparse, hashed online logistic model for unseen context combinations. Forecasts are logged prequentially and evaluated with per-method Brier scores; recommendations still require separate uncertainty-aware evidence.
- Context-conditioned Bayesian outcome estimates, uncertainty intervals, conservative comparative recommendations, and action-specific drift abstention.
- PECP-generated observation agendas and falsifiable observational hypotheses from accumulated experience; hypotheses remain untrusted.
- Explicitly registered passive observation adapters that let the normal continuous loop collect traceable measurements and feed them back into online learning without executing generated actions.
- Opt-in federated read-only metadata observation from OpenAlex, Crossref, arXiv, and GitHub public repository search, with bounded requests, provider-specific pacing, cooldown/backoff, source URLs, and no full-text harvesting.
- All six faculties receive the same learning state: memory tracks measured experience, emergence prioritizes observations, governance reacts to drift, and the persistent self-model records evidence-based learning metrics.
- Optional expiry windows for independently attested, time-sensitive facts; a reviewer must set the TTL, and expired facts are excluded from trusted retrieval.
- Fresh knowledge replacement remains subject to provenance, conflict checks, validation, and independent reviewer attestation. The current reviewer allowlist is configuration-based, not cryptographic proof of a person's identity.
- Continuous process mode with graceful SIGINT/SIGTERM handling and exponential backoff for transient I/O failures.
- Read-only idle polling to avoid unbounded journal growth when there is no new work.
- An optional chronological holdout skill miner remains available for explicit batch audits; it is no longer run on every live continuity cycle.
- A runtime recommendation API (`recommend_action`) that prefers incrementally updated observational outcomes and falls back to a separately validated narrow skill policy when appropriate.
- Explicit abstention when sample counts are too small, uncertainty intervals overlap, environmental drift is detected, or independent outcomes are unavailable.

External language models may be optional tools in future integrations. They are not PECP's identity, authority, or runtime prerequisite. Model weights are not part of the ordinary knowledge-refresh cycle.

## Run

Install and test:

```bash
python -m pip install -e ".[dev]"
pytest
```

Run one cycle:

```bash
python pecp_engine.py --once
```

Run as a persistent process:

```bash
python pecp_engine.py --continuous --interval 60
```

Run an explicit federated public-metadata observation:

```bash
python pecp_engine.py --once --research-query "continual learning" --research-providers openalex,crossref,arxiv,github
```

The process resumes from the same journal after a restart. In Python, use `runtime.recommend_action("task_family", context)` to request an advisory recommendation. To enable active observation, explicitly register an operator-provided passive adapter with `runtime.register_observation_adapter(adapter)`; the continuous cycle will call only its `observe(request)` method for supported task families. PECP never dynamically loads generated adapters or executes suggested actions. Actual 24/7 availability still depends on a host, durable storage, observation sources, and an operator-configured restart policy. The GitHub Actions schedule is a periodic fallback, not a continuously running machine.

See [Architecture](docs/architecture.md), [Continuous operation](docs/continuous-operation.md), and [Chaos–Cosmos research](docs/chaos-cosmos.md).

## Capability boundary

PECP is an early reference implementation, not an autonomous general intelligence. It does not yet demonstrate broad natural-language understanding, validated causal/world models, autonomous acquisition of arbitrary executable skills, self-modifying production code, or consciousness. The incremental learner acquires bounded statistical associations from measured episodes, not general-purpose reinforcement learning; its recommendations are observational, not causal, and cannot infer counterfactual outcomes without environment-supplied ground truth. The optional batch skill auditor still requires independently referenced expected-action labels. Appending an episode is not the same as learning a skill; a queued hypothesis is not a fact. Capability improvements must be demonstrated by held-out benchmarks and retained performance.

## Integrated six-faculty cognitive architecture

PECP now exposes six interconnected faculties through one runtime, sharing one continuity journal and the same emergence/governance cycle:

1. **Thought and reasoning:** bounded arithmetic evaluation, propositional truth tables, forward-chaining inference, dependency-aware planning, and task decomposition.
2. **Understanding and reading:** sentence segmentation, extractive summaries, lexical context overlap, repeated-feature abstraction, ambiguity cues, and cautious perspective appraisal.
3. **Knowledge and memory:** provenance-aware retrieval across independently trusted semantic records, episodic observations, and validated procedural policies.
4. **Emergence and expression:** structured analogy, decomposition, inversion, and combination proposals. These are unverified hypotheses with suggested falsification tests, not automatically accepted facts.
5. **Governance and judgement:** evidence-coverage estimation, explicit uncertainty, hard-constraint precedence, and deferral when the evidence is inadequate.
6. **Self and subjectivity:** a persistent operational identity/capability model, mission-relative priorities, and bounded affect-appraisal variables.

Use the integrated core:

```python
from pecp import PECPRuntime

pecp = PECPRuntime()
report = pecp.think("計算: 2 + 3 * 4")
print(report["six_faculties"]["thought_reasoning"]["result"])

logic = pecp.evaluate_logic("A → A")
plan = pecp.plan([
    {"id": "implement", "depends_on": []},
    {"id": "verify", "depends_on": ["implement"]},
])
```

The formal arithmetic evaluator is AST-whitelisted and does not execute arbitrary Python. Propositional truth tables are exhaustive only up to the configured variable bound. Natural-language handling is bounded lexical/extractive analysis, not general language understanding. Affect appraisal infers tentative textual cues; it does not establish anyone's real feelings. A self-model and a subjective-stance representation do not demonstrate phenomenal consciousness. These limits are part of the design and must remain visible in evaluation reports.

## Advanced six-faculty capabilities

The initial six-faculty integration is extended with executable mathematics, persistent context, hierarchical memory, candidate concept/theory formation, long-horizon governance, and a persistent first-person operational self-model.

### Mathematics and proof checking

```python
from pecp import PECPRuntime
from pecp.advanced import ProofKernel

pecp = PECPRuntime()

# Exact rational polynomial identity
identity = pecp.prove_arithmetic_identity(
    "x**2 + 2*x + 1",
    "(x + 1)**2",
)

# Exhaustive propositional theorem proving
tautology = pecp.prove_tautology("(A and B) → A")

# A checkable induction proof object
body = {"op": "eq", "left": "n + 0", "right": "n"}
base = {
    "rule": "arith_eq",
    "formula": {"op": "eq", "left": "0 + 0", "right": "0"},
}
successor = ProofKernel.substitute_formula(body, "n", "(n + 1)")
step = {
    "rule": "implies_intro",
    "assumption": body,
    "proof": {"rule": "arith_eq", "formula": successor},
}
theorem = {"op": "forall", "var": "n", "domain": "nat", "body": body}
induction = pecp.prove_by_induction(theorem, base, step)

# Bounded finite-domain constraint solving
solution = pecp.solve_constraints(
    {"x": [0, 1, 2, 3], "y": [0, 1, 2, 3]},
    ["x + y == 3", "x < y"],
)
```

The proof kernel checks explicit natural-deduction proof objects, polynomial identities over exact rational coefficients, exhaustive propositional truth-table certificates, and the base/step obligations of natural-number induction. It is a small trusted kernel, not a complete implementation of higher-order mathematics. Induction proof objects must supply both independently checked subproofs. The finite-domain solver is exhaustive only within its configured state budget and never claims a result outside that finite domain.

### Understanding and persistent context

`PECPRuntime.think(text, session_id="...")` stores a bounded, append-only session history in PECP's journal. It retains recent turns, active goal candidates, unresolved questions, salient terms, intent hypotheses, and candidate referents across process restarts. Semantic frames mark subject/predicate, agent/action/object, conditional and causal patterns, negation, and modality. These frames are explicitly tagged as syntactic hypotheses; ambiguous pronouns and implied intent are not silently treated as certain.

### Hierarchical memory and forgetting control

```python
memory_map = pecp.memory_hierarchy()
consolidation = pecp.consolidate_memory(minimum_support=3)
retention = pecp.control_forgetting(max_active_episodes=2000)
```

PECP distinguishes trusted semantic memory, episodic observations, validated procedural skills, and candidate conceptual/theoretical knowledge. Consolidation creates evidence-linked candidates rather than self-attested facts. Forgetting control logically archives low-priority unsuccessful/unscored episodes while preserving the append-only journal; it does not erase successful episodes or audit history.

### Concept formation and theory candidates

`discover_concepts(observations=None)` identifies recurring compositional patterns. `generate_theories()` proposes task-family hypotheses with support episode IDs, measurable predictions, alternatives, and counterexample conditions. These are candidate concepts and theories, never trusted conclusions by default. Novelty and explanatory value require independent comparison and held-out tests.

### Long-horizon governance and calibration

`strategic_plan(objectives, resource_budget=..., horizon="long_term")` arbitrates multiple objectives using priority, urgency, impact, evidence confidence, risk, synergy, dependencies, deadlines/milestones, and resource limits. Protected constraints are checked before utility ranking. Forecasts may be recorded and resolved using traceable outcome references; `calibration_report()` reports Brier score and expected calibration error on the resolved forecast set.

### Persistent self-model and operational perspective

Every `think` cycle writes a versioned operational self-state containing focus, objective, attention targets, active plan, uncertainty cues, affect appraisal and last observation. `inspect_self_model()` checks identity, version continuity, journal integrity, self/environment boundaries and its first-person operational frame. Belief changes are retained as evidence-linked revisions that remain hypotheses pending independent validation.

This provides a persistent functional perspective and internal-state model. It does not establish phenomenal consciousness or felt emotion. The system must report this distinction instead of presenting simulated self-representation as proof of subjective experience.

## License

No license has been selected. All rights reserved by default until the project owner chooses otherwise.


## Further six-faculty deepening

The integrated cognitive cycle now cross-checks the outputs of all six faculties and produces bounded next actions instead of presenting each faculty as an isolated report.

- **Thought and reasoning:** exact single-variable linear equation solving over rational coefficients, with a substitution residual certificate. Use `PECPRuntime.solve_linear_equation("2*x + 3 = 7")` or the `solve:` prefix in `think`.
- **Understanding and reading:** context-similarity measurements, discourse relation candidates, and explicit ambiguity/clarification signals.
- **Knowledge and memory:** concept and theory candidates are retrievable alongside semantic, episodic and procedural memories, while remaining explicitly untrusted.
- **Emergence and expression:** every generated idea now includes alternative explanations and a falsification protocol.
- **Governance and judgement:** the integrated cycle detects unsupported reasoning, unverified proof claims, missing trusted evidence, and self-model consistency failures, then proposes bounded next actions.
- **Self and subjectivity:** each persistent self-state records a compact six-faculty state summary so later cycles can inspect what PECP actually did.
- Expensive episode-wide concept/theory mining is scheduled every fifth turn or invoked explicitly, rather than running on every ordinary message; conceptual event retrieval is bounded to the most recent 2,000 journal events.

These are inspectable bounded capabilities, not a claim of complete mathematics, human-equivalent understanding, or phenomenal consciousness.


## Six-faculty frontier upgrade

The mathematical kernel now includes bounded goal-directed proof synthesis for a restricted
intuitionistic propositional and polynomial-equality fragment. A generated proof is accepted
only after the independent proof checker reconstructs its conclusion. Search limits, unsupported
formula classes, and exhausted search budgets are reported separately.

The reader ranks possible antecedents using recency, repeated mentions, and active-goal
alignment. These are transparent salience features, not semantic certainty; ambiguous
references remain flagged for confirmation. Memory retrieval combines cosine overlap with
query-term coverage and keeps relevance ranking separate from epistemic trust. Creative
generation explores diversified feature pairs and attaches alternative explanations,
discriminating tests, and explicit falsification conditions. Governance reports a Pareto
frontier alongside its default scalar selection.

The public runtime method PECPRuntime.run_capability_assessment() runs an isolated,
deterministic regression suite across all six faculties. The report is persisted in the
operational self-model and used to identify the lowest-scoring faculty as a future development
priority. Its values are internal probe pass rates, not external benchmark rankings or claims
about general intelligence.


## PECP-owned native language model (initial research foundation)

PECP includes an optional, CPU-only character n-gram language-model baseline. It supports explicitly authorized training documents, deterministic train/validation separation, incremental count learning, next-character prediction, bounded unverified text continuation, held-out perplexity evaluation, and portable checkpoints. It requires no external model provider or third-party ML package.

This is an initial research baseline, **not** a Transformer or a general-purpose conversational model. Live user conversations are never ingested automatically, generated text is not trusted knowledge, and the model is not connected to the production dialogue answer path until it passes held-out quality and governance gates. See [Native Language Model](docs/native-language-model.md) for usage, limits, and the neural-model roadmap.


## Native PECP language model (no external model)

PECP includes a locally trainable byte-level BPE tokenizer and a compact decoder-only Transformer. The neural implementation uses the optional local PyTorch framework (install the CPU wheel from the official PyTorch CPU index), starts from random initialization, and trains only on explicitly authorized local data. It does not call a hosted model, external API, or pretrained model provider. The six-faculty runtime can analyze inputs and audit generated candidates; governance keeps all neural output unverified until independently validated. See docs/native-transformer.md.


### Native Japanese/English corpus training

PECP includes a rights-gated JSONL corpus stream for larger local datasets. Every
document requires a source URL, publisher, license, rights basis, explicit
rights-review and commercial-training attestations, language, family-level
split key, and a verified SHA-256. The trainer streams the corpus, keeps train,
validation, and test families separate, and reservoir-samples a bounded set of
training windows. No external model is required. See
[docs/native-transformer.md](docs/native-transformer.md) and
[docs/corpus-acquisition.md](docs/corpus-acquisition.md).

This is a scalable ingestion/training path, not a claim that a large corpus has
already been acquired or trained. No model is automatically trained on user
conversations or browser history.
