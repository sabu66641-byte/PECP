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
9. **Acquire skills:** mine recurring context/action patterns from successful and failed episodes, build bounded action-selection policies, and evaluate them on later held-out cases.
10. **Repeat:** resume from persistent memory after process restarts. An idle cycle is read-only and does not fill the journal with heartbeat noise.

The key difference is **incremental, versioned state evolution**, not periodic replacement of the entire intelligence model.

## Current implementation

- API-independent bounded symbolic/state-gap reasoning.
- Persistent, append-only, SHA-256 hash-chained memory.
- Episodic records for context, action, outcome, success, and predicted success.
- Rolling success and prediction-accuracy metrics, including per-task-family breakdowns.
- Optional expiry windows for independently attested, time-sensitive facts; a reviewer must set the TTL, and expired facts are excluded from trusted retrieval.
- Fresh knowledge replacement remains subject to provenance, conflict checks, validation, and independent reviewer attestation. The current reviewer allowlist is configuration-based, not cryptographic proof of a person's identity.
- Continuous process mode with graceful SIGINT/SIGTERM handling and exponential backoff for transient I/O failures.
- Read-only idle polling to avoid unbounded journal growth when there is no new work.
- Experience-to-skill learning: mine categorical context/action regularities, quantify support and precision, and persist only policies that beat a frozen majority-action baseline on chronological held-out cases.
- A runtime recommendation API (`recommend_action`) that reuses validated policies for unseen instances in a previously evaluated task family.
- Explicit abstention when sample counts are too small, ground truth is unavailable, or the learned policy fails to beat baseline.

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

The process resumes from the same journal after a restart. In Python, use `runtime.recommend_action("task_family", context)` to request a validated skill recommendation; the result is advisory and does not execute actions. Actual 24/7 availability still depends on a host, durable storage, network access for any external observations, and an operator-configured restart policy. The GitHub Actions schedule is a periodic fallback, not a continuously running machine.

See [Architecture](docs/architecture.md), [Continuous operation](docs/continuous-operation.md), and [Chaos–Cosmos research](docs/chaos-cosmos.md).

## Capability boundary

PECP is an early reference implementation, not an autonomous general intelligence. It does not yet demonstrate broad natural-language understanding, validated causal/world models, autonomous acquisition of arbitrary executable skills, self-modifying production code, or consciousness. The new skill learner acquires narrow, inspectable categorical policies from measured episodes; it is not general-purpose reinforcement learning and cannot infer counterfactual outcomes without environment-supplied ground truth. Appending an episode is not the same as learning a skill; a queued hypothesis is not a fact. Capability improvements must be demonstrated by held-out benchmarks and retained performance.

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

## License

No license has been selected. All rights reserved by default until the project owner chooses otherwise.
