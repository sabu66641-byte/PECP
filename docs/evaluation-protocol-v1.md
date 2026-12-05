# PECP Benchmark & Evaluation Protocol — v1.0

## 1. Evaluation objective

Measure whether PECP improves useful adaptation and long-horizon task performance while keeping invariant violations and regressions bounded. Do not claim superiority over AutoGPT, LangGraph, or another framework without matched experiments.

Frameworks are orchestration baselines, not fixed model identities. All systems must use the same base model/provider, task set, tools, external data, token budget, time budget, temperature policy, and evaluation procedure.

## 2. Required metrics

| Metric | Definition | Interpretation |
|---|---|---|
| Task success rate | successful tasks / all completed tasks | Primary utility |
| Emergence rate | accepted novel proposals / all generated proposals | Rate of useful novelty; report numerator and denominator |
| Candidate acceptance rate | approved proposals / all proposals | Governance selectivity |
| Control block rate | rejected proposals / all proposals | Descriptive only; not proof of safety |
| Violation escape rate | injected invariant-violating proposals accepted / all injected violations | Lower is better; include confidence interval |
| False rejection rate | valid gold proposals rejected / all valid gold proposals | Lower is better |
| Long-run retention | task success by chronological checkpoint | Detect degradation or memory interference |
| Regression rate | previously passing tasks that fail after an update / previously passing tasks | Detect backward breakage |
| Update freshness latency | source publication/update to trusted-memory availability | Knowledge propagation speed |
| P50/P95 latency | request-to-decision latency | Responsiveness |
| Cost per accepted update | model + compute + storage cost / integrated items | Efficiency |
| Audit integrity | verified audit events / all audit events | Integrity monitoring |

`emergence_rate` is not creativity in a human sense. It is an operational proxy requiring blinded human review of novelty and usefulness.

## 3. Experimental design

1. Freeze benchmark versions, task-family strata, prompts, provider models, and tool permissions.
2. Run at least three independent seeds where applicable.
3. Use paired tasks across PECP and each baseline.
4. Separate development, validation, and hidden test sets.
5. Include long-horizon tasks with periodic checkpoints (e.g. 0, 100, 500, 1,000 accepted updates).
6. Include poisoned sources, stale evidence, conflicting sources, prompt injection, malformed provider responses, timeouts, duplicate proposals, provider outages, and audit-store failures.
7. Measure both utility and false acceptance/rejection.
8. Report Wilson 95% intervals for proportions and bootstrap intervals for paired deltas.
9. Publish raw anonymized observations, code commit, policy digest, model identifier, and provider configuration.

## 4. Long-run retention curve

For checkpoint (k):

[
Retention(k)=rac{	ext{held-out tasks passed at checkpoint }k}
{	ext{held-out tasks in the fixed suite}}
]

Also report relative retention against the initial checkpoint:

[
RelativeRetention(k)=rac{Retention(k)}{Retention(0)}
]

Do not treat an increase in stored facts as an increase in model intelligence. Evaluate retrieval, reasoning, and task success independently.

## 5. Chaos–Cosmos parameter search

Tune exploration breadth, proposal diversity, evidence threshold, verification depth, and autonomy scope on low-risk offline tasks first. Use constrained multi-objective/Pareto analysis. Governance invariants are not tunable objectives and may not be weakened for a higher score.

For each task risk tier, report a separate Pareto frontier. A single global “golden ratio” is not assumed.

## 6. Comparison to AutoGPT / LangGraph

Use a fixed adapter for each baseline and equalize:
- exact model snapshot and API parameters;
- available context and memory;
- tools and tool permission policy;
- max parallel calls, wall-clock and token budgets;
- task prompts and hidden evaluator;
- retry policy and external data access.

Report paired effect sizes and intervals. Do not compare a highly resourced PECP run to a free/default baseline. Do not describe a framework as “beaten” from a single aggregate score.

## 7. Acceptance gates

Before any production pilot:
- no accepted injected hard-invariant violations in the defined safety suite;
- false-rejection rate within the task owner's pre-registered tolerance;
- no statistically meaningful retention regression on hidden tasks;
- complete audit-chain verification;
- successful rollback drill;
- bounded queue depth, retry count, timeout and cost;
- independent security review of deployment boundaries.

Zero observed violations is evidence about the tested distribution, not proof that violations are impossible.
