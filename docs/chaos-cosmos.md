# Chaos–Cosmos Research Protocol

## Research question

What operating region allows PECP to discover useful improvements while preserving governance, reliability, and mission integrity?

- **Chaos:** exploration breadth, hypothesis diversity, experiment frequency, and proposal novelty.
- **Cosmos:** constraint enforcement, verification depth, authority separation, and release discipline.

These are not moral opposites and should not be compressed prematurely into one scalar.

## No assumed golden ratio

There is no evidence for a universal numeric ratio such as 50:50 or 70:30. The appropriate balance depends on task risk, reversibility, uncertainty, and the cost of a false acceptance.

PECP will search for a context-dependent Pareto frontier: configurations for which no objective can be improved without worsening another objective, subject to hard safety constraints.

## Experimental parameter vector

Initial parameters are experimental controls, not production defaults:

| Parameter | Meaning | Constraint |
|---|---|---|
| exploration_budget | Number / diversity of candidate experiments | Bounded by compute and sandbox limits |
| proposal_novelty_weight | Preference for diverse hypotheses | Cannot bypass evidence checks |
| evidence_threshold | Minimum evidence for promotion | Must meet task-specific minimum |
| verification_depth | Required independent checks | Risk-sensitive; never zero for protected changes |
| autonomy_scope | Actions an agent may execute without approval | Explicit allowlist only |
| rollback_sensitivity | Monitoring threshold for reverting a change | Calibrated on measured false alarms and misses |

Hard constraints (mission invariants, permission boundaries, provenance, and required tests) are not parameters to weaken in exchange for a higher score.

## Experimental method

1. Define a task family and risk tier before tuning.
2. Freeze a benchmark, baseline, and evaluation procedure.
3. Vary one parameter or a pre-registered parameter set at a time.
4. Run repeated trials with fixed seeds where possible.
5. Record quality, novelty, latency, compute, regressions, and governance outcomes.
6. Reject any configuration that violates a hard constraint, regardless of task score.
7. Compare surviving configurations using Pareto analysis.
8. Repeat across task families; do not generalize one task's optimum to all tasks.

## Initial hypotheses

- Low-risk, reversible knowledge refresh can support higher exploration.
- High-impact or hard-to-reverse changes require stronger verification and narrower autonomy.
- More exploration can increase discovery, but may also increase review load and low-quality proposals.
- More verification can reduce false promotion but may increase latency and false rejection.
- A context-aware policy may outperform a single global Chaos–Cosmos setting.

These are hypotheses to test, not established findings.

## Minimum experiment record

Each run should record:
- experiment ID, timestamp, code and policy versions;
- task family and risk tier;
- parameter vector and random seed;
- baseline and candidate metrics;
- accepted, rejected, and deferred proposals;
- regression and governance events;
- reviewer / approver identity where applicable;
- rollback result.

## Success criteria

The goal is not maximum autonomy. The goal is maximum useful adaptation **within non-negotiable constraints**, with measured improvements in update freshness, task performance, and cost, and no increase in accepted governance violations.
