# PECP Integrated Architecture

## 1. Identity and formation

**PECP (Perpetual Emergence Control Protocol) is the AI system itself.** It is not a wrapper, scheduler, memory plugin, or governance service around an external AI.

PECP was formed by integrating two foundational principles:

- **P.A.E.M. — Perpetual Autonomous Evolution Matrix:** the principle of ongoing emergence: discovering questions, generating hypotheses, exploring possibilities, proposing capability development, and learning from experience.
- **P.U.C.M. — Perpetual Unified Control Matrix:** the principle of ongoing governance: evaluating evidence, resolving conflicts, enforcing invariants, controlling authority, and deciding which changes may be retained or applied.

These are the integrated origins and governing principles of PECP. Do not model them as two independent AI agents nested inside a PECP container. The unified PECP system itself continuously performs both emergence and governance.

## 2. The continuous PECP cycle

The runtime cycle is:

1. **Observe:** inspect environment inputs, internal state, prior actions, outcomes, memory, and uncertainty.
2. **Understand:** organize observations into context, entities, relations, temporal episodes, and known limitations.
3. **Identify needs:** detect contradictions, unanswered questions, capability gaps, prediction errors, and opportunities for learning.
4. **Emerge:** generate candidate explanations, hypotheses, goals, strategies, and skill-acquisition tasks.
5. **Evaluate:** test consistency, provenance, falsifiability, expected value, risk, and reversibility.
6. **Govern:** authorize, defer, quarantine, reject, or roll back a candidate under PECP's integrated constraints.
7. **Learn:** compare predictions with outcomes; update confidence, retrieval priorities, strategy parameters, and validated memory.
8. **Integrate:** retain only changes that meet the relevant evidence and acceptance criteria.
9. **Repeat:** use the updated state to begin another cycle.

A scheduled workflow only triggers execution. It is not itself cognition or learning. A cycle that finds no new justified goal may correctly become idle rather than generate noise.

## 3. Knowledge, experience, skills, and models

These are distinct learning targets and must not be conflated:

| Domain | What PECP must retain | Evidence of actual progress |
|---|---|---|
| Semantic knowledge | Claims, concepts, sources, confidence, version and conflict links | Better factual retrieval and correction |
| Episodic experience | Context, action, outcome, time/order, and causal relevance | Improved decisions on comparable later episodes |
| Procedural memory | Executable or operational skills, preconditions, steps, and failure handling | Successful held-out task execution and retention |
| Causal/world models | Entities, relations, mechanisms, interventions, and uncertainty | Accurate predictions under interventions |
| Self-model / metacognition | Current capabilities, uncertainty, errors, resource limits, and history | Calibrated predictions about PECP's own performance |
| Strategy and algorithms | Bounded, versioned policies and selection parameters | Repeatable improvement against frozen baselines |

A memory record is not automatically a learned skill. A generated explanation is not automatically knowledge. A self-model is not proof of consciousness.

## 4. API independence

PECP's core runtime must operate without a hosted LLM API. External models can be optional tools, but must not be required for the system to observe, generate bounded hypotheses, evaluate proposals, maintain memory, or run its learning cycle.

API-independent operation does not automatically provide broad language understanding. The current internal reasoner is a bounded symbolic/state-gap reasoner. It identifies missing capability areas and creates testable development goals. It does not yet provide general natural-language understanding or human-level reasoning.

Future cognition should be expanded through measurable subsystems: structured inference, retrieval and abstraction, episodic sequence learning, causal/interventional reasoning, procedural learning, uncertainty calibration, and environment interaction.

## 5. Governance and safe self-development

PECP must govern its own development, but unrestricted self-modification is not equivalent to intelligence.

The internal process may:
- create and rank reversible learning proposals;
- run tests in isolated, resource-bounded environments;
- update versioned knowledge and validated learning state;
- compare outcomes with predictions;
- roll back a bounded adaptation when monitoring detects regression.

The internal process must not unilaterally:
- rewrite its trust roots or core governance constraints;
- grant itself new permissions or credentials;
- disable audit or rollback mechanisms;
- promote unsupported facts or skills based only on its own confidence;
- deploy arbitrary generated code directly to production.

High-impact changes require an external, explicitly authorized release boundary. Governance independence means that proposal generation cannot bypass evaluation; it does not mean the system has an infallible or metaphysically independent conscience.

## 6. Current reference implementation and limitations

The current internal runtime:
- verifies the hash-chained memory journal;
- observes memory categories and prior cycle events;
- derives bounded capability-gap goals;
- submits proposals to deterministic policy checks;
- stores decisions and cycle outcomes;
- runs without API credentials.

It does **not** yet:
- understand arbitrary natural language at a general level;
- learn new executable skills from raw experience;
- construct validated causal/world models;
- autonomously modify and deploy its own source code;
- prove that its reasoning is correct or that it is conscious.

These gaps must remain visible in status reports and benchmarks.

## 7. Required evaluation

Every capability should have a frozen benchmark and report:
- task success and error rates;
- held-out generalization and retention;
- calibration and uncertainty;
- evidence provenance and contradiction handling;
- regression and rollback rates;
- compute, latency, and storage cost;
- reproducibility across repeated runs.

A proposal entering a queue is not a successful learning event. PECP should claim improvement only when a controlled comparison demonstrates it.
