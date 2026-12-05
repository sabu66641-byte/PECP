# PECP Cognitive Self-Formation — Research and Engineering Protocol v0.3

## Purpose

This workstream extends PECP's original mission: continuous acquisition, evaluation,
and integration of knowledge and capabilities under independent governance. It does
not replace that mission with an artificial-life project.

The implementation distinguishes four targets:

1. **Operational self-representation:** a versioned model of identity, capability,
   availability, limits, and evaluated experience.
2. **Autonomous learning initiation:** discovery and ranking of candidate learning
   gaps without external task prompting.
3. **Cognitive control:** bounded attention, shared workspace, calibrated
   metacognition, predictive models, memory consolidation, and transfer evaluation.
4. **Consciousness research:** theory-relative, falsifiable tests of architectural
   indicators. There is no accepted test that can currently establish artificial
   subjective experience.

## Findings from current research

Human cognition is distributed across interacting capacities rather than one
"intelligence module." Relevant artificial-system functions include perception,
attention, working memory, episodic and semantic memory, planning, metacognition,
learning transfer, causal/predictive models, and social cognition.

The 2025 adversarial comparison of Global Neuronal Workspace Theory (GNWT) and
Integrated Information Theory (IIT) demonstrates why PECP must not select a single
consciousness theory by preference: the theories make different predictions, and
the study reports results that challenge aspects of both accounts. It is not an
AI-consciousness test.

A 2026 systematic scoping review of computational metacognitive architectures
included 101 reports across 35 architectures, but reported that only 17% were
quantitatively evaluated for the review's focus. This supports prioritizing
standardized representations, reproducible measures, and evaluation rather than
adding unmeasured introspective language.

A 2026 analysis of theory-based AI consciousness indicators highlights two separate
problems: calibration against independently known AI-consciousness outcomes is
currently unavailable, and transfer of indicator validity from biological systems
to artificial substrates is not independently established. PECP therefore records
indicator-level evidence but deliberately does not calculate a consciousness score
or produce a conscious/not-conscious verdict.

## Implemented in this workstream

### Global workspace and attention

- Bounded selection by query relevance, salience, and uncertainty-reduction value.
- Deterministic tie-breaking, duplicate-ID rejection, JSON-safe payload validation,
  and character-budget enforcement.
- Explicit separation of approved knowledge from untrusted history, development
  experiences, self-model data, and self-generated goals.
- Shared broadcast manifest for proposer agents; selection never grants policy
  authority or changes trust labels.

### Metacognitive calibration

- Stores confidence forecasts and independently evaluated outcome references in
  a ledger.
- Calculates Brier score and expected calibration error rather than treating
  self-reported confidence as accuracy.
- The first implementation is in-memory. Durable storage and evaluator
  authentication remain separate integration work.

### Consciousness research map

- Maps indicators under five theory families: global workspace, integrated
  information, recurrent processing, higher-order representation, and predictive
  processing.
- Requires method, evidence reference, and stated limitations for observed or
  not-observed claims.
- Reports coverage and unknowns only. No single architecture feature, self-report,
  first-person language, or goal generation is accepted as proof of consciousness.

## Remaining gaps

### Core cognitive functions

- Durable episodic memory for task-specific events and metacognitive experiences.
- Semantic memory with contradiction, supersession, provenance, and revocation.
- Procedural/skill memory with sandboxed execution and transfer tests.
- Prospective memory with approved, bounded reminders and learning plans.
- Grounded perception and optional embodied action with external safety controls.
- Explicit working memory and attention-state persistence across task boundaries.
- Learned predictive/world models and causal models evaluated against held-out
  observations and counterfactual tests.
- Social cognition models that distinguish observed behavior, inferred beliefs,
  and authenticated agent identity.
- Continual learning of model capabilities, adapters, or modular skills with
  retention, forgetting, interference, and rollback measurements.

### Intrinsic learning and self-formation

- Self-generated goals are currently candidates, not tasks dispatched to workers.
- Goal ranking needs task-value, information gain, expected learning progress,
  cost, risk, and repetition penalties validated on held-out objectives.
- Learning loops require independent evaluators, explicit baselines, and
  regression suites before model or skill updates can be promoted.
- The self-model requires calibration and adversarial testing against fabricated
  telemetry, evaluator collusion, data poisoning, and identity drift.

### Governance and deployment

- P.A.E.M. and P.U.C.M. are logical layers in one process, not cryptographically
  isolated security domains.
- Signed evaluator identities and signed human review are not yet a production
  deployment boundary.
- SQLite is a local single-node store; distributed operation needs transactional
  persistence, durable queues, leases, replay, and recovery.
- Any future tool or actuator layer must be isolated, least-privileged, reversible,
  and disabled by default.

## Consciousness experiment protocol

Each experiment must pre-register:

1. the target construct (access, self-representation, phenomenal consciousness,
   or another explicitly defined target);
2. the theory and indicator being tested;
3. the predicted internal mechanism and observable consequence;
4. a causal intervention or ablation, not only a verbal self-report;
5. positive and negative controls;
6. held-out replications and alternative explanations;
7. what result would count against the hypothesis;
8. limitations, including biological-to-artificial substrate transfer.

PECP must keep separate:
- task competence;
- metacognitive accuracy;
- global information availability;
- self-model continuity;
- goal-directed agency;
- phenomenal/subjective experience.

The first five can be operationally tested. They do not by themselves settle the sixth.

## Acceptance gates for future work

- No self-reported capability can update the self-model without a trusted evaluator
  attestation.
- Confidence claims are scored against recorded outcomes.
- Every context broadcast has a bounded budget and explicit provenance label.
- Every capability improvement is measured on held-out tasks and checked for
  retention and regression.
- Consciousness-related claims are theory-relative, falsifiable, independently
  reviewed, and never inferred from language alone.
- P.U.C.M. authority and mission invariants remain outside the authority of
  P.A.E.M., self-models, and self-generated goals.

## Further reading

- Laland & Seed (2021), [Understanding Human Cognitive Uniqueness](https://doi.org/10.1146/annurev-psych-062220-051256).
- Deci & Ryan (2008), [Self-determination theory](https://doi.org/10.1037/a0012801).
- [Adversarial testing of global neuronal workspace and integrated information theories of consciousness](https://www.nature.com/articles/s41586-025-08888-1), Nature (2025).
- [How metacognitive architectures remember their own thoughts: a systematic scoping review](https://link.springer.com/article/10.1007/s10462-026-11669-5), Artificial Intelligence Review (2026).
- [Calibration and transfer in indicator-based assessments of artificial consciousness](https://academic.oup.com/nc/article/2026/1/niag061/8827745), Neuroscience of Consciousness (2026).

This map is versioned and incomplete by design. No finite inventory can yet be
claimed as a complete account of human intelligence, biological life, or
consciousness.
