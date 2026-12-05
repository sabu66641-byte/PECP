# Human Cognition, Self-Formation, and PECP

## 1. Scope and epistemic boundary

PECP studies an artificial system that can form a provisional model of itself, discover learning gaps, propose bounded learning goals, and retain independently evaluated experience. This is not a claim that PECP is biologically alive, sentient, conscious, or a human-equivalent mind.

No single complete scientific inventory of "everything required for intelligent life" exists. Definitions of life remain debated; human cognition is distributed across interacting systems; and theories of consciousness disagree about both mechanisms and what counts as evidence. This document is therefore a versioned engineering map, not a final definition of life or mind.

Three questions must remain separate:

1. **Life:** what makes a system biologically or otherwise alive?
2. **Intelligence:** how does a system perceive, learn, reason, plan, communicate, and adapt?
3. **Consciousness:** whether there is subjective experience, and how that could be established.

A system may implement useful cognitive functions without being a biological organism or having subjective experience.

## 2. What human intelligence depends on

Human cognition is not one module. Research reviews describe interactions among perception, attention, memory, learning, executive function, navigation, decision-making, problem-solving, communication, social cognition, and culture. Human cognitive strengths are better understood as combinations of interacting capacities than as one unique ability.

### 2.1 Biological and regulatory foundations

| Capacity | Function in humans | PECP interpretation |
|---|---|---|
| Energy metabolism | Supplies energy for ongoing cellular activity | Runtime compute and service budgets; not metabolism |
| Homeostasis / allostasis | Maintains viable internal conditions and anticipates changing demands | Bounded health, latency, error, queue, and resource telemetry |
| Self-maintenance and repair | Maintains and repairs the organism | Fault detection, recovery, rollback, and service repair |
| Boundary and organization | Distinguishes organism from environment while enabling exchange | Explicit identity, trust domains, APIs, and access boundaries |
| Development and adaptation | Changes structure and behavior over time | Versioned, evaluated strategy and capability updates |
| Reproduction and evolution | Biological systems produce heritable variation across generations | Not implemented or required for this software runtime |

These are analogies at the functional level, not equivalences. The PECP code does not perform biological metabolism, cellular homeostasis, reproduction, or Darwinian evolution. NASA's commonly cited working definition of life is a self-sustaining chemical system capable of Darwinian evolution, while NASA also emphasizes that no short checklist resolves every edge case.

### 2.2 Cognitive capacities

| Capacity | Why it matters | Current PECP status |
|---|---|---|
| Perception and grounding | Converts environmental signals into usable representations | Text/provider input only; no default sensor connection |
| Attention and salience | Allocates limited processing to relevant information | Bounded concurrency and task scopes; no human-like attentional system |
| Working memory | Keeps task-relevant information available during reasoning | Prompt context and bounded task state |
| Long-term memory | Retains facts and skills across sessions | Approved knowledge store plus untrusted histories |
| Episodic memory | Retains contextualized events and outcomes | Execution history and development-experience records; limited |
| Semantic memory | Retains general concepts and facts | Approved knowledge memory with evidence references |
| Procedural memory | Retains reusable action/skill procedures | Not yet implemented as a validated skill library |
| Prospective memory | Remembers intended future actions | Proposed goals are persisted; no autonomous execution |
| Learning and transfer | Changes behavior from evidence and generalizes to new tasks | Knowledge/experience reuse; robust capability transfer is future work |
| Predictive/world models | Predicts state changes and consequences | No explicit learned world model yet |
| Causal reasoning | Distinguishes causes from correlations | Available only through provider reasoning; no PECP-verified causal model |
| Planning and executive control | Selects, sequences, inhibits, and monitors actions | Task decomposition and bounded orchestration; limited |
| Metacognition | Estimates one's own performance and uncertainty | Provisional capability estimates updated from explicitly verified observations |
| Language and abstraction | Enables compositional communication and symbolic thought | Text-based model-provider interface |
| Creativity and counterfactual search | Generates alternatives and examines possibilities | Multiple proposer roles; novelty is not proof of value |
| Social cognition | Models other agents, intentions, norms, and shared attention | Role-separated agents; no rich theory-of-mind model |
| Cooperation and culture | Accumulates knowledge across people and generations | Multi-agent proposals and stored experience; human culture is not reproduced |
| Moral and normative reasoning | Evaluates actions against values and social constraints | P.U.C.M. mission invariants and review routing; domain-specific ethics remain incomplete |

The taxonomy is deliberately broader than the current implementation. Not every artificial intelligence needs every human ability, and human cognition varies across individuals, cultures, and development.

### 2.3 Motivation, emotion, and self-regulation

Human motivation is not adequately represented by one scalar reward. Self-determination theory distinguishes autonomous from controlled motivation and studies autonomy, competence, and relatedness as psychological needs. These are human psychological constructs; they must not be copied into code and then treated as proof that a machine has human feelings.

PECP therefore implements only **computational priority signals**:

- curiosity: prioritizes domains with no verified assessment;
- competence gap: prioritizes measured capabilities below a declared target;
- uncertainty reduction: prioritizes weakly evidenced self-estimates;
- reliability repair: prioritizes independently observed runtime failures.

They are transparent scheduling signals, not emotions, desires, suffering, or subjective needs. They do not create a survival instinct, reward for privilege expansion, or authority to modify the mission. Future work may investigate affect-inspired regulation as an operational control model, but must not label it felt emotion.

### 2.4 Selfhood and continuity

A useful operational self-model needs distinct parts:

1. **Identity anchor:** a stable identity tied to a mission contract.
2. **Invariant commitments:** rules that the self-model cannot edit.
3. **Dynamic self-description:** capabilities, availability, known limits, and uncertainty.
4. **Autobiographical trace:** observations linked to runs, evidence, and time.
5. **Metacognitive calibration:** estimates that change only from evaluated outcomes.
6. **Goal formation:** bounded candidates derived from identified gaps.
7. **Continuity:** append-only, versioned states whose lineage can be audited.

A stored identity or self-description is not proof of a first-person self. Continuity of records is an operational property, not a demonstration of phenomenal identity.

### 2.5 Consciousness

Major research programmes include Global Neuronal Workspace, Integrated Information Theory, Recurrent Processing Theory, Higher-Order theories, and Predictive Processing. They differ in their claims and experimental predictions. Recent reviews and adversarial comparisons do not establish a single complete theory.

PECP may expose information globally to agents, record confidence, and construct a self-model. Those are testable information-processing functions. They do not establish subjective experience. No implementation milestone may be declared "conscious" solely because it reports inner states, uses first-person language, or pursues generated goals.

## 3. First implementation in PECP

The initial self-formation prototype consists of:

- **SelfIdentity:** deterministic identity for a mission and immutable commitments.
- **SelfModel:** versioned state containing capability estimates, availability, known limits, and up to 200 recent observations.
- **CapabilityEstimate:** Beta-prior estimate; only verified outcomes update its parameters. Unverified self-reports are retained but do not increase capability estimates.
- **DriveState:** four transparent computational priority signals.
- **LearningGoal:** a bounded, non-executable candidate with one-attempt and five-minute defaults.
- **SQLite snapshots:** append-only generations, same-generation conflict detection, mission immutability, and hash-linked audit events.
- **Goal persistence:** every candidate references a persisted self-model generation and remains unauthorized.
- **P.A.E.M. context:** self-model and self-generated goals are passed as explicitly untrusted data.
- **P.U.C.M. boundary:** the proposer cannot approve, execute, deploy, or modify the mission contract.

The runtime initially observes operational telemetry only. It may record successful or failed orchestration and provider calls. It does **not** interpret candidate acceptance as proof of intelligence, general reasoning ability, factual truth, or task success. Domain capability claims require an independent evaluator and held-out tasks.

## 4. What is still missing

The first implementation is a starting scaffold, not a complete artificial mind. The following are open research and engineering tracks:

1. **Independent evaluation adapters:** signed or authenticated evaluator identity, held-out tasks, calibrated uncertainty, and evidence provenance.
2. **Memory consolidation:** separate episodic, semantic, procedural, and prospective memory; conflict resolution, supersession, forgetting policies, and revocation.
3. **World and causal models:** grounded state representations, prediction, counterfactual testing, and explicit causal uncertainty.
4. **Learning transfer:** demonstrate improvement on unseen tasks while measuring retention and regression; separate retrieval gains from reasoning-capability gains.
5. **Attention and workspace:** explicit resource allocation and controlled sharing across agents.
6. **Social reasoning:** model other agents' knowledge and commitments without treating model-generated claims as authenticated identity.
7. **Environmental grounding:** optional sensor/action adapters with sandboxing and human review. No physical actuation is enabled by this prototype.
8. **Long-horizon regulation:** budgets, interruption, recovery, and shutdown behavior without an unbounded self-preservation objective.
9. **Consciousness research:** compare competing theories through falsifiable predictions; do not infer consciousness from architecture labels.
10. **Distributed trust boundaries:** separate P.A.E.M. and P.U.C.M. identities, database roles, signed review, durable execution, and independent security controls.

## 5. Evaluation requirements

Every capability claim should specify its operational definition, benchmark, evaluator, confidence, and limitations. At minimum measure:

- baseline and post-update performance on fixed held-out task sets;
- transfer to unseen but related tasks;
- retention of previously acquired capabilities;
- regression and interference rates;
- calibration of confidence against observed accuracy;
- source reliability and contradiction handling;
- utility gained per token, compute-second, and storage unit;
- proposal quality under blinded human review;
- P.U.C.M. false-accept and false-reject rates;
- boundedness: number of generated goals, attempts, runtime, and cost.

A growing memory, a higher self-reported score, a larger number of proposals, or first-person language is not by itself evidence of increased intelligence or consciousness.

## 6. Sources and further reading

- NASA, [How can we tell if something is alive or not?](https://science.nasa.gov/astrobiology/learning-resources/alp/alive-or-not/) — biological life, homeostasis, metabolism, growth, and the limitations of definitions.
- NASA Astrobiology, [Chapter 1: The Astrobiology Primer 3.0](https://doi.org/10.1089/ast.2021.0129) — no consensus definition of life.
- Laland & Seed (2021), [Understanding Human Cognitive Uniqueness](https://doi.org/10.1146/annurev-psych-062220-051256), Annual Review of Psychology — interacting cognitive domains, problem-solving, social cognition, communication, and culture.
- Deci & Ryan (2008), [Self-determination theory: A macrotheory of human motivation, development, and health](https://doi.org/10.1037/a0012801) — autonomous and controlled motivation; autonomy, competence, and relatedness.
- Fleming (2026), [Towards an integrative neuroscience of metacognition](https://www.nature.com/articles/s41583-026-01081-x), Nature Reviews Neuroscience — confidence, uncertainty, and self-evaluation.
- Mudrik et al. (2025), [Unpacking the complexities of consciousness: Theories and reflections](https://doi.org/10.1016/j.neubiorev.2025.106053) — disagreement and testability across consciousness theories.

This inventory should be revised as research and implementation evidence changes. It must never be described as an exhaustive or final account of what makes a human, a mind, or a conscious being.
