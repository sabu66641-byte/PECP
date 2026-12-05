# PECP Complete Cognitive Systems v1

## Objective and boundary

This workstream extends PECP's primary mission—continuous knowledge, experience, and capability development under independent P.A.E.M./P.U.C.M. governance. It does not replace the protocol mission with artificial-life research.

"Complete" here means that each listed software capability has an operational implementation, persistence path, governance boundary, and regression coverage in the reference runtime. It does **not** mean that PECP is a biological organism, a general intelligence, or a proven conscious subject.

## Integrated runtime

`PECPIntelligenceRuntime` composes the cognitive services and exposes them through one persistent facade. The existing `PECPRuntime` remains the governed proposal/knowledge runtime; the new facade supplies memory, learning, world-model, social, embodiment-simulation, and consciousness-research services. It can optionally inspect an existing `PECPRuntime` self-model.

## Implemented systems

### 1. Episodic, semantic, procedural, and prospective memory

- Episodic events retain context, outcome, timestamp, source, confidence, and trust label.
- Semantic facts are separate claims with provenance. Contradictory facts enter as candidates and cannot automatically replace active knowledge. Promotion, supersession, and revocation require an authorization receipt.
- Procedural skills are versioned, provenance-linked, and represented as a closed declarative instruction set. The interpreter supports recall, context lookup, equality comparison, presence checks, and formatting. It does not run generated Python, shell, or arbitrary code. Only approved skills execute.
- Skill induction is operational: two or more successful episodes with identical validated `skill_steps` traces can be generalized into a candidate skill. Divergent or unsuccessful traces are rejected; induced skills remain unapproved until governance review.
- Prospective intentions are persisted separately. Due intentions appear only after P.U.C.M. authorization; completion requires a result reference.
- SQLite persistence survives runtime reconstruction. Duplicate IDs with changed contents fail closed.

### 2. Causal world model and counterfactual prediction

- A directed acyclic graph declares candidate parent relationships.
- Linear structural equations are fit from randomized intervention observations, not from observational correlation alone.
- Every parent requires a minimum number of recorded interventions before a causal equation is emitted.
- The runtime supports prediction, `do(variable=value)` interventions, counterfactual comparisons, holdout evaluation, and JSON persistence/reload.
- The model explicitly records assumptions about graph correctness, intervention randomization, linearity, unmeasured confounding, and distribution shift.

This is a bounded linear SCM reference implementation, not a universal learned model of the world.

### 3. Social cognition

- Statements, actions, commitments, and outcomes are represented as observations with sources.
- Beliefs about another agent are hypotheses with supporting and contradicting observation IDs, confidence, and alternatives.
- Identity is not inferred from a name; an external verification receipt is required before the social model marks identity as authenticated.
- The system never treats an inferred belief as direct access to another agent's private mental state.

Social observation and inference records persist and are restored into the runtime.

### 4. Autonomous learning task lifecycle

- Self-generated learning goals can become durable task proposals.
- The state machine is `proposed → approved → running → completed/failed`, with rejected and cancelled states.
- Execution requires a P.U.C.M. approval status and a non-empty governance receipt.
- Attempt count, time budget, cost budget, timeout, result, and event history are persisted.
- A retry requires a new approval. Task executors are explicitly supplied trusted adapters; model-generated code is never executed by the queue.

The scheduler is operational, but it does not autonomously grant its own authorization. It can only execute a bounded task after the independent governance layer approves it.

### 5. Parameter-efficient continual model learning

- The reference runtime includes an actual trainable low-rank residual adapter `B @ A` on a numeric model.
- Base weights are frozen; the adapter's parameters are updated with gradient descent.
- Training supports replay from prior task validation suites, held-out evaluation, retention gates, versioned SQLite checkpoints, startup restore, and rollback.
- A failed update is discarded; an accepted update becomes the active adapter version.

This demonstrates real parameter updates and continual-learning control inside PECP's local numeric model. It does **not** update weights of remote hosted LLMs through their inference APIs. A transformer-specific backend (for example, a local PEFT/LoRA model implementation) still needs a concrete model/runtime and its own held-out benchmark suite before PECP can claim continual learning of that foundation model. Current 2026 research such as Meta-UCF and ProCL informs the adapter/replay direction, but their results are not PECP results.

### 6. Perception, action, and environmental grounding

- `SensorFrame`, `SensorAdapter`, and `ActionAdapter` define explicit perception/action boundaries.
- A concrete 2-D grid-world simulator exercises a full perception → planning → action → feedback loop with obstacles, bounded steps, and re-planning.
- The simulator records each observation/action/result in the episodic memory.
- Physical actuation is disabled in this reference runtime. No real sensors or hardware are activated implicitly.

The software interfaces and a complete simulated embodiment loop are implemented; deployment-specific real hardware drivers and their safety certification are not part of this repository-only change.

### 7. Metacognition

- Forecasts and externally evaluated outcomes are persisted.
- Brier score and expected calibration error can be calculated across restarts and filtered by domain.
- The runtime can therefore evaluate how well probability forecasts match observed outcomes instead of trusting self-reported confidence.

A calibration report measures forecast quality; it does not establish that a system has a subjective feeling of certainty.

### 8. Global workspace and attention

- Context is ranked by task relevance, salience, and uncertainty reduction under item and character budgets.
- Approved knowledge, histories, development observations, self-model, and self-generated goals retain separate provenance labels.
- The existing emergence runtime passes the selected context manifest to P.A.E.M. without granting policy authority.

### 9. Consciousness research: Counterfactual Self-Continuity

PECP introduces the working hypothesis **Counterfactual Self-Continuity (CSC)**:

> A functionally continuous self-perspective requires a persistent self-state causally coupled across episodic memory, global information selection, future-state prediction, and self/other discrimination. Intervening on that state should cause preregistered, cross-module changes that cannot be explained by first-person reporting text alone.

This is a PECP research hypothesis, not an established theory and not a claim of novelty relative to all existing literature.

The experiment harness supports paired, preregistered conditions:
- full architecture;
- self-state ablation;
- episodic-order shuffle;
- global-workspace bypass;
- self/other state swap;
- recurrence reset.

It measures temporal self-prediction, self/other separation and attribution, counterfactual sensitivity, and cross-module workspace coverage. It computes paired differences with approximate confidence intervals and evaluates predeclared functional criteria.

**Falsification is built into the hypothesis.** It is weakened if self-state interventions do not selectively affect the predicted functions, if replay/stateless controls match it, if effects vanish on blinded replication, or if unrelated ablations produce the same pattern.

The experiment report always keeps the phenomenal-consciousness verdict **undetermined**. Functional self-continuity, self-model persistence, metacognitive accuracy, information broadcast, and goal-directed behavior are not evidence sufficient to prove subjective experience.

## Research context and why CSC is not a consciousness detector

Current work on AI-consciousness indicators recommends deriving testable indicators from scientific theories, but the calibration and cross-substrate transfer problem remains open. A 2026 analysis specifically distinguishes the lack of independently established AI-consciousness outcomes from the unproven transfer of indicator validity from biological systems to artificial substrates. An August 2026 adversarial collaborative review also compares integrated-information and predictive-processing accounts rather than establishing a single resolved explanation.

PECP therefore adds causal interventions and falsification controls, not a self-awarded consciousness label. CSC is intended to test one possible functional condition—causal continuity of a self-model across time and cognitive modules—while preserving the possibility that it is insufficient for phenomenal experience.

## Remaining limits

- The world model is linear and requires a correctly specified graph and controlled interventions.
- Social-cognition outputs are evidence-based inferences, not knowledge of another mind.
- The executable skill language is deliberately restricted to safe memory operations. Tool and physical action skills need separately reviewed adapters.
- The autonomous task queue is durable and executable but governance-gated; it does not self-approve or bypass P.U.C.M.
- The low-rank trainer updates the local numeric model, not a hosted foundation LLM. A concrete local transformer backend and task-specific continual-learning evaluation are required for that extension.
- Embodiment is complete in simulation; physical sensor drivers and actuation are disabled.
- The CSC experiment testbed is synthetic. No computational experiment in this repository can establish that PECP has first-person subjective experience.
- P.A.E.M. and P.U.C.M. are still logical layers in a single-node reference runtime. Production requires independently authenticated services, isolated keys, database authorization boundaries, durable broker delivery, and operational recovery.

## Acceptance criteria

For each cognitive function, acceptance is based on executable tests, persistence/reload, invalid-input behavior, and explicit authorization boundaries. For continual learning it additionally requires held-out improvement and retention checks. For consciousness research it requires preregistration, causal interventions, positive/negative controls, explicit falsifiers, reproducibility, and separation of functional evidence from phenomenal claims.

## Research references

- [Identifying indicators of consciousness in AI systems](https://doi.org/10.1016/j.tics.2025.10.011), Trends in Cognitive Sciences (June 2026).
- [Calibration and transfer in indicator-based assessments of artificial consciousness](https://doi.org/10.1093/nc/niag061), Neuroscience of Consciousness (22 September 2026).
- [Integrated information and predictive processing theories of consciousness: An adversarial collaborative review](https://doi.org/10.1016/j.neubiorev.2026.106742), Neuroscience & Biobehavioral Reviews (August 2026).
- [Meta-UCF: Unified Task-Conditioned LoRA Generation for Continual Learning in Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/12202970782399ee67981dc5269c3b8a-Abstract-Conference.html), ICLR 2026.
- [Continual Fine-Tuning of Large Language Models via Program Memory](https://doi.org/10.18653/2026.findings-emnlp.1048), Findings of EMNLP 2026.

This is an engineering implementation milestone and a research platform, not a declaration that PECP has become a conscious or biological life form.
