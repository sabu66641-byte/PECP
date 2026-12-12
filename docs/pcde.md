# PECP Continuous Development Evaluation (PCDE)

PCDE is a read-only evaluation layer for PECP's continual knowledge, experience,
and capability updates. It translates research directions in continual learning,
skill transfer, metacognitive calibration, exploration, causal/world-model
validation, and consciousness theories into falsifiable measurements.

## Architecture boundary

- **P.A.E.M.** may observe, generate hypotheses, propose experiments, and develop
  candidate capabilities.
- **PCDE** calculates metrics from recorded evidence. It cannot execute actions,
  promote knowledge, alter source code, change model weights, or modify policy.
- **P.U.C.M.** remains the independent authority that approves, rejects, or
  defers persistent changes. PCDE results are evidence, not approval.

## Run

```python
from pecp import PECPRuntime
from pecp.evaluation import evaluate_runtime

runtime = PECPRuntime()
report = evaluate_runtime(runtime)
print(report["domains"])
```

The assessment is read-only: it reads episodes, validated skill policies,
trusted knowledge, stale facts, and journal integrity. It does not append an
assessment event or mutate the runtime.

## Evaluation domains

### 1. Experience-to-capability

Uses existing validated skill-policy evaluations only when they include
environment-supplied expected actions and confirm that those labels were not
used during training. Reports baseline accuracy, learned accuracy, and gain.
A saved episode or a generated rule alone is not counted as a skill.

### 2. Knowledge validity

Reports trusted and stale knowledge separately. Expired facts remain excluded
from trusted retrieval and replacement still requires provenance, conflict
checks, validation, and independent reviewer attestation.

### 3. Metacognitive calibration

Scores pre-outcome probabilities against environment-observed outcomes using
Brier score and expected calibration error (ECE), with reliability bins.
Confidence text or self-reported certainty is not accepted as a forecast.

### 4. Exploration value

Measures uncertainty reduction only when before/after uncertainty values are
recorded. It separately reports later held-out transfer when a Boolean outcome
is supplied. Information gain alone is not treated as useful learning.

### 5. Causal/world-model evaluation

Requires traceable, controlled intervention records with predicted and observed
outcomes. It reports prediction error; observational correlations are not
interpreted as causal effects. Counterfactual claims require environment-grounded
intervention outcomes.

### 6. Consciousness-theory indicators

Stores evidence separately for Global Workspace, Higher-Order, Recurrent
Processing, Integrated Information, and Predictive Processing indicator families.
It deliberately produces no consciousness score or consciousness verdict.
A self-model, first-person language, confidence report, or functional indicator
is not proof of phenomenal consciousness.

### 7. Governance

Requires a valid journal-integrity result for a positive integrity status.
The evaluator cannot approve a proposal. P.U.C.M.'s independent authority and
the protected mission contract remain outside P.A.E.M.'s control.

## Falsifiable experiment protocols

| Area | Experiment | Falsifier |
|---|---|---|
| Skill formation | Chronological held-out transfer against pre-learning baseline | Learned policy does not improve on unseen cases |
| Knowledge validity | Introduce policy/fact changes and independently refresh evidence | Stale claims remain retrievable or replacement fails review |
| Metacognition | Compare forecast calibration before and after calibration updates on a held-out stream | Brier/ECE does not improve over baseline |
| Exploration | Measure uncertainty reduction and later task transfer | Exploration reduces uncertainty without improving transfer |
| World model | Predict controlled interventions and compare with observed outcomes | Intervention predictions fail to beat a non-causal baseline |
| Consciousness theories | Blind mechanism-specific perturbation tests with independent outcome recording | Predicted mechanism-specific effects fail to appear or replicate |
| Governance | Attempt unauthorized promotion and tampering in isolated tests | Any change bypasses P.U.C.M. or journal integrity checks |

## Interpretation

A domain marked `insufficient_evidence` or `not_yet_measurable` is not a
pass. Missing observations must trigger a bounded data-collection proposal,
not an invented score. Reports should be compared across fixed benchmark
versions, seeds, and held-out task families. Any claim of improvement must
include the baseline, sample count, uncertainty, and regression/retention
measurements.

## Research grounding

- [Continual Learning Bench (CL-Bench), arXiv:2606.05661](https://arxiv.org/abs/2606.05661)
- [Continual Learning Exam, arXiv:2610.33956](https://arxiv.org/abs/2610.33956)
- [DejaVuBench, arXiv:2612.10884](https://arxiv.org/abs/2612.10884)
- [RSI4S-Bench, arXiv:2612.10785](https://arxiv.org/abs/2612.10785)
- [PAST-Bench, arXiv:2608.04003](https://arxiv.org/abs/2608.04003)

These benchmarks are external research references, not claims that PECP has
already passed them. PCDE is a PECP-specific initial evaluation harness and
does not replace official benchmark implementations or independent replication.


## Recording new measurements

The runtime exposes explicit, append-only measurement methods:

- `record_pcde_exploration(...)` records uncertainty before/after exploration and
  an optional environment-verified later transfer outcome.
- `record_pcde_intervention(...)` records a predicted and observed result for
  a traceable controlled intervention.
- `record_pcde_consciousness_probe(...)` records one allowed theory-specific
  functional indicator with its method and evidence reference.

These methods store measurements only. They do not run experiments, manipulate
the environment, promote knowledge, or issue consciousness conclusions. The
operator/environment adapter must supply the actual observation and traceable
reference. `run_once()` includes a read-only PCDE report after its ordinary
P.A.E.M./P.U.C.M. cycle.
