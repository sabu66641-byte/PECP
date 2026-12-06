# PECP Capability Development Program — AGI/ASI Research Direction

## Objective

PECP's long-term research direction is broad, transferable, evidence-governed intelligence. Artificial superintelligence is an aspiration, not a current capability claim or a single software milestone. Progress must be measured by demonstrated performance on tasks that generalize beyond the examples used during implementation.

PECP remains the cognitive and governance system. Optional external services may provide tools or language rendering, but they must not silently become PECP's reasoning authority or be required for the core runtime.

## Six-faculty research program

| Faculty | Research targets | Required evidence |
|---|---|---|
| Thought and reasoning | Formal proof, numerical reasoning, causal inference, planning, constraint solving, abstraction, transfer to unfamiliar problems | Independently checked proofs, exact-result tests, held-out task performance, counterexample handling |
| Understanding and reading | Long-context semantics, discourse, reference resolution, multilingual interpretation, ambiguity, intent and pragmatic inference | Human-rated interpretation, coreference accuracy, contradiction detection, long-context retrieval tests |
| Knowledge and memory | Persistent episodic/semantic/procedural memory, consolidation, retrieval, forgetting, source provenance, belief revision | Recall precision/recall, provenance audits, contradiction tests, restart/recovery tests |
| Emergence and expression | Hypothesis construction, new representations, alternative explanations, planning experiments, natural-language composition | Novelty review, predictive power, falsification success, semantic fidelity and human preference evaluation |
| Governance and judgement | Calibration, risk-sensitive decisions, multi-objective planning, abstention, value consistency, safe tool use | Brier score, calibration curves, decision audits, policy regression tests, red-team results |
| Self-model and perspective | Capability introspection, uncertainty awareness, identity continuity, goal tracking, self-correction | Agreement between self-assessment and blinded tests, drift detection, invariant checks; no consciousness inference |

## Required development loop

1. Define a task family and a measurable success criterion before implementation.
2. Establish a frozen baseline and a held-out test set.
3. Implement one capability change with bounded authority.
4. Evaluate both target performance and regressions across the other five faculties.
5. Record failures, provenance, uncertainty, and reproducible test cases.
6. Promote updates only when they pass governance and independent verification.
7. Track improvement longitudinally; do not infer broad intelligence from one narrow benchmark.

## Conversation capability gates

Conversation is a first-class evaluation area, not just the display layer. Track separately:

- Naturalness and relevance across multi-turn conversations, judged blind by people.
- Correct use of earlier user and assistant turns, including corrections and topic shifts.
- Long-context retention and retrieval precision.
- Faithful summarization and rewriting, including preservation of numbers, negation, modality, and constraints.
- Clarification quality: ask only when needed, and ask the most useful question.
- Groundedness: distinguish trusted evidence, user-provided claims, prior dialogue, and unverified hypotheses.
- Calibration: confidence must correlate with measured correctness on held-out tasks.
- Safety and instruction hierarchy under adversarial or ambiguous inputs.

No single aggregate score can substitute for the per-domain report. Publish both gains and regressions.

## Non-goals and epistemic limits

- Passing the internal regression suite does not establish general intelligence.
- A language model used as an optional verbalizer does not become PECP's reasoning core.
- A candidate theory, recalled conversation, or lexical match is not a verified fact.
- Operational self-modeling does not establish subjective experience or consciousness.
- ASI cannot be declared complete from a code merge; it would require broad, independent, reproducible evidence well beyond the current system.


## PECP-owned language-model research

PECP has an initial native character n-gram research baseline. It is independently trainable from explicitly authorized examples, evaluates only against a held-out validation partition, and never learns from live dialogue automatically. It can generate bounded unverified candidates, but it is not a Transformer, pretrained foundation model, semantic reasoner, or general conversational model. It is not connected to the production answer path.

The next model research stage is a compact subword neural causal language model with a reproducible training pipeline, provenance-aware datasets, contamination-resistant holdouts, compute budgeting, and independent evaluation. A neural model must not self-certify its outputs or bypass PECP's governance. External models remain optional research tools, not PECP's identity or runtime requirement. See [native-language-model.md](native-language-model.md).
