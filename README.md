# PECP — Perpetual Emergence Control Protocol

**永久創発統制プロトコル**

PECP is the AI system itself: an integrated protocol that continuously generates questions and hypotheses, evaluates its own proposals, learns from outcomes, and updates its accumulated knowledge and capabilities within explicit constraints.

PECP was formed by integrating the principles of **P.A.E.M.** (perpetual emergence) and **P.U.C.M.** (perpetual governance). They describe the two mutually necessary principles that make PECP possible. They are not two standalone agents or nested submodules inside a larger PECP container. In operation, PECP itself keeps creating and governing its own development.

## Core objective

PECP aims to sustain model-independent development of knowledge, experience, and capabilities:

- Accumulate versioned knowledge with traceable provenance.
- Record episodes and outcomes so experience can inform later decisions.
- Develop and evaluate procedural skills rather than merely storing instructions.
- Generate hypotheses, predictions, and testable goals from observations.
- Evaluate proposed updates, preserve uncertainty, and prevent unsupported claims from becoming trusted knowledge.
- Learn from successes, failures, corrections, and regressions.
- Continue operating without requiring a hosted LLM API.

External language models may be optional tools in future integrations. They are not PECP's identity, source of authority, or runtime prerequisite. Model weights remain separate from the normal continuous knowledge-and-experience update cycle.

## Current implementation

The current branch introduces an API-independent, bounded internal reasoning cycle:

1. Observe the append-only memory journal and prior cycle outcomes.
2. Build a structured snapshot of knowledge categories and unresolved items.
3. Identify explicit capability gaps.
4. Generate a small number of distinct, falsifiable, reversible development goals.
5. Evaluate each candidate against PECP's deterministic governance rules.
6. Record the decisions and cycle outcome in the hash-chained journal.

This is an inspectable symbolic/state-gap reasoner, **not** a pretrained language model or general-purpose natural-language intelligence. It can generate and govern bounded development tasks, but it does not yet demonstrate broad reasoning, autonomous skill acquisition, causal understanding, or self-modifying production code.

## Architecture principles

- **Unified identity:** PECP itself is the AI system that performs emergence and governance.
- **Integrated origin:** P.A.E.M. and P.U.C.M. are the foundational principles integrated to form PECP, not parent/child runtime modules.
- **Continuous development:** knowledge, experience, and skills must be separately represented and evaluated.
- **Independent checks:** generating a proposal does not make it true or trusted.
- **Bounded self-change:** executable code, credentials, trust roots, and core governance constraints are not writable by the internal reasoner.
- **Evidence over self-report:** confidence statements and self-descriptions are not evidence of correctness or consciousness.
- **Honest capability reporting:** queued goals are not completed learning; every capability requires measurable tests.

See [Architecture](docs/architecture.md) and [Chaos–Cosmos research](docs/chaos-cosmos.md).

## Run locally

```bash
python -m pip install -e ".[dev]"
pytest
python pecp_engine.py --once
```

No API key or external model endpoint is required for the internal cycle.

## Status

The repository is an early reference implementation. It demonstrates a bounded internal goal-generation and governance loop over a persistent journal. It is not yet an autonomous general intelligence, and scheduled execution alone does not prove ongoing learning. Further work is required for robust semantic reasoning, episodic/causal models, tested procedural skill acquisition, and measured adaptation.

## License

No license has been selected. All rights reserved by default until the project owner chooses otherwise.
