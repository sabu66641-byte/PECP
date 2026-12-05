# PECP — Perpetual Emergent Control Protocol

**永久創発統制プロトコル**

PECP is an independent research and engineering project for systems that continuously acquire, evaluate, organize, and apply knowledge while keeping adaptation subordinate to explicit, independently enforced governance.

Its first objective is to move beyond the operational pattern of:

`expensive training → release → stale knowledge → expensive retraining`

PECP begins with a safer and more practical distinction:

- **Knowledge can update continuously** through versioned evidence, retrieval, and controlled memory promotion.
- **Behavior can adapt within bounds** through reviewed configuration, policies, and task-level strategies.
- **Model weights do not silently rewrite themselves.** Weight updates, if introduced later, require a separate experimental pipeline, reproducible evaluation, approval, and rollback.

This is a foundation, not a claim that PECP already provides autonomous general intelligence or guaranteed correctness.

## Core architecture

- **PECP Core:** immutable mission and policy contracts.
- **P.A.E.M. — Perpetual Autonomous Evolution Matrix:** proposes learning, exploration, and improvement candidates.
- **P.U.C.M. — Perpetual Unified Control Matrix:** independently evaluates, authorizes, monitors, and can roll back changes.
- **Knowledge Plane:** versioned evidence and retrieval, independent of model-weight retraining.
- **Adaptation Plane:** bounded changes to task strategies and configuration.
- **Verification Plane:** tests, provenance, shadow evaluation, canary rollout, and rollback.

## Chaos–Cosmos research

PECP does not assume a universal fixed “golden ratio.” It will experimentally search for a context-dependent operating region balancing exploration and governance. Safety constraints are hard constraints, not a tunable price to trade away for performance.

See [Architecture](docs/architecture.md) and [Chaos–Cosmos research](docs/chaos-cosmos.md).

## Status

**Stage 0 — foundational specification and reference implementation.**

The current implementation is a small Python reference scaffold. It does not train or modify an LLM. It demonstrates append-only candidate knowledge, explicit provenance, and policy-gated promotion.

## Development principles

1. Preserve the mission independently of the evolving components.
2. Separate proposing a change from authorizing and applying it.
3. Treat uncertainty as a reason to defer, not to guess.
4. Make changes traceable, testable, and reversible.
5. Prefer continuous knowledge refresh over unnecessary full model retraining.
6. Never describe an untested change as safe or complete.

## Local checks

```bash
python -m pip install -e ".[dev]"
pytest
```

## License

No license has been selected yet. All rights reserved by default until the project owner chooses otherwise.
