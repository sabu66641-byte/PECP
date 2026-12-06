# Continuous Operation

## Persistent process

On a host that can keep a process alive, install PECP and start:

```bash
python -m pip install -e ".[dev]"
python pecp_engine.py --continuous --interval 60
```

The process runs one bounded PECP cycle, waits, and resumes. It handles SIGINT/SIGTERM and uses bounded exponential backoff for transient storage or timeout errors. Journal-integrity failures are fatal and fail closed.

Use a process supervisor (for example, systemd) with a restart policy so an operating-system restart or process crash does not permanently stop the worker. A systemd unit template is provided in `deploy/pecp.service`; update its user, working directory, and virtual-environment path before enabling it.

## Durable state

- Keep `data/pecp_memory.jsonl` on durable storage.
- Back it up regularly and verify it with `python memory_kernel.py verify`.
- Do not run multiple writers against the same JSONL file. This reference kernel is single-writer.
- Never delete or edit journal lines manually. Hash-chain verification must pass before resuming.

## GitHub Actions fallback

The scheduled workflow runs a bounded single cycle and commits journal changes. It can be delayed, skipped, or limited by hosted-runner quotas. It is a periodic fallback and **not** a 24/7 worker.

## Federated public observation sources

PECP includes an opt-in, read-only metadata federation for four official public APIs:

- **OpenAlex** — scholarly works and linked research metadata (CC0 data).
- **Crossref** — publication and DOI metadata.
- **arXiv** — preprint metadata; this adapter stores titles, authors, dates, and canonical links only.
- **GitHub REST Search** — public repository metadata, not private repository content or code execution.

No network request occurs on import or when a runtime is constructed. An operator explicitly
registers the federation or invokes a one-shot query:

```python
from pecp import PECPRuntime

runtime = PECPRuntime("data/pecp_memory.jsonl")
print(runtime.public_research_sources())  # catalog only; no network request

# Register for uncertainty-agenda-driven passive observation.
runtime.register_public_research_sources(
    providers=("openalex", "crossref", "arxiv", "github"),
    per_provider=5,
)
report = runtime.run_once(max_observations=2)

# Or explicitly collect one query now.
result = runtime.observe_public_research("continual learning", per_provider=5)
print(result["provider_count"], result["result_count"])
```

For direct CLI use, pass one or more explicit queries:

```bash
python pecp_engine.py --once \
  --research-query "continual learning" \
  --research-query "causal inference" \
  --research-providers openalex,crossref,arxiv,github
```

The GitHub Actions workflow also accepts an optional `research_query` input on
manual dispatch. Scheduled runs remain network-free unless a query is explicitly
provided; this avoids silently consuming public API quotas or collecting a topic
the operator did not choose.

The adapter makes serial, bounded requests, caps response bytes and result counts, applies
provider-specific pacing (including a 3.1-second arXiv interval and a conservative
GitHub Search interval), honors Retry-After / rate-limit reset headers, and applies
exponential cooldown after failures. A provider failure does not invalidate successful
results from other providers. If every provider is unavailable, PECP records no learning
episode. A successful empty search is recorded as an observed zero-result outcome.

Only compact public metadata is retained; no full text, credentials, account login,
private data, or generated code is fetched or executed. External titles and descriptions
remain untrusted input. A successful API response proves only that the source returned
metadata, not that its claims are true. Cross-source agreement is not a substitute for
independent review, provenance checks, or formal verification. Providers are independent
sources of observations, not ground-truth oracles.

The source federation does not scrape private or access-controlled search products.
Google, Microsoft, OpenAI, and other vendors' proprietary services may require separate
official APIs, credentials, and terms; they are not silently bypassed. Add such a source
only through a separately reviewed adapter with documented licensing, quotas, and
authentication. NVIDIA's published RSS service, for example, is restricted to
non-commercial information use and is therefore not included in PECP's default source set.

## Fresh external information

PECP can incrementally update what it has observed; it cannot know events that no observation source has delivered. An authorized adapter should call `PECPRuntime.record_experience(...)` with a task family, context, action, outcome, and traceable source references. The raw episode remains untrusted. A fact candidate still needs two traceable sources and independent reviewer attestation. Freshness TTLs are opt-in per fact, not guessed automatically. The current `PECP_TRUSTED_REVIEWERS` environment allowlist is a local authorization gate, not cryptographic identity verification.

## Operational limitation

An indefinitely running process is not the same as guaranteed forever availability. Hardware, storage, host policy, power, network, maintenance, and backups remain external dependencies. This setup removes repeated model retraining for memory refresh; it does not provide infinite compute, storage, or autonomous intelligence.


## Experience-to-skill learning

When new episodes are recorded, the runtime evaluates task families with enough scored examples. The learner uses a chronological 70/30 training/holdout split, mines stable categorical feature/action rules from training successes, and evaluates the resulting policy against environment-supplied `expected_action` labels on the later holdout. The expected action and its traceable provenance reference are never used for rule construction.

A policy is journaled only when it beats a frozen majority-action baseline by at least 10 percentage points, reaches at least 70% holdout accuracy, and has a nonzero learned-rule coverage. Otherwise PECP reports insufficient, unverifiable, or unimproved status and abstains. Previously learned policies are monitored on newer holdouts and suspended if performance regresses. Policies are advisory; the runtime does not execute them. Query them with:

```python
from pecp.runtime import PECPRuntime

runtime = PECPRuntime("data/pecp_memory.jsonl")
recommendation = runtime.recommend_action(
    "route_planning",
    {"surface": "wet", "load": "heavy"},
)
print(recommendation)
```

The environment adapter must record trustworthy task outcomes and, for held-out evaluation, the expected action plus a traceable reference to its ground-truth source. Without that ground truth, PECP cannot honestly claim improved task performance. This learner generalizes across unseen instances within a previously evaluated task family; it does not claim zero-shot transfer to arbitrary new domains.


## Incremental learning without periodic retraining

The primary runtime path is event-sourced and incremental. When an authorized adapter
records an episode with a measured boolean outcome, PECP first asks its current model
for an outcome probability (when enough prior observations exist), appends the new
episode, and updates only the affected task/action/context sufficient statistics.
The next prediction uses those updated statistics immediately. The append-only journal
is the source of truth, so the in-memory model can be reconstructed after a restart
without collecting a new training corpus or retraining model weights.

The native learner includes:

- Beta-Binomial-smoothed outcome probabilities for observed action/context pairs.
- Wilson uncertainty intervals and comparative abstention when evidence is weak.
- Brier scoring for probability forecasts.
- Drift signals that cause action recommendations to abstain pending investigation.
- A bounded agenda for under-sampled context/action pairs.
- Self-generated observational hypotheses with alternatives and preregistered
  falsification guidance. They remain hypotheses and never become trusted facts
  or executable policies merely because PECP generated them.

This is a bounded statistical adaptation mechanism: context/action Beta-Binomial
sufficient statistics are combined with a sparse FTRL-Proximal online logistic
predictor. Each scored episode updates the affected statistics and performs one
prequential gradient step; this is not a claim of unrestricted reinforcement
learning, causal discovery, or arbitrary skill transfer. The forecasts are
observational; action selection bias and confounding can affect them. Per-method
Brier scores expose forecast quality rather than assuming the newest predictor
is best. The environment adapter must supply genuine outcomes and traceable
observation refs. The learner cannot discover changes for which no source provides
observations.

The former chronological holdout skill miner is now an explicit secondary audit
through PECPRuntime.validate_batch_skills(), not a required step in each continuity
cycle. This keeps full-history batch fitting out of the ordinary online update path.


## Active observation adapters

PECP can turn its bounded uncertainty agenda into real, measured experiences through
operator-registered observation adapters. An adapter must declare its ID and the
task families it supports, then implement a synchronous `observe(request)` method.
Registration is explicit dependency injection; PECP does not dynamically load
adapters, generate adapter code, or grant them permission to execute proposed actions.

The runtime requests a sample for a specific task family, context condition, and
action that needs measurement. The adapter returns the measured context/outcome,
a boolean success measurement, the exact requested action, and one or more
traceable source references. PECP validates the shape and provenance, rejects
duplicate references in the retained episode window, then records the observation
through the normal journal and updates its incremental learner immediately.

The normal continuous runner invokes this path only when at least one adapter has
been explicitly registered. No registered adapter means no external action or
network activity. Adapters are trusted operator-supplied code: their `observe`
method must be passive, bounded, and side-effect-free. The runtime does not
execute an action proposed by the learner. Persistence and journal-integrity
failures propagate rather than being disguised as adapter errors.

Example adapter:

```python
class LocalMetricsObserver:
    adapter_id = "local_metrics"
    task_families = {"service_health"}

    def observe(self, request):
        # Read pre-authorized, already collected metrics only.
        return {
            "action": request["action_to_measure"],
            "context": {"region": request["context_condition"]["region"]},
            "outcome": {"latency_ms": 125},
            "success": True,
            "source_refs": ["observation://metrics/sample-unique-id"],
        }

runtime.register_observation_adapter(LocalMetricsObserver())
runtime.run_once()
```

The sample reference must be unique per observation. This interface enables
self-directed evidence collection when a suitable adapter exists; it does not
create outside-world awareness in the absence of an observation source.
