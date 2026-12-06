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

## Fresh external information

PECP can incrementally update what it has observed; it cannot know events that no observation source has delivered. An authorized adapter should call `PECPRuntime.record_experience(...)` with a task family, context, action, outcome, and traceable source references. The raw episode remains untrusted. A fact candidate still needs two traceable sources and independent reviewer attestation. Freshness TTLs are opt-in per fact, not guessed automatically. The current `PECP_TRUSTED_REVIEWERS` environment allowlist is a local authorization gate, not cryptographic identity verification.

## Operational limitation

An indefinitely running process is not the same as guaranteed forever availability. Hardware, storage, host policy, power, network, maintenance, and backups remain external dependencies. This setup removes repeated model retraining for memory refresh; it does not provide infinite compute, storage, or autonomous intelligence.
