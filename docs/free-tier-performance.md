# Render Free resource profile

PECP's Render Free web service is constrained to 0.1 CPU and 512 MB RAM. This profile prioritizes predictable memory use and bounded CPU scheduling over throughput.

## Runtime controls

- Native math-library worker pools are limited to one thread before optional ML imports.
- The HTTP server is single-threaded. This matches the runtime's existing serialized journal/cognition path and prevents unbounded per-request thread growth on a single small instance.
- The native character model caches context distributions in a small LRU. Its effective cache is capped at 96 contexts and 8,192 vocabulary entries; training invalidates the cache so predictions never reuse stale probabilities.
- Top-k character selection uses a bounded heap rather than sorting the entire vocabulary.
- The optional Transformer defaults to width 64, one layer, two attention heads, and a 64-token context. Training defaults to batch size 2, 20 steps, and at most 256 sampled windows per epoch.
- Transformer evaluation and generation use inference mode; PyTorch CPU thread pools are capped at one.

## Important boundaries

This is resource optimization, not evidence of large-scale learning. The Render service does not automatically acquire training corpora, train at startup, or ingest user conversations. The native Transformer remains optional and must be supplied with an approved corpus and a durable checkpoint before it can be used. Render Free's filesystem is ephemeral, so checkpoints written only to the service filesystem are not durable across restarts, spin-downs, or redeploys.

The existing PECP response path remains authoritative. No unvalidated character-model or Transformer output is promoted into normal answers by this change.

## Measurements

Use Render CPU and memory metrics under representative authenticated chat traffic. Idle samples are not a load test. Keep headroom below the 512 MB memory ceiling; using every available byte would increase restart and out-of-memory risk rather than improve performance.
