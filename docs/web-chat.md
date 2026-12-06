# PECP Chat Web

A small Japanese chat interface that calls PECP's own `PECPRuntime.think()` method.
It does not call an external LLM and does not claim to provide unrestricted natural-language generation.

## Run locally

```bash
python web_server.py
```

Open `http://127.0.0.1:8000`. The default bind is loopback-only and needs no access token.

## Network deployment

Set all of the following in the host environment:

- `PECP_WEB_HOST=0.0.0.0`
- `PORT` to the port supplied by the host (Render supplies this automatically)
- `PECP_ACCESS_TOKEN` to a long, unique secret
- `PECP_MEMORY_PATH` to a durable writable path

The server refuses non-loopback binding without `PECP_ACCESS_TOKEN`. The browser asks for the key and keeps it only in the current tab's session storage. Do not commit the key or put it in frontend source code.

PECP writes conversation context and operational state to its append-only memory journal. The UI displays this clearly; do not enter passwords, access tokens, or other secrets. A single runtime/journal is shared by all authorized visitors to the same server. This first version is intended for one trusted operator, not a multi-user hosted service. Do not expose it publicly until per-user authentication and isolated memory partitions are implemented.

## Current capability boundary

The UI calls the native PECP runtime and shows a compact, inspectable summary of its outputs. The current runtime performs bounded symbolic reasoning, lexical/context analysis, memory retrieval, candidate generation, and governance checks. It is not yet a general-purpose conversational language model. The response composer intentionally reports this boundary rather than fabricating free-form answers.

## Tests

```bash
python -m pip install -e ".[dev]"
pytest
```
