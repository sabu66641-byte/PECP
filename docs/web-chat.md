# PECP Chat Web

The web chat runs PECP's native `PECPRuntime.think()` and coordinates its six faculties through `PECPDialogue`. PECP retains authority over intent, reasoning, memory retrieval, evidence boundaries, and whether to answer or ask for clarification.

## Run locally

```bash
python web_server.py
```

Open `http://127.0.0.1:8000`. The default bind is loopback-only and needs no access token.

## Network deployment

Set the following in the host environment:

- `PECP_WEB_HOST=0.0.0.0`
- `PORT` to the port supplied by the host
- `PECP_ACCESS_TOKEN` to a long, unique secret
- `PECP_MEMORY_PATH` to a durable writable path

The server refuses non-loopback binding without `PECP_ACCESS_TOKEN`. The browser asks for the key and keeps it only in the current tab's session storage. Do not commit the key or put it in frontend source code.

Conversation messages are stored in browser local storage (up to 30 conversations and 80 messages per conversation) and in PECP's append-only journal. Each request sends at most the latest 16 local messages (2,000 characters each) so the server can restore same-device conversational context after a Free instance sleeps, restarts, or redeploys. Browser-supplied messages are explicitly marked as unverified context; they are not promoted to trusted facts or evidence. Clearing browser history does not clear the server journal.

A single runtime/journal is shared by all authorized visitors to the same server. Related-conversation retrieval searches that shared journal. This deployment remains intended for one trusted operator, not a multi-user hosted service. Per-user authentication, session ownership checks, and isolated memory partitions are required before inviting unrelated users.

## Dialogue pipeline

Each request uses the six-faculty report:

1. Understanding/reading: intent, linguistic structure, ambiguity, and contextual-reference hypotheses.
2. Thought/reasoning: supported formal calculations and proof results.
3. Knowledge/memory: trusted semantic records, episodic outcomes, and validated procedures.
4. Emergence/expression: candidate ideas and test proposals.
5. Governance/judgement: evidence assessment, uncertainty, and abstention.
6. Self/subjectivity: persistent operational self-model and capability boundary.

The dialogue layer records both user and assistant turns. It retrieves up to 16 turns from the current session and includes a bounded recent transcript in the native runtime request. Live replies do not search other sessions for lexical overlap or announce that an unrelated past conversation was found. The chat response API retains an internal trace, but the normal chat UI does not display a details panel below each message.

Long messages are capped at 12,000 characters. Current built-in summarization is extractive. Current built-in text polishing normalizes whitespace and punctuation. Multi-condition requests are decomposed into items, but arbitrary natural-language constraint compatibility is not proven.

## Optional natural-language surface realizer

The default mode makes no external model call. It uses PECP's internal response composer.

A server operator may optionally configure an OpenAI-compatible chat-completions endpoint solely to render PECP's approved response plan as more fluent natural language:

- `PECP_LANGUAGE_ENDPOINT`: full HTTPS chat-completions URL
- `PECP_LANGUAGE_MODEL`: model identifier accepted by that endpoint
- `PECP_LANGUAGE_API_KEY`: provider credential, if required by the endpoint

Do not put provider credentials in the browser or commit them to Git. Store them only as server environment variables. When enabled, the endpoint receives the current user message, up to six recent turns, and PECP's approved response draft and confidence basis. That is an explicit external data transfer. The endpoint is not allowed to replace PECP's evidence assessment or choose the underlying answer; it only rewrites the approved draft. Basic checks reject outputs that introduce new numeric values or URLs. These checks do not prove that every paraphrase preserves meaning, so the response falls back to PECP's own wording on provider errors or a failed check.

Without a configured endpoint and model, the chat stays in internal fallback mode. The endpoint is optional; PECP's core runtime does not depend on it.

## Capability boundary

This dialogue orchestration combines existing PECP faculties and improves same-session context handling. The native response composer is still rule-based and does **not** provide ChatGPT-level open-domain conversational generation. Built-in open-domain factual answers, unrestricted fluent paraphrase, general translation, and broad creative writing remain limited. An optional language model can improve wording and conversational range, but requires explicit provider configuration and sends the current message plus recent conversation history to that provider. It does not turn PECP into an ASI or prove superiority over general-purpose models.

No claim of exceeding ChatGPT or other general-purpose conversational models is made. Such a claim requires independent, blinded evaluation across broad language, reasoning, long-context retrieval, transfer, factuality, calibration, and safety tasks.

## Tests

```bash
python -m pip install -e ".[dev]"
pytest
```
