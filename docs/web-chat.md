# PECP Chat Web

The web chat calls PECP's native `PECPRuntime.think()` and then coordinates the six returned faculties through `PECPDialogue`. It does not call an external LLM.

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

Conversation messages are also stored in the browser's local storage (up to 30 conversations and 80 messages per conversation) and in PECP's append-only journal. Do not enter passwords, access tokens, or other secrets. Browser-local history and server journal history are separate: clearing one does not automatically clear the other.

A single runtime/journal is shared by all authorized visitors to the same server. Related-conversation retrieval searches that shared journal. This deployment is intended for one trusted operator, not a multi-user hosted service. Do not expose it to unrelated users until per-user authentication, session ownership checks, and isolated memory partitions are implemented.

## Dialogue pipeline

Each chat request uses the six-faculty report:

1. Understanding/reading: intent routing, lexical structure, and context cues.
2. Thought/reasoning: existing bounded formal calculations and proof results.
3. Knowledge/memory: trusted semantic records, episodes, and validated procedures.
4. Emergence/expression: candidate ideas when the user explicitly requests ideation.
5. Governance/judgement: abstention, confidence labels, and evidence boundaries.
6. Self/subjectivity: the persistent operational self-model and implemented capability boundary.

The dialogue layer records each user/assistant turn in the memory journal. It retrieves up to 16 same-session turns and passes a bounded recent transcript to the native runtime. It can also surface up to three lexical matches from other sessions; those matches are context candidates, not factual evidence. A response exposes its intent, confidence basis, evidence references, and which faculties were used.

Long messages are capped at 12,000 characters. Summaries are extractive: they select salient sentences from the submitted text rather than generating a fully rewritten abstract. Text polishing currently normalizes spacing and punctuation only. Multi-condition requests are split into visible items, but their logical compatibility is not automatically proven.

## Current capability boundary

This update makes the existing algorithms work together as a more useful, traceable dialogue workflow. It does **not** create a pretrained natural-language model. Open-domain factual answers, fluent paraphrase, general translation, complex open-ended reasoning, and unrestricted creative writing remain limited. Unknown questions should be clarified or left unanswered rather than fabricated.

It would be inaccurate to claim that this system currently exceeds ChatGPT or other general-purpose conversational models. That requires independent, blinded evaluation on broad language, reasoning, long-context, factuality, and calibration benchmarks. The present tests validate defined software behaviors, not superiority over other AI systems.

## Tests

```bash
python -m pip install -e ".[dev]"
pytest
```
