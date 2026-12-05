"""Provider adapters for OpenAI Responses, Anthropic Messages, and Gemini.

Only structured text generation is exposed. Tool calling and provider-side actions
are intentionally disabled in this protocol adapter.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class ProviderError(RuntimeError):
    pass


def _decode_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ProviderError("provider response did not contain a JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ProviderError("provider response must be a JSON object")
    return value


class _HTTPJSONProvider:
    def __init__(self, *, timeout_seconds: float = 45.0, max_retries: int = 2) -> None:
        if timeout_seconds <= 0 or max_retries < 0:
            raise ValueError("invalid HTTP retry or timeout configuration")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _post_sync(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read(2_000_001)
                if len(raw) > 2_000_000:
                    raise ProviderError("provider response exceeded 2 MB limit")
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ProviderError("provider returned a non-object JSON response")
                return parsed
        except urllib.error.HTTPError as error:
            body_text = error.read(4096).decode("utf-8", errors="replace")
            # Only retry explicit throttling/early-data responses. A timeout or server error may follow a billed generation, so replaying POST can duplicate work and cost.
            retryable = error.code in {425, 429}
            raise _HTTPStatusError(error.code, body_text, retryable) from error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise ProviderError(f"provider transport or response error: {error}") from error

    async def _post(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await asyncio.to_thread(self._post_sync, url, headers, body)
            except _HTTPStatusError as error:
                last_error = error
                if not error.retryable or attempt >= self.max_retries:
                    raise ProviderError(f"provider HTTP {error.status}: {error.detail}") from error
            # Transport/parser failures are not replayed: provider-side execution may already have been billed.
            await asyncio.sleep(min(0.5 * (2**attempt), 4.0))
        raise ProviderError(str(last_error or "provider request failed"))

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        raise NotImplementedError


class _HTTPStatusError(Exception):
    def __init__(self, status: int, detail: str, retryable: bool) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.detail = detail
        self.retryable = retryable


class OpenAIResponsesProvider(_HTTPJSONProvider):
    """OpenAI Responses API adapter. Set OPENAI_API_KEY in the environment."""

    def __init__(self, model: str, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required")

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        body = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": max_output_tokens,
            "text": {"format": {"type": "json_object"}},
        }
        response = await self._post(
            "https://api.openai.com/v1/responses",
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            body,
        )
        if isinstance(response.get("output_text"), str):
            return _decode_json_object(response["output_text"])
        fragments: list[str] = []
        for item in response.get("output", []):
            for part in item.get("content", []) if isinstance(item, dict) else []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    fragments.append(str(part.get("text", "")))
        return _decode_json_object("\n".join(fragments))


class AnthropicMessagesProvider(_HTTPJSONProvider):
    """Anthropic Messages API adapter. Set ANTHROPIC_API_KEY in the environment."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_version: str = "2026-10-21",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.api_version = api_version
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required")

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        response = await self._post(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": self.api_key,
                "anthropic-version": self.api_version,
                "Content-Type": "application/json",
            },
            {
                "model": self.model,
                "max_tokens": max_output_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
        )
        fragments = [
            str(part.get("text", ""))
            for part in response.get("content", [])
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return _decode_json_object("\n".join(fragments))


class GeminiInteractionsProvider(_HTTPJSONProvider):
    """Current Google Gemini Interactions API adapter.

    The adapter is stateless by default (store=false). Only model text output is
    parsed; this project does not expose Google-side tools or agent environments.
    """

    RESPONSE_SCHEMA = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "content": {"type": "string"},
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "uri": {"type": "string"},
                        "excerpt": {"type": "string"},
                    },
                    "required": ["uri", "excerpt"],
                },
            },
            "risk_tags": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["title", "content", "evidence", "risk_tags"],
    }

    def __init__(self, model: str, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required")

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        response = await self._post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            {"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            {
                "model": self.model,
                "input": user_prompt,
                "system_instruction": system_prompt,
                "store": False,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": self.RESPONSE_SCHEMA,
                },
                "generation_config": {
                    "max_output_tokens": max_output_tokens,
                },
            },
        )
        output_text = response.get("output_text")
        if isinstance(output_text, str):
            return _decode_json_object(output_text)

        fragments: list[str] = []
        for step in response.get("steps", []):
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            for part in step.get("content", []):
                if isinstance(part, dict) and part.get("type") == "text":
                    fragments.append(str(part.get("text", "")))
        if not fragments:
            status = response.get("status", "unknown")
            raise ProviderError(f"Gemini interaction returned no model text (status={status})")
        return _decode_json_object("\n".join(fragments))


class GeminiGenerateContentProvider(GeminiInteractionsProvider):
    """Backward-compatible name; now delegates to the current Interactions API."""
