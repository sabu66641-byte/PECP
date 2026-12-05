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
            retryable = error.code in {408, 425, 429, 500, 502, 503, 504}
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
            except ProviderError as error:
                last_error = error
                if attempt >= self.max_retries:
                    raise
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


class GeminiGenerateContentProvider(_HTTPJSONProvider):
    """Google Gemini generateContent adapter. Set GEMINI_API_KEY in the environment."""

    def __init__(self, model: str, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required")

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> dict[str, Any]:
        model_name = urllib.parse.quote(self.model, safe="-._")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        response = await self._post(
            url,
            {"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": max_output_tokens,
                    "responseMimeType": "application/json",
                },
            },
        )
        fragments: list[str] = []
        for candidate in response.get("candidates", []):
            content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
            for part in content.get("parts", []) if isinstance(content, dict) else []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    fragments.append(part["text"])
        return _decode_json_object("\n".join(fragments))
