import pytest

from pecp.providers import GeminiInteractionsProvider


@pytest.mark.asyncio
async def test_gemini_interactions_uses_stateless_structured_request(monkeypatch):
    provider = GeminiInteractionsProvider(model="test-model", api_key="test-key")
    captured = {}

    async def fake_post(url, headers, body):
        captured.update({"url": url, "headers": headers, "body": body})
        return {
            "id": "interaction-test",
            "status": "completed",
            "steps": [{
                "type": "model_output",
                "content": [{
                    "type": "text",
                    "text": (
                        '{"title":"A","content":"B","evidence":[],'
                        '"risk_tags":[]}'
                    ),
                }],
            }],
        }

    monkeypatch.setattr(provider, "_post", fake_post)

    result = await provider.generate_json(
        system_prompt="system",
        user_prompt="user",
        max_output_tokens=128,
    )

    assert result == {"title": "A", "content": "B", "evidence": [], "risk_tags": []}
    assert captured["url"].endswith("/v1beta/interactions")
    assert captured["headers"]["x-goog-api-key"] == "test-key"
    assert captured["body"]["store"] is False
    assert captured["body"]["system_instruction"] == "system"
    assert captured["body"]["response_format"]["mime_type"] == "application/json"

@pytest.mark.asyncio
async def test_gemini_interactions_joins_multiple_text_fragments_with_whitespace(monkeypatch):
    provider = GeminiInteractionsProvider(model="test-model", api_key="test-key")

    async def fake_post(url, headers, body):
        return {
            "status": "completed",
            "steps": [{
                "type": "model_output",
                "content": [
                    {"type": "text", "text": '{"title":"A","content":'},
                    {"type": "text", "text": '"B","evidence":[],"risk_tags":[]}'},
                ],
            }],
        }

    monkeypatch.setattr(provider, "_post", fake_post)
    result = await provider.generate_json(
        system_prompt="system",
        user_prompt="user",
        max_output_tokens=128,
    )

    assert result == {"title": "A", "content": "B", "evidence": [], "risk_tags": []}
