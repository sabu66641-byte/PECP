import pytest

from pecp.providers import ProviderError, _decode_json_object


def test_decode_strict_json_object():
    assert _decode_json_object('{"ok": true, "count": 2}') == {"ok": True, "count": 2}


def test_decode_json_fenced_object():
    assert _decode_json_object('```json\n{"ok": true}\n```') == {"ok": True}


def test_reject_non_object_json():
    with pytest.raises(ProviderError):
        _decode_json_object('[1, 2, 3]')

@pytest.mark.asyncio
async def test_provider_does_not_replay_ambiguous_response_errors(monkeypatch):
    from pecp.providers import OpenAIResponsesProvider

    provider = OpenAIResponsesProvider(
        model="test-model",
        api_key="test-key",
        max_retries=3,
    )
    calls = 0

    def fake_post_sync(url, headers, body):
        nonlocal calls
        calls += 1
        raise ProviderError("provider returned malformed JSON")

    monkeypatch.setattr(provider, "_post_sync", fake_post_sync)

    with pytest.raises(ProviderError, match="malformed JSON"):
        await provider._post("https://example.test/generate", {}, {})

    assert calls == 1
