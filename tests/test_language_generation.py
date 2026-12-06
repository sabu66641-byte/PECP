from pecp.language_generation import OptionalLanguageRealizer


class MockRealizer(OptionalLanguageRealizer):
    def __init__(self, rendered, endpoint="https://language.example/v1/chat/completions", model="test-model"):
        super().__init__(endpoint=endpoint, model=model, api_key="never-in-test-output")
        self.rendered = rendered
        self.called = False
        self.captured_messages = None

    def _request(self, messages):
        self.called = True
        self.captured_messages = messages
        return self.rendered


def sample_payload():
    return {
        "reply": "会話履歴は端末に保存されます。",
        "details": {
            "intent": "question",
            "confidence": {"level": "medium", "basis": "明示された仕様"},
            "evidence_refs": ["https://example.org/spec"],
        },
        "status": "processed",
    }


def test_unconfigured_realizer_never_contacts_an_external_service():
    realizer = MockRealizer("この文は使われない。", endpoint="", model="")
    payload = realizer.realize("履歴はどこ？", {"turns": []}, sample_payload())
    assert realizer.called is False
    assert payload["reply"] == "会話履歴は端末に保存されます。"
    assert payload["details"]["language_generation"]["external_request_made"] is False


def test_external_realizer_only_rewrites_the_approved_surface():
    realizer = MockRealizer("会話履歴は端末に保存されます。")
    payload = realizer.realize(
        "履歴はどこ？",
        {"turns": [{"user": "前の質問", "assistant": "前の回答"}]},
        sample_payload(),
    )
    assert realizer.called is True
    assert payload["reply"] == "会話履歴は端末に保存されます。"
    assert payload["details"]["language_generation"]["status"] == "rendered"
    assert "PECP's language surface realizer" in realizer.captured_messages[0]["content"]
    assert "approved_pecp_reply" in realizer.captured_messages[1]["content"]


def test_realizer_rejects_new_numbers_and_falls_back_to_pecp_draft():
    realizer = MockRealizer("会話履歴は端末に30日間保存されます。")
    payload = realizer.realize("履歴はどこ？", {"turns": []}, sample_payload())
    assert payload["reply"] == "会話履歴は端末に保存されます。"
    assert payload["details"]["language_generation"]["status"] == "provider_error"


def test_non_tls_remote_endpoint_is_disabled():
    realizer = MockRealizer("返答", endpoint="http://language.example/v1/chat/completions")
    assert realizer.enabled is False


def test_user_message_and_history_are_sent_only_when_explicitly_configured():
    realizer = MockRealizer("会話履歴は端末に保存されます。")
    realizer.realize("この会話を続けたい", {"turns": [{"user": "前の話", "assistant": "前の返答"}]}, sample_payload())
    serialized = realizer.captured_messages[1]["content"]
    assert "この会話を続けたい" in serialized
    assert "前の話" in serialized
