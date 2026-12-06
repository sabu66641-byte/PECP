from web_server import MAX_BODY_BYTES, MAX_MESSAGE_CHARS


def test_web_chat_accepts_longer_messages_for_summarization_and_constraints():
    assert MAX_MESSAGE_CHARS == 12_000
    assert MAX_BODY_BYTES >= 48_000


def test_message_limit_is_smaller_than_request_body_limit():
    assert MAX_MESSAGE_CHARS < MAX_BODY_BYTES
