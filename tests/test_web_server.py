from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

from web_server import MAX_BODY_BYTES, MAX_MESSAGE_CHARS, PECPRequestHandler


def test_web_chat_accepts_longer_messages_for_summarization_and_constraints():
    assert MAX_MESSAGE_CHARS == 12_000
    assert MAX_BODY_BYTES >= 48_000


def test_message_limit_is_smaller_than_request_body_limit():
    assert MAX_MESSAGE_CHARS < MAX_BODY_BYTES


def test_head_root_returns_get_headers_without_a_body(monkeypatch):
    monkeypatch.delenv("PECP_ACCESS_TOKEN", raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), PECPRequestHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        connection.request("GET", "/")
        get_response = connection.getresponse()
        get_body = get_response.read()
        assert get_response.status == 200
        assert get_body
        get_length = get_response.getheader("Content-Length")

        connection.request("HEAD", "/")
        head_response = connection.getresponse()
        assert head_response.status == 200
        assert head_response.read() == b""
        assert head_response.getheader("Content-Length") == get_length
        assert head_response.getheader("Content-Type") == "text/html; charset=utf-8"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


def test_head_health_route_requires_auth_when_configured(monkeypatch):
    monkeypatch.setenv("PECP_ACCESS_TOKEN", "test-token")
    server = ThreadingHTTPServer(("127.0.0.1", 0), PECPRequestHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        connection.request("HEAD", "/api/health")
        denied = connection.getresponse()
        assert denied.status == 401
        assert denied.read() == b""

        connection.request(
            "HEAD",
            "/api/health",
            headers={"Authorization": "Bearer test-token"},
        )
        accepted = connection.getresponse()
        assert accepted.status == 200
        assert accepted.read() == b""
        assert accepted.getheader("Content-Type") == "application/json; charset=utf-8"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)
