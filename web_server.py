"""Minimal, authenticated web interface for PECP's native runtime.

Run locally: python web_server.py
For a public host, set PECP_ACCESS_TOKEN and bind to 0.0.0.0.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
MAX_BODY_BYTES = 16_384
MAX_MESSAGE_CHARS = 4_000
_RUNTIME_LOCK = threading.RLock()

import sys
sys.path.insert(0, str(ROOT / "src"))
from pecp.runtime import PECPRuntime  # noqa: E402

MEMORY_PATH = os.environ.get("PECP_MEMORY_PATH", str(ROOT / "data" / "pecp_memory.jsonl"))
RUNTIME: PECPRuntime | None = None


def get_runtime() -> PECPRuntime:
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = PECPRuntime(MEMORY_PATH)
    return RUNTIME


def _short(value: Any, limit: int = 240) -> str:
    if isinstance(value, str):
        return value[:limit]
    if value is None:
        return ""
    return str(value)[:limit]


def _items(values: Any, limit: int = 3) -> list[str]:
    if not isinstance(values, list):
        return []
    output = []
    for item in values[:limit]:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = item.get("title") or item.get("summary") or item.get("description") or item.get("text") or ""
        else:
            text = ""
        text = _short(text, 180).strip()
        if text:
            output.append(text)
    return output


def build_chat_payload(report: dict[str, Any]) -> dict[str, Any]:
    """Translate inspectable PECP output into a transparent chat response."""
    faculties = report.get("six_faculties", {})
    if not isinstance(faculties, dict):
        faculties = {}
    reasoning = faculties.get("thought_reasoning", {}).get("result", {})
    if not isinstance(reasoning, dict):
        reasoning = {}
    understanding = faculties.get("understanding_reading", {})
    if not isinstance(understanding, dict):
        understanding = {}
    memory = faculties.get("knowledge_memory", {})
    if not isinstance(memory, dict):
        memory = {}
    emergence = faculties.get("emergence_expression", {})
    if not isinstance(emergence, dict):
        emergence = {}
    cycle = report.get("cognitive_cycle", {})
    if not isinstance(cycle, dict):
        cycle = {}

    status = reasoning.get("status")
    answer_lines = ["入力を受け取り、PECP自身の六能力を通じた内部処理を実行しました。"]
    if status in {"computed", "solved", "proved"}:
        result = reasoning.get("value", reasoning.get("solution", reasoning.get("result")))
        if result is None:
            result = reasoning.get("message") or reasoning.get("status")
        answer_lines = ["**推論処理の結果**", _short(result, 500)]
        if status == "proved":
            verification = reasoning.get("verification", {})
            answer_lines.append(
                "証明の独立検証: " + ("有効" if verification.get("valid") is True else "未確認")
            )
        elif status == "solved":
            certificate = reasoning.get("certificate", {})
            if certificate:
                answer_lines.append("検算情報: " + _short(certificate, 300))
    elif status == "unsupported_or_invalid":
        answer_lines.append("この入力は、現在の形式推論器が扱える範囲として確認できませんでした。問題を小さく分けるか、条件を明確にする必要があります。")

    key_terms = _items(
        [x.get("term", "") if isinstance(x, dict) else x for x in understanding.get("key_terms", [])],
        8,
    )
    if key_terms:
        answer_lines.extend(["", "認識した主な語句: " + "、".join(key_terms)])
    ambiguity = understanding.get("ambiguity_report", {})
    if isinstance(ambiguity, dict) and ambiguity.get("requires_clarification"):
        answer_lines.extend(["", "文脈に曖昧な参照があります。どの対象を指しているか確認が必要です。"])

    recalled_count = memory.get("result_count", 0)
    if isinstance(recalled_count, int) and recalled_count:
        answer_lines.extend(["", f"関連する記憶を {recalled_count} 件検索しました。"])

    ideas = _items(emergence.get("ideas", []), 2)
    if ideas:
        answer_lines.extend(["", "創発候補（未検証）:"])
        answer_lines.extend("・" + item for item in ideas)

    answer_lines.extend(["", "これはPECPの現在の内部処理結果です。未実装の自然言語生成能力を装って回答を作ることはしていません。"])
    faculty_status = cycle.get("faculty_status", {})
    if not isinstance(faculty_status, dict):
        faculty_status = {}
    detail = {
        "faculty_status": faculty_status,
        "reasoning": reasoning,
        "key_terms": key_terms,
        "memory_count": recalled_count if isinstance(recalled_count, int) else 0,
        "emergence_candidates": ideas,
        "epistemic_boundary": _short(report.get("epistemic_boundary"), 500),
    }
    return {"reply": "\n".join(answer_lines), "details": detail, "status": report.get("status", "unknown")}


class PECPRequestHandler(BaseHTTPRequestHandler):
    server_version = "PECPChat/0.1"

    def _send(self, status: int, payload: dict[str, Any] | bytes, content_type: str) -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        expected = os.environ.get("PECP_ACCESS_TOKEN", "")
        if not expected:
            return self.server.server_address[0] in {"127.0.0.1", "::1", "localhost"}
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied, "Bearer " + expected)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            try:
                body = (WEB_ROOT / "index.html").read_bytes()
            except OSError:
                self._send(500, {"error": "web_ui_missing"}, "application/json; charset=utf-8")
                return
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/health":
            if not self._authorized():
                self._send(401, {"error": "unauthorized"}, "application/json; charset=utf-8")
                return
            self._send(200, {"status": "ready", "runtime": "PECP_INTERNAL"}, "application/json; charset=utf-8")
            return
        self._send(404, {"error": "not_found"}, "application/json; charset=utf-8")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/chat":
            self._send(404, {"error": "not_found"}, "application/json; charset=utf-8")
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"}, "application/json; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length < 1 or length > MAX_BODY_BYTES:
            self._send(413, {"error": "invalid_body_size"}, "application/json; charset=utf-8")
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send(400, {"error": "invalid_json"}, "application/json; charset=utf-8")
            return
        if not isinstance(body, dict):
            self._send(400, {"error": "invalid_request"}, "application/json; charset=utf-8")
            return
        message = body.get("message")
        session_id = body.get("session_id", "web")
        if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
            self._send(400, {"error": "message_must_be_1_to_4000_characters"}, "application/json; charset=utf-8")
            return
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session_id):
            self._send(400, {"error": "invalid_session_id"}, "application/json; charset=utf-8")
            return
        try:
            with _RUNTIME_LOCK:
                report = get_runtime().think(message.strip(), session_id=session_id)
            self._send(200, build_chat_payload(report), "application/json; charset=utf-8")
        except Exception:
            self._send(500, {"error": "pecp_processing_failed"}, "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args: Any) -> None:
        # Do not log message bodies or authorization headers.
        super().log_message(fmt, *args)


def main() -> None:
    host = os.environ.get("PECP_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", os.environ.get("PECP_WEB_PORT", "8000")))
    if host not in {"127.0.0.1", "::1", "localhost"} and not os.environ.get("PECP_ACCESS_TOKEN"):
        raise SystemExit("Set PECP_ACCESS_TOKEN before exposing PECP to a network.")
    server = ThreadingHTTPServer((host, port), PECPRequestHandler)
    print(f"PECP chat listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
