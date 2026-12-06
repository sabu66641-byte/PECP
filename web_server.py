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
MAX_BODY_BYTES = 65_536
MAX_MESSAGE_CHARS = 12_000
_RUNTIME_LOCK = threading.RLock()

import sys
sys.path.insert(0, str(ROOT / "src"))
from pecp.runtime import PECPRuntime  # noqa: E402
from pecp.dialogue import PECPDialogue  # noqa: E402

MEMORY_PATH = os.environ.get("PECP_MEMORY_PATH", str(ROOT / "data" / "pecp_memory.jsonl"))
RUNTIME: PECPRuntime | None = None
DIALOGUE = PECPDialogue()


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
    """Render PECP's measured internal output as concise, ordinary Japanese."""
    faculties = report.get("six_faculties", {})
    if not isinstance(faculties, dict):
        faculties = {}
    reasoning_block = faculties.get("thought_reasoning", {})
    reasoning = reasoning_block.get("result", {}) if isinstance(reasoning_block, dict) else {}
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

    prompt = str(report.get("input", "")).strip()
    lower = prompt.casefold()
    status = reasoning.get("status")
    answer = ""
    if re.search(r"^(こんにちは|こんばんは|おはよう|やあ|hi|hello|hey)[！!。\s]*$", lower):
        answer = "こんにちは。今日は何について話しましょうか？"
    elif any(word in prompt for word in ("ありがとう", "助かった", "感謝")):
        answer = "どういたしまして。ほかにも確認したいことがあれば、続けて入力してください。"
    elif status in {"computed", "solved", "proved"}:
        value = reasoning.get("value", reasoning.get("solution", reasoning.get("result")))
        if isinstance(value, dict):
            answer = f"解は x = {value['x']} です。" if "x" in value else "処理結果: " + json.dumps(value, ensure_ascii=False)
        elif value is not None:
            answer = f"計算結果は {value} です。" if status == "computed" else f"結果は {value} です。"
        else:
            answer = str(reasoning.get("message") or "処理は完了しましたが、表示できる結果がありません。")
        if status == "proved":
            answer += "\n証明の検証: " + ("有効です。" if reasoning.get("verification", {}).get("valid") is True else "有効性を確認できていません。")
    elif understanding.get("ambiguity_report", {}).get("requires_clarification"):
        answer = "「それ」が何を指しているか特定できませんでした。対象をもう少し具体的に教えてください。"
    elif any(term in prompt for term in ("あなたは誰", "自己紹介", "何ができる", "能力は")):
        answer = "私はPECPです。現在は、限定された形式計算・論理推論、文章の特徴抽出、会話文脈の保持、記憶検索、仮説候補の生成、処理結果の統制を実行できます。一般的な質問に自由な文章で答える機能は、まだ十分に実装されていません。"
    else:
        recalled = memory.get("result_count", 0)
        key_terms = [item.get("term", "") for item in understanding.get("key_terms", []) if isinstance(item, dict) and item.get("term")]
        if status == "unsupported_or_invalid":
            answer = "この入力は、現在の形式推論機能では処理できません。式や条件を分けて入力すると、対応できる場合があります。"
        elif key_terms or recalled:
            answer = "入力を確認しました。"
            if key_terms:
                answer += " 主な語句は " + "、".join(key_terms[:5]) + " です。"
            if isinstance(recalled, int) and recalled:
                answer += f" 関連する記憶を {recalled} 件見つけました。"
            answer += "\nただし、現在のPECPには一般的な自然言語の回答を組み立てる機能がないため、この内容への十分な回答はまだできません。"
        else:
            answer = "入力を受け取りました。ただ、現在のPECPには一般的な自然言語の回答を組み立てる機能がまだありません。対応できる形式計算や論理推論であれば、式や条件を具体的に入力して試せます。"

    faculty_status = cycle.get("faculty_status", {})
    if not isinstance(faculty_status, dict):
        faculty_status = {}
    ideas = []
    raw_ideas = emergence.get("ideas", [])
    for item in raw_ideas[:3] if isinstance(raw_ideas, list) else []:
        text = (item.get("proposal") or item.get("title") or item.get("summary") or "") if isinstance(item, dict) else (item if isinstance(item, str) else "")
        if text:
            ideas.append(str(text)[:180])
    detail = {
        "faculty_status": faculty_status,
        "reasoning": reasoning,
        "key_terms": [str(x.get("term", "") if isinstance(x, dict) else x)[:80] for x in understanding.get("key_terms", [])[:8]],
        "memory_count": memory.get("result_count", 0) if isinstance(memory.get("result_count", 0), int) else 0,
        "emergence_candidates": ideas,
        "epistemic_boundary": str(report.get("epistemic_boundary", ""))[:500],
    }
    return {"reply": answer, "details": detail, "status": report.get("status", "unknown")}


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
            self._send(400, {"error": "message_must_be_1_to_12000_characters"}, "application/json; charset=utf-8")
            return
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session_id):
            self._send(400, {"error": "invalid_session_id"}, "application/json; charset=utf-8")
            return
        try:
            with _RUNTIME_LOCK:
                runtime = get_runtime()
                dialogue_context = DIALOGUE.prepare_context(runtime.kernel, message.strip(), session_id)
                report = runtime.think(
                    message.strip(),
                    context={"prior_text": dialogue_context["prior_text"]},
                    session_id=session_id,
                )
                payload = DIALOGUE.compose(message.strip(), report, dialogue_context)
                DIALOGUE.record_turn(
                    runtime.kernel, session_id, message.strip(), payload["reply"],
                    payload["details"].get("intent", "unknown"),
                )
            self._send(200, payload, "application/json; charset=utf-8")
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
