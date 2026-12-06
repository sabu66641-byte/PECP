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
    """Compose a task-specific, evidence-bounded response from PECP's own runtime output."""
    faculties = report.get("six_faculties", {})
    if not isinstance(faculties, dict):
        faculties = {}
    reasoning_block = faculties.get("thought_reasoning", {})
    reasoning = reasoning_block.get("result", {}) if isinstance(reasoning_block, dict) else {}
    if not isinstance(reasoning, dict):
        reasoning = {}
    understanding = faculties.get("understanding_reading", {})
    memory = faculties.get("knowledge_memory", {})
    emergence = faculties.get("emergence_expression", {})
    self_state = faculties.get("self_subjectivity", {})
    if not isinstance(understanding, dict):
        understanding = {}
    if not isinstance(memory, dict):
        memory = {}
    if not isinstance(emergence, dict):
        emergence = {}
    if not isinstance(self_state, dict):
        self_state = {}

    prompt = _short(report.get("input"), MAX_MESSAGE_CHARS).strip()
    lower = prompt.casefold()
    key_terms = _items(
        [x.get("term", "") if isinstance(x, dict) else x for x in understanding.get("key_terms", [])],
        8,
    )
    ambiguity = understanding.get("ambiguity_report", {})
    memory_results = memory.get("results", [])
    if not isinstance(memory_results, list):
        memory_results = []
    ideas = _items(emergence.get("ideas", []), 3)
    status = reasoning.get("status")
    lines: list[str] = []
    response_mode = "contextual_analysis"

    greetings = {"hi", "hello", "hey", "こんにちは", "こんばんは", "おはよう", "おはようございます", "やあ"}
    if lower.strip(" !！。、.　") in greetings:
        response_mode = "greeting"
        lines = [
            "こんにちは。PECPです。",
            "メッセージを受け取りました。今の私は、入力の文脈分析、内部記憶の検索、限定された形式推論、仮説候補の生成と統制を行えます。",
            "話したいことをそのまま入力してください。対応できる範囲と、まだ対応できない範囲は区別して返します。",
        ]
    elif status in {"computed", "solved", "proved"}:
        response_mode = "formal_reasoning"
        result = reasoning.get("value", reasoning.get("solution", reasoning.get("result")))
        if result is None:
            result = reasoning.get("message") or reasoning.get("status")
        lines = ["**内部推論の結果**", _short(result, 700)]
        if status == "proved":
            verification = reasoning.get("verification", {})
            lines.append("独立検証: " + ("有効" if verification.get("valid") is True else "有効性を確認できていません"))
        elif status == "solved" and reasoning.get("certificate"):
            lines.append("検算情報: " + _short(reasoning["certificate"], 350))
    elif any(term in lower for term in ("自己モデル", "自分について", "あなたは何", "あなた自身", "自分の状態")):
        response_mode = "self_model"
        introspection = self_state.get("persistent_perspective", {})
        snapshot = self_state.get("self_model", {})
        lines = ["私はPECP本体の内部ランタイムです。現在の実装状態を、内部の自己モデルから読み取ります。"]
        if isinstance(snapshot, dict):
            for key, label in (("identity", "識別子"), ("current_focus", "現在の焦点"), ("current_objective", "現在の目的")):
                value = snapshot.get(key)
                if value:
                    lines.append(f"{label}: {_short(value, 300)}")
        if isinstance(introspection, dict):
            state = introspection.get("state", {})
            if isinstance(state, dict):
                for key, label in (("current_focus", "記録された焦点"), ("current_objective", "記録された目的")):
                    if state.get(key):
                        lines.append(f"{label}: {_short(state[key], 300)}")
        lines.append("この自己モデルは運用状態の記録です。主観的意識があることを示す証拠ではありません。")
    elif any(term in lower for term in ("できること", "能力", "機能", "何ができ", "推論")):
        response_mode = "capability_summary"
        lines = [
            "現在の実装から確認できる主な機能です。",
            "・思考・推論: 算術処理、限定された方程式処理、命題論理、範囲を限定した形式証明。",
            "・理解・読解: 文分割、語句抽出、文脈の重なりや曖昧さの検出。",
            "・知識・記憶: 出典情報を伴う記録の検索、エピソード記憶、永続ジャーナル。",
            "・創発・表現: 代替説明と反証手順を伴う未検証の仮説候補。",
            "・統制・判断: 不確実性、制約、ドリフト、証拠不足の検出。",
            "・自我・自己モデル: 運用状態と継続性の記録。",
            "一方、自由な自然言語生成、任意分野の専門家水準の回答、意識、汎用的な新規スキル獲得は実証されていません。",
        ]
    elif any(term in lower for term in ("仮説", "創発", "理論", "アイデア")) and ideas:
        response_mode = "emergence"
        lines = ["内部の創発処理が生成した候補です。いずれも未検証で、事実として採用されていません。"]
        lines.extend("・" + item for item in ideas)
        lines.append("候補を採用するには、独立した証拠と反証可能な検証が必要です。")
    elif any(term in lower for term in ("覚えて", "記憶", "以前", "前に話", "会話")):
        response_mode = "memory_retrieval"
        lines = [f"関連する内部記憶を {len(memory_results)} 件取得しました。"]
        for item in memory_results[:5]:
            if isinstance(item, dict):
                content = item.get("content") or item.get("summary") or item.get("action") or item.get("task_family")
                if content:
                    lines.append("・" + _short(content, 300))
        if not memory_results:
            lines.append("入力に関連する記憶は見つかりませんでした。")
    else:
        response_mode = "contextual_analysis"
        summary = understanding.get("extractive_summary") or prompt
        intent = understanding.get("intent_hypothesis", "statement_or_unknown")
        lines = [
            "入力を受け取り、現在の理解・記憶・推論処理を実行しました。",
            "読み取った内容: " + _short(summary, 700),
            "意図の推定: " + {
                "question": "質問",
                "request": "依頼",
                "statement_or_unknown": "共有・説明、または判定保留",
            }.get(intent, "判定保留"),
        ]
        if key_terms:
            lines.append("注目した語句: " + "、".join(key_terms))
        if isinstance(ambiguity, dict) and ambiguity.get("requires_clarification"):
            lines.append("指示語などの参照先を特定できません。対象を明示してもらえれば、より正確に処理できます。")
        if memory_results:
            lines.append(f"関連記憶: {len(memory_results)} 件を取得しました。")
        if ideas:
            lines.append("関連する創発候補: " + " / ".join(ideas[:2]))
        lines.append("この処理は入力の分析結果であり、自由文を生成する汎用言語モデルによる回答ではありません。")

    cycle = report.get("cognitive_cycle", {})
    if not isinstance(cycle, dict):
        cycle = {}
    faculty_status = cycle.get("faculty_status", {})
    if not isinstance(faculty_status, dict):
        faculty_status = {}
    detail = {
        "faculty_status": faculty_status,
        "reasoning": reasoning,
        "key_terms": key_terms,
        "memory_count": len(memory_results) if memory_results else (memory.get("result_count", 0) if isinstance(memory.get("result_count", 0), int) else 0),
        "emergence_candidates": ideas,
        "response_mode": response_mode,
        "epistemic_boundary": _short(report.get("epistemic_boundary"), 500),
    }
    return {"reply": "\\n".join(lines), "details": detail, "status": report.get("status", "unknown")}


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
