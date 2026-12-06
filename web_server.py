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
    """Compose a user-facing answer from PECP's measured native outputs.

    This is deliberately a bounded response composer, not a claim that PECP
    contains a pretrained general-purpose language model.
    """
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
    self_data = faculties.get("self_subjectivity", {})
    if not isinstance(self_data, dict):
        self_data = {}
    self_model = self_data.get("self_model", {})
    if not isinstance(self_model, dict):
        self_model = {}
    cycle = report.get("cognitive_cycle", {})
    if not isinstance(cycle, dict):
        cycle = {}

    prompt = _short(report.get("input"), 4_000).strip()
    lower = prompt.casefold()
    key_terms = _items(
        [x.get("term", "") if isinstance(x, dict) else x for x in understanding.get("key_terms", [])],
        8,
    )
    recalled_count = memory.get("result_count", 0)
    ideas = _items(emergence.get("ideas", []), 2)
    status = reasoning.get("status")
    answer_lines: list[str]

    greeting = bool(re.search(
        r"^(hi|hello|hey|こんにちは|こんばんは|おはよう|やあ|もしもし)[!！。,.、\s]*$",
        prompt, re.IGNORECASE
    ))
    asks_identity = any(term in prompt for term in ("あなたは誰", "君は誰", "自己モデル", "自分について", "あなた自身"))
    asks_capabilities = any(term in prompt for term in ("何ができる", "できること", "能力", "機能", "推論能力"))
    asks_emergence = any(term in prompt for term in ("仮説", "創発", "新しいアイデア", "概念を"))
    asks_reasoning = any(term in prompt for term in ("計算:", "計算：", "calculate:", "math:", "方程式:", "方程式：", "solve:", "equation:", "論理:", "論理：", "logic:"))

    if greeting:
        answer_lines = [
            "こんにちは。PECPです。",
            "会話を始められます。考えたいことや、整理したい問題をそのまま入力してください。",
        ]
    elif asks_identity:
        mission = _short(self_model.get("mission"), 400)
        answer_lines = [
            "私はPECPです。創発と統制を一体として扱い、経験・記憶・推論を継続的に更新することを目的としています。",
        ]
        if mission:
            answer_lines.append("現在の自己モデルに記録された目的: " + mission)
        answer_lines.append(
            "現在の自己モデルは運用状態の表現です。これだけで意識や主観的体験が成立したとは判断していません。"
        )
    elif asks_capabilities:
        answer_lines = [
            "現在、PECP内部で実行できる主な処理は次のとおりです。",
            "・数値計算、一次方程式、命題論理、限定された形式証明",
            "・文章の分割、要約、語句抽出、文脈の類似度評価",
            "・永続ジャーナルからの関連記憶検索",
            "・反証方法を伴う仮説候補の生成",
            "・六能力間の整合性監査、経験学習、自己モデル更新",
            "",
            "一方、任意の話題に対する流暢な一般知識回答、画像理解、音声対話、リアルタイム検索を自律的に行う能力は、現状のWebチャットには統合されていません。",
        ]
    elif status in {"computed", "solved", "proved"}:
        result = reasoning.get("value", reasoning.get("solution", reasoning.get("result")))
        if result is None:
            result = reasoning.get("message") or reasoning.get("status")
        answer_lines = ["推論処理の結果: " + _short(result, 500)]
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
        answer_lines = [
            "この入力は、現在の形式推論器では処理できませんでした。",
            "式・前提・求めたい結論を分けて書くと、対応できる範囲か判定しやすくなります。",
        ]
    elif asks_emergence and ideas:
        answer_lines = [
            "入力をもとに、検証前の仮説候補を生成しました。",
            *["・" + idea for idea in ideas],
            "これらは事実として確定した知識ではありません。次に、予測と反証条件を個別に定める必要があります。",
        ]
    else:
        summary = _short(understanding.get("extractive_summary"), 700)
        intent = understanding.get("intent_hypothesis", "statement_or_unknown")
        if summary:
            answer_lines = [
                "入力を次の内容として受け取りました。",
                "「" + summary + "」",
            ]
            if intent == "question":
                answer_lines.append(
                    "質問の対象や条件をもう少し具体化してもらえれば、PECPの記憶・形式推論・仮説生成のどれで扱えるかを判定します。"
                )
            else:
                answer_lines.append(
                    "この内容について、何を知りたいか、何を比較・検証したいかを指定してください。"
                )
        else:
            answer_lines = [
                "メッセージを受け取りました。",
                "この入力だけでは、意図や求められている答えを十分に特定できませんでした。もう少し詳しく教えてください。",
            ]

    if key_terms and not (greeting or asks_identity or asks_capabilities):
        answer_lines.extend(["", "認識した語句: " + "、".join(key_terms)])
    if isinstance(recalled_count, int) and recalled_count and not (asks_identity or asks_capabilities):
        answer_lines.extend(["", f"関連する記憶を {recalled_count} 件検索しました。"])
    if asks_emergence and ideas and not any("仮説候補" in line for line in answer_lines):
        answer_lines.extend(["", "創発候補（未検証）:"])
        answer_lines.extend("・" + item for item in ideas)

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
