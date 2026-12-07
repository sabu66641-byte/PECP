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
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
MAX_BODY_BYTES = 65_536
MAX_MESSAGE_CHARS = 12_000
_RUNTIME_LOCK = threading.RLock()
# Bound native math-library worker pools before any optional ML package loads.
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "1"
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import sys
sys.path.insert(0, str(ROOT / "src"))
from pecp.runtime import PECPRuntime  # noqa: E402
from pecp.dialogue import PECPDialogue  # noqa: E402
from pecp.language_generation import OptionalLanguageRealizer  # noqa: E402

MEMORY_PATH = os.environ.get("PECP_MEMORY_PATH", str(ROOT / "data" / "pecp_memory.jsonl"))
RUNTIME: PECPRuntime | None = None
DIALOGUE = PECPDialogue()
LANGUAGE_REALIZER = OptionalLanguageRealizer()


def get_runtime() -> PECPRuntime:
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = PECPRuntime(MEMORY_PATH)
        checkpoint = os.environ.get("PECP_NATIVE_TRANSFORMER_CHECKPOINT", "").strip()
        if checkpoint:
            checkpoint_path = Path(checkpoint)
            if checkpoint_path.is_file():
                RUNTIME.load_native_transformer_checkpoint(str(checkpoint_path))
            else:
                print("Configured native Transformer checkpoint is unavailable.", flush=True)
    return RUNTIME




class PECPRequestHandler(BaseHTTPRequestHandler):
    server_version = "PECPChat/0.1"

    def _send(self, status: int, payload: dict[str, Any] | bytes, content_type: str, *, head_only: bool = False) -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if not head_only:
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
            runtime = get_runtime()
            self._send(200, {
                "status": "ready",
                "runtime": "PECP_INTERNAL",
                "language_generation": "external_surface_realizer" if LANGUAGE_REALIZER.enabled else "native_fallback",
                "native_transformer": runtime.native_transformer_report().get("status", "unavailable"),
                "native_transformer_chat_path": "shadow_audit_only_until_quality_gate_passes",
            }, "application/json; charset=utf-8")
            return
        self._send(404, {"error": "not_found"}, "application/json; charset=utf-8")

    def do_HEAD(self) -> None:
        """Answer host health probes without sending a response body."""
        path = urlparse(self.path).path
        if path == "/":
            try:
                body = (WEB_ROOT / "index.html").read_bytes()
            except OSError:
                self._send(
                    500,
                    {"error": "web_ui_missing"},
                    "application/json; charset=utf-8",
                    head_only=True,
                )
                return
            self._send(200, body, "text/html; charset=utf-8", head_only=True)
            return
        if path == "/api/health":
            if not self._authorized():
                self._send(
                    401,
                    {"error": "unauthorized"},
                    "application/json; charset=utf-8",
                    head_only=True,
                )
                return
            self._send(
                200,
                {"status": "ready", "runtime": "PECP_INTERNAL"},
                "application/json; charset=utf-8",
                head_only=True,
            )
            return
        self._send(
            404,
            {"error": "not_found"},
            "application/json; charset=utf-8",
            head_only=True,
        )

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
        raw_history = body.get("history", [])
        client_history = []
        if isinstance(raw_history, list):
            for item in raw_history[-16:]:
                if (
                    isinstance(item, dict)
                    and item.get("role") in {"user", "assistant"}
                    and isinstance(item.get("text"), str)
                ):
                    client_history.append({
                        "role": item["role"],
                        "text": item["text"][:2_000],
                    })
        if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
            self._send(400, {"error": "message_must_be_1_to_12000_characters"}, "application/json; charset=utf-8")
            return
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session_id):
            self._send(400, {"error": "invalid_session_id"}, "application/json; charset=utf-8")
            return
        try:
            with _RUNTIME_LOCK:
                runtime = get_runtime()
                dialogue_context = DIALOGUE.prepare_context(runtime.kernel, message.strip(), session_id, client_history=client_history)
                report = runtime.think(
                    message.strip(),
                    context={"prior_text": dialogue_context["prior_text"]},
                    session_id=session_id,
                )
                payload = DIALOGUE.compose(message.strip(), report, dialogue_context)
                # A loaded PECP-owned Transformer is exercised in a shadow path.
                # Its candidate is audited by the six faculties but is never
                # substituted for the user-facing answer until independent
                # dialogue-quality gates have passed.
                native_status = runtime.native_transformer_report().get("status", "untrained")
                native_trace = {"status": native_status, "candidate_promoted": False}
                if native_status == "ready":
                    try:
                        native_prompt = (
                            "PRIOR_CONTEXT\\n" + dialogue_context.get("prior_text", "")[-1_200:]
                            + "\\nUSER_INPUT\\n" + message.strip()
                        )
                        candidate = runtime.generate_native_transformer_candidate(
                            native_prompt, max_new_tokens=64, temperature=0.7, top_k=32,
                        )
                        candidate_text = candidate.get("text", "").strip()
                        if candidate_text:
                            audit = runtime.think(
                                candidate_text,
                                context={"prior_text": dialogue_context.get("prior_text", "")},
                                session_id=("native-audit-" + session_id)[:80],
                            )
                            native_trace = {
                                "status": "candidate_audited",
                                "candidate_epistemic_status": "unverified_research_candidate",
                                "candidate_promoted": False,
                                "audit_faculties": sorted(audit.get("six_faculties", {}).keys()),
                            }
                        else:
                            native_trace = {"status": "empty_candidate", "candidate_promoted": False}
                    except Exception as exc:
                        native_trace = {
                            "status": "candidate_path_failed",
                            "error_type": type(exc).__name__,
                            "candidate_promoted": False,
                        }
                payload.setdefault("details", {})["native_transformer"] = native_trace
                payload = LANGUAGE_REALIZER.realize(message.strip(), dialogue_context, payload)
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
    server = HTTPServer((host, port), PECPRequestHandler)
    print(f"PECP chat listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
