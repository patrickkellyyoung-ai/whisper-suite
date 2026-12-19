"""Live HTTP mounting of the OpenAI-compatible routes (support module for ATLAS-176).

``atlas.api.server`` serves only /health, /ready and /metrics, while ``routes_openai`` holds the
transport-agnostic route logic (``GET /v1/models``, ``POST /v1/chat/completions`` JSON + SSE).  This module
joins them over a real socket without editing either: ``OpenAIHandler`` extends the shipped handler,
``create_openai_server`` builds the shipped ``AtlasHTTPServer`` around it.

Streaming is genuinely incremental: every SSE event is written and flushed as the generator yields it, and a
client disconnect cancels the request's ``CancellationToken`` so generation stops.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Iterator

from atlas.api.routes_openai import chat_completions, handle_models_route, openai_error
from atlas.api.server import DEFAULT_MAX_BODY_BYTES, AtlasHTTPServer, _Handler
from atlas.cancellation import CancellationToken

CHAT_PATH = "/v1/chat/completions"
GenerateFn = Callable[[str, dict[str, Any]], Iterator[str]]
MAX_CHAT_MESSAGES = 128
MAX_CHAT_PROMPT_TOKENS = 8192


class OpenAIHandler(_Handler):
    server: "OpenAIServer"  # type: ignore[assignment]

    def do_GET(self) -> None:
        path = self._route_name(self.path)
        if path == "/v1/models" or path.startswith("/v1/models/"):
            routed = handle_models_route("GET", self.path, self.server.model_provider)
            status, payload = routed  # type: ignore[misc]
            self._send_json(status, payload, "/v1/models")
            return
        super().do_GET()

    def do_POST(self) -> None:
        path = self._route_name(self.path)
        if path != CHAT_PATH:
            self.close_connection = True  # request body (if any) is left unread
            self._send_json(404, openai_error(f"unknown route {path}", code="not_found"), path)
            return
        if self._body_too_large():
            self.close_connection = True  # the oversize body is never parsed as the next request
            self._send_json(413, openai_error("request body too large", code="payload_too_large"), path)
            self._drain_body()  # lingering close so a still-uploading client can read the 413, not a reset
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True
            self._send_json(400, openai_error("Content-Length header required", code="invalid_request"), path)
            return
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, openai_error("request body is not valid JSON", code="invalid_json"), path)
            return
        problem = self._validate_chat(payload)
        if problem:
            self._send_json(400, openai_error(problem, code="invalid_request"), path)
            return
        token = CancellationToken()
        try:
            result = chat_completions(payload, generate_fn=self.server.generate_fn, cancel_token=token)
            if isinstance(result, dict):
                self._send_json(200, result, path)
                return
            self._stream(result, token, path)
        except (ValueError, TypeError) as exc:  # bad temperature / max_tokens etc.
            self._send_json(400, openai_error(str(exc), code="invalid_request"), path)

    def _drain_body(self, cap: int = 16 * 1024 * 1024) -> None:
        """Read and discard (at most ``cap`` bytes of) the unread request body."""
        try:
            remaining = min(int(self.headers.get("Content-Length", "0")), cap)
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (ValueError, OSError):
            pass

    @staticmethod
    def _validate_chat(payload: Any) -> str | None:
        if not isinstance(payload, dict):
            return "body must be a JSON object"
        msgs = payload.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return "'messages' must be a non-empty list"
        if len(msgs) > MAX_CHAT_MESSAGES:
            return f"'messages' exceeds limit of {MAX_CHAT_MESSAGES}"
        total_chars = 0
        for m in msgs:
            if not isinstance(m, dict) or not isinstance(m.get("role"), str) or not isinstance(m.get("content"), str):
                return "each message needs string 'role' and 'content'"
            total_chars += len(m["content"])
        # Conservative pre-tokenizer bound (roughly 3 characters per token).
        # This is checked before any model/tokenizer work is dispatched.
        estimated_tokens = total_chars // 3 + 1
        if estimated_tokens > MAX_CHAT_PROMPT_TOKENS:
            return (f"prompt exceeds approximate token limit of "
                    f"{MAX_CHAT_PROMPT_TOKENS}")
        return None

    def _stream(self, events: Iterator[str], token: CancellationToken, route: str) -> None:
        self.server.record_request(route, 200)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for event in events:
                self.wfile.write(event.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            token.cancel("client disconnected")  # stop generating for a client that is gone
        finally:
            close = getattr(events, "close", None)
            if close:
                close()


class OpenAIServer(AtlasHTTPServer):
    def __init__(self, address, handler_class, *, model_provider: Any, generate_fn: GenerateFn, **kw: Any):
        self.model_provider = model_provider
        self.generate_fn = generate_fn
        super().__init__(address, handler_class, **kw)


def create_openai_server(host: str = "127.0.0.1", port: int = 0, *, model_provider: Any, generate_fn: GenerateFn,
                         runtime_state: Any = "READY", max_body_bytes: int = DEFAULT_MAX_BODY_BYTES) -> OpenAIServer:
    """Build (not start) a server exposing /health,/ready,/metrics plus /v1/models and /v1/chat/completions."""
    return OpenAIServer((host, port), OpenAIHandler, model_provider=model_provider, generate_fn=generate_fn,
                        state_provider=runtime_state, max_body_bytes=max_body_bytes)
