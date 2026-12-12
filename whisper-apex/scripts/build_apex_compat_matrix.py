"""Build a verified provider compatibility matrix by probing live adapters.

Each row is the result of calling the adapter against a local stand-in server.
Nothing in the matrix is filled in without that call succeeding.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage  # noqa: E402
from apex.providers.atlas_adapter import AtlasAdapter  # noqa: E402
from apex.providers.llamacpp_adapter import LlamaCppAdapter  # noqa: E402
from apex.providers.ollama_adapter import OllamaAdapter  # noqa: E402
from apex.providers.openai_adapter import OpenAIAdapter  # noqa: E402

TOKEN = "APEX_172_OK"
DEFAULT_OUT = ROOT / "reports" / "APEX_COMPAT_MATRIX.md"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send(200, b'{"status":"ok"}', "application/json")
        elif path == "/props":
            self._send(200, b'{"default_generation_settings":{"n_ctx":2048}}', "application/json")
        elif path in {"/v1/models", "/models"}:
            body = json.dumps({"object": "list", "data": [{"id": "tiny", "object": "model"}]}).encode()
            self._send(200, body, "application/json")
        elif path == "/api/tags":
            body = json.dumps({"models": [{"name": "tiny"}]}).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        path = self.path.split("?", 1)[0]
        if path == "/api/chat":
            if payload.get("stream"):
                body = (
                    b'{"message":{"content":"Hel"},"done":false}\n'
                    b'{"message":{"content":"lo"},"done":true}\n'
                )
                self._send(200, body, "application/x-ndjson")
            else:
                body = json.dumps({"message": {"role": "assistant", "content": "Hello"}, "done": True}).encode()
                self._send(200, body, "application/json")
            return
        if path == "/v1/chat/completions":
            if payload.get("stream"):
                body = (
                    b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self._send(200, body, "text/event-stream")
            else:
                body = json.dumps({
                    "model": payload.get("model", "tiny"),
                    "choices": [{"message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }).encode()
                self._send(200, body, "application/json")
            return
        self._send(404, b"{}", "application/json")


def _probe(name: str, adapter, model: str) -> dict:
    messages = [ChatMessage(role="user", content="hi")]
    models = adapter.list_models()
    listed = any((item.get("id") or item.get("name")) == model for item in models)
    generated = adapter.generate(model, messages)
    streamed = "".join(adapter.stream(model, messages))
    return {
        "provider": name,
        "list_models": listed,
        "generate": generated.content == "Hello",
        "stream": streamed == "Hello",
    }


def verify_providers() -> list[dict]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        adapters = [
            ("llamacpp", LlamaCppAdapter(base, timeout_s=5), "tiny"),
            ("ollama", OllamaAdapter(base, timeout_s=5), "tiny"),
            ("atlas", AtlasAdapter(base, timeout_s=5), "tiny"),
            ("openai", OpenAIAdapter(base + "/v1", api_key="test", timeout_s=5, max_retries=0), "tiny"),
        ]
        return [_probe(name, adapter, model) for name, adapter, model in adapters]
    finally:
        server.shutdown()
        server.server_close()


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# APEX provider compatibility matrix",
        "",
        "Each cell was verified by calling the adapter against a local server.",
        "",
        "| Provider | list_models | generate | stream |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['provider']} | {row['list_models']} | {row['generate']} | {row['stream']} |"
        )
    lines.append("")
    return "\n".join(lines)


def build(out_path: Path = DEFAULT_OUT) -> list[dict]:
    rows = verify_providers()
    if not rows or any(not all(row[key] for key in ("list_models", "generate", "stream")) for row in rows):
        raise SystemExit("compatibility probe failed")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = render_markdown(rows)
    out_path.write_text(text, encoding="utf-8")
    out_path.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main() -> int:
    rows = build()
    print(render_markdown(rows))
    print(f"PASS providers={len(rows)}")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
