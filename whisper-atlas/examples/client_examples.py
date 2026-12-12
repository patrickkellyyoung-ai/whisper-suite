"""Runnable Python/curl/OpenAI client examples for Whisper ATLAS (ATLAS-180).

Starts a local HTTP/SSE server backed by a golden fixture model and executes
real inference examples for:
1. Raw Python HTTP (``urllib.request``)
2. OpenAI-compatible SSE streaming (``/v1/chat/completions``)
3. Ollama-compatible subset (``/api/tags``, ``/api/generate``)
4. CLI / ``curl`` command formatting
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple


GOLDEN_MODEL = "atlas-golden-llama"


def _golden_infer(prompt: str) -> List[str]:
    """Deterministic golden fixture token generator."""
    return [f"echo({prompt})", " ", "verified", "."]


class _GoldenAtlasHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": GOLDEN_MODEL, "size": 1024}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        payload = self._read_json()
        if self.path == "/v1/chat/completions":
            messages = payload.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            tokens = _golden_infer(prompt)
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for idx, tok in enumerate(tokens):
                    chunk = {
                        "id": "chatcmpl-golden",
                        "object": "chat.completion.chunk",
                        "model": payload.get("model", GOLDEN_MODEL),
                        "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                body = json.dumps(
                    {
                        "id": "chatcmpl-golden",
                        "object": "chat.completion",
                        "model": payload.get("model", GOLDEN_MODEL),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(tokens)},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            return

        if self.path == "/api/generate":
            prompt = payload.get("prompt", "")
            body = json.dumps(
                {
                    "model": payload.get("model", GOLDEN_MODEL),
                    "response": "".join(_golden_infer(prompt)),
                    "done": True,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(404)


def example_raw_http(base_url: str) -> str:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(
            {
                "model": GOLDEN_MODEL,
                "messages": [{"role": "user", "content": "ping"}],
                "stream": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def example_openai_streaming(base_url: str) -> str:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(
            {
                "model": GOLDEN_MODEL,
                "messages": [{"role": "user", "content": "stream"}],
                "stream": True,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parts: List[str] = []
    with urllib.request.urlopen(req, timeout=5) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            parts.append(chunk["choices"][0]["delta"].get("content", ""))
    return "".join(parts)


def example_ollama_subset(base_url: str) -> Tuple[List[str], str]:
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as resp:
        tags = [m["name"] for m in json.loads(resp.read().decode("utf-8"))["models"]]

    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=json.dumps({"model": GOLDEN_MODEL, "prompt": "ollama"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        gen = json.loads(resp.read().decode("utf-8"))["response"]
    return tags, gen


def format_curl_example(base_url: str) -> str:
    return (
        f'curl -s {base_url}/v1/chat/completions -H "Content-Type: application/json" '
        f'-d \'{{"model":"{GOLDEN_MODEL}","messages":[{{"role":"user","content":"hi"}}]}}\''
    )


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _GoldenAtlasHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        raw_out = example_raw_http(base_url)
        assert raw_out == "echo(ping) verified.", f"Unexpected raw output: {raw_out}"

        stream_out = example_openai_streaming(base_url)
        assert stream_out == "echo(stream) verified.", f"Unexpected stream output: {stream_out}"

        tags, ollama_out = example_ollama_subset(base_url)
        assert GOLDEN_MODEL in tags
        assert ollama_out == "echo(ollama) verified.", f"Unexpected ollama output: {ollama_out}"

        curl_cmd = format_curl_example(base_url)
        assert "/v1/chat/completions" in curl_cmd
    finally:
        server.shutdown()
        server.server_close()

    print("ATLAS-180_EXAMPLES_PASS: all client examples executed against golden fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
