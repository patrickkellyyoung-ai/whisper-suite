"""Ollama HTTP adapter for Whisper APEX (APEX-016)."""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities, ToolCall
from apex.providers.base import BaseProvider, ProviderConfig, ProviderError


class OllamaAdapter(BaseProvider):
    """Adapter for Ollama `/api/tags`, `/api/chat` and `/api/generate` routes."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", *,
                 timeout_s: float = 60.0, name: str = "ollama",
                 headers: dict[str, str] | None = None):
        super().__init__(name, ProviderConfig(name=name, base_url=base_url.rstrip("/"),
                                             timeout_s=timeout_s))
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.headers = dict(headers or {})

    def _request(self, path: str, payload: dict[str, Any] | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json", **self.headers}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers,
                          method="POST" if data is not None else "GET")
        try:
            return urlopen(request, timeout=self.timeout_s)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError("OLLAMA_HTTP_ERROR", f"Ollama returned HTTP {exc.code}: {detail}",
                                recoverable=exc.code >= 500, cause=str(exc.code)) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError("OLLAMA_UNAVAILABLE", f"Ollama request failed: {exc}",
                                recoverable=True, cause=str(exc)) from exc

    @staticmethod
    def _decode_object(raw: bytes) -> dict[str, Any]:
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("OLLAMA_INVALID_RESPONSE", "Ollama returned invalid JSON",
                                cause=str(exc)) from exc
        if not isinstance(value, dict):
            raise ProviderError("OLLAMA_INVALID_RESPONSE", "Ollama response must be a JSON object")
        if value.get("error"):
            raise ProviderError("OLLAMA_ERROR", str(value["error"]), recoverable=True)
        return value

    def list_models(self) -> list[dict[str, Any]]:
        with self._request("/api/tags") as response:
            body = self._decode_object(response.read())
        models = body.get("models")
        if not isinstance(models, list):
            raise ProviderError("OLLAMA_INVALID_RESPONSE", "`/api/tags` response has no models list")
        return [{**dict(item), "provider": self.name} for item in models
                if isinstance(item, dict) and item.get("name")]

    def capabilities(self, model: str) -> ProviderCapabilities:
        if not any(item.get("name") == model for item in self.list_models()):
            raise ProviderError("MODEL_NOT_FOUND", f"Ollama model {model!r} is not installed")
        return ProviderCapabilities(supports_streaming=True, supports_tools=True,
                                    supports_structured_output=True, is_local=True)

    @staticmethod
    def _message(message: ChatMessage) -> dict[str, Any]:
        result: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.name:
            result["name"] = message.name
        if message.tool_call_id:
            result["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            result["tool_calls"] = message.tool_calls
        return result

    @staticmethod
    def _options(temperature: float, max_tokens: int) -> dict[str, Any]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        return {"temperature": float(temperature), "num_predict": int(max_tokens)}

    def generate(self, model: str, messages: list[ChatMessage], *,
                 tools: list[dict[str, Any]] | None = None, temperature: float = 0.2,
                 max_tokens: int = 1024) -> GenerationResponse:
        payload: dict[str, Any] = {
            "model": model, "messages": [self._message(item) for item in messages],
            "stream": False, "options": self._options(temperature, max_tokens),
        }
        if tools:
            payload["tools"] = tools
        started = time.perf_counter()
        with self._request("/api/chat", payload) as response:
            body = self._decode_object(response.read())
        message = body.get("message") or {}
        if not isinstance(message, dict):
            raise ProviderError("OLLAMA_INVALID_RESPONSE", "chat response message must be an object")
        return self._generation(body, message, model, (time.perf_counter() - started) * 1000)

    def generate_text(self, model: str, prompt: str, *, temperature: float = 0.2,
                      max_tokens: int = 1024, system: str | None = None) -> GenerationResponse:
        payload: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False,
                                   "options": self._options(temperature, max_tokens)}
        if system:
            payload["system"] = system
        started = time.perf_counter()
        with self._request("/api/generate", payload) as response:
            body = self._decode_object(response.read())
        return GenerationResponse(content=str(body.get("response", "")),
                                  model=str(body.get("model", model)), provider=self.name,
                                  finish_reason="stop" if body.get("done", True) else "length",
                                  prompt_tokens=int(body.get("prompt_eval_count", 0)),
                                  completion_tokens=int(body.get("eval_count", 0)),
                                  latency_ms=(time.perf_counter() - started) * 1000)

    def _generation(self, body: dict[str, Any], message: dict[str, Any], model: str,
                    latency_ms: float) -> GenerationResponse:
        calls: list[ToolCall] = []
        for index, item in enumerate(message.get("tool_calls") or []):
            if not isinstance(item, dict):
                continue
            function = item.get("function") or {}
            if not isinstance(function, dict) or not function.get("name"):
                continue
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError as exc:
                    raise ProviderError("OLLAMA_INVALID_RESPONSE", "invalid tool-call arguments",
                                        cause=str(exc)) from exc
            if not isinstance(args, dict):
                raise ProviderError("OLLAMA_INVALID_RESPONSE", "tool-call arguments must be an object")
            calls.append(ToolCall(id=str(item.get("id") or f"call-{index}"),
                                  name=str(function["name"]), arguments=args))
        return GenerationResponse(
            content=str(message.get("content", "")), model=str(body.get("model", model)),
            provider=self.name, tool_calls=calls, finish_reason=str(body.get("done_reason", "stop")),
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)), latency_ms=latency_ms,
        )

    def stream_events(self, model: str, messages: list[ChatMessage], *,
                      tools: list[dict[str, Any]] | None = None, temperature: float = 0.2,
                      max_tokens: int = 1024) -> Iterator[dict[str, Any]]:
        """Yield decoded Ollama NDJSON frames, including tool calls and final stats."""
        payload: dict[str, Any] = {"model": model,
                                   "messages": [self._message(item) for item in messages],
                                   "stream": True,
                                   "options": self._options(temperature, max_tokens)}
        if tools:
            payload["tools"] = tools
        with self._request("/api/chat", payload) as response:
            for raw_line in response:
                line = raw_line.strip()
                if not line:
                    continue
                frame = self._decode_object(line)
                event: dict[str, Any] = {"content": ""}
                message = frame.get("message") or {}
                if isinstance(message, dict):
                    event["content"] = str(message.get("content", ""))
                    event["tool_calls"] = message.get("tool_calls") or []
                event["done"] = bool(frame.get("done", False))
                if "done_reason" in frame:
                    event["done_reason"] = frame["done_reason"]
                if "prompt_eval_count" in frame:
                    event["prompt_tokens"] = int(frame["prompt_eval_count"])
                if "eval_count" in frame:
                    event["completion_tokens"] = int(frame["eval_count"])
                yield event

    def stream(self, model: str, messages: list[ChatMessage], *,
               tools: list[dict[str, Any]] | None = None, temperature: float = 0.2,
               max_tokens: int = 1024) -> Iterator[str]:
        for event in self.stream_events(model, messages, tools=tools, temperature=temperature,
                                        max_tokens=max_tokens):
            if event.get("content"):
                yield event["content"]


__all__ = ["OllamaAdapter"]


def main() -> int:
    """Run a local socket smoke check of the Ollama tags contract."""
    class _SmokeHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            pass

        def do_GET(self):  # noqa: N802
            if self.path != "/api/tags":
                self.send_error(404)
                return
            body = json.dumps({"models": [{"name": "smoke-model:latest"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SmokeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        models = OllamaAdapter(f"http://127.0.0.1:{server.server_port}", timeout_s=2).list_models()
        if len(models) != 1 or models[0].get("name") != "smoke-model:latest":
            raise RuntimeError(f"unexpected tags response: {models!r}")
        print("APEX-016_OLLAMA_ADAPTER_OK")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
