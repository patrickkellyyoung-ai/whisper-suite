"""HTTP adapter for a local Whisper ATLAS server (APEX-011)."""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities
from apex.providers.base import BaseProvider, ProviderConfig, ProviderError


class AtlasAdapter(BaseProvider):
    """Connect to ATLAS's OpenAI-compatible API and its `/v1/atlas/*` routes.

    The default endpoint is the local ATLAS API on port 11435. Network access
    is only performed when a method is called, which keeps construction safe
    and makes the adapter straightforward to exercise against a test server.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:11435", *,
                 api_key: str | None = None, timeout_s: float = 30.0,
                 name: str = "atlas", headers: dict[str, str] | None = None):
        super().__init__(name, ProviderConfig(name=name, base_url=base_url.rstrip("/"),
                                             api_key=api_key, timeout_s=timeout_s))
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.headers = dict(headers or {})

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None,
                      *, query: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.base_url + path
        if query:
            url += "?" + urlencode({k: v for k, v in query.items() if v is not None})
        headers = {"Accept": "application/json", **self.headers}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError("ATLAS_HTTP_ERROR", f"ATLAS returned HTTP {exc.code}: {detail}",
                                recoverable=exc.code >= 500, cause=str(exc.code)) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError("ATLAS_UNAVAILABLE", f"ATLAS request failed: {exc}",
                                recoverable=True, cause=str(exc)) from exc
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("ATLAS_INVALID_RESPONSE", "ATLAS returned invalid JSON",
                                cause=str(exc)) from exc
        if not isinstance(decoded, dict):
            raise ProviderError("ATLAS_INVALID_RESPONSE", "ATLAS JSON response must be an object")
        return decoded

    def list_models(self) -> list[dict[str, Any]]:
        body = self._request_json("GET", "/v1/models")
        models = body.get("data")
        if not isinstance(models, list):
            raise ProviderError("ATLAS_INVALID_RESPONSE", "`/v1/models` response has no data list")
        return [dict(model, provider=self.name) for model in models if isinstance(model, dict)]

    def capabilities(self, model: str) -> ProviderCapabilities:
        if not any(item.get("id") == model for item in self.list_models()):
            raise ProviderError("MODEL_NOT_FOUND", f"ATLAS model {model!r} is not registered")
        return ProviderCapabilities(supports_streaming=True, supports_tools=True,
                                    supports_structured_output=True, is_local=True)

    def generate(self, model: str, messages: list[ChatMessage], *,
                 tools: list[dict[str, Any]] | None = None, temperature: float = 0.2,
                 max_tokens: int = 1024) -> GenerationResponse:
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        started = time.perf_counter()
        body = self._request_json("POST", "/v1/chat/completions", payload)
        try:
            choice = body["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            usage = body.get("usage") or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("ATLAS_INVALID_RESPONSE", "invalid chat completion response",
                                cause=str(exc)) from exc
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError as exc:
                raise ProviderError("ATLAS_INVALID_RESPONSE", "invalid tool-call arguments",
                                    cause=str(exc)) from exc
            from apex.contracts import ToolCall
            calls.append(ToolCall(id=str(call.get("id", "")),
                                  name=str(function.get("name", "")),
                                  arguments=arguments))
        return GenerationResponse(
            content=str(content), model=str(body.get("model", model)), provider=self.name,
            tool_calls=calls, finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def stream(self, model: str, messages: list[ChatMessage], *,
               tools: list[dict[str, Any]] | None = None, temperature: float = 0.2,
               max_tokens: int = 1024) -> Iterator[str]:
        # ATLAS supports SSE, but this adapter intentionally uses the stable
        # JSON contract here so callers still receive a proper response if a
        # server or proxy does not preserve event-stream framing.
        response = self.generate(model, messages, tools=tools, temperature=temperature,
                                 max_tokens=max_tokens)
        if response.content:
            yield response.content

    def atlas_get(self, endpoint: str, *, query: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET an ATLAS-specific API route, e.g. `/v1/atlas/hardware`."""
        path = self._atlas_path(endpoint)
        return self._request_json("GET", path, query=query)

    def atlas_post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST an ATLAS-specific API route such as discover or register."""
        return self._request_json("POST", self._atlas_path(endpoint), payload)

    def inspect_model(self, model_id: str) -> dict[str, Any]:
        return self.atlas_get(f"models/{quote(model_id, safe='')}/inspect")

    def load_model(self, model_id: str, *, device: str | None = None) -> dict[str, Any]:
        payload = {"device": device} if device else {}
        return self._request_json("POST", self._atlas_path(f"models/{quote(model_id, safe='')}/load"), payload)

    def unload_model(self, model_id: str) -> dict[str, Any]:
        return self._request_json("POST", self._atlas_path(f"models/{quote(model_id, safe='')}/unload"), {})

    @staticmethod
    def _atlas_path(endpoint: str) -> str:
        clean = endpoint.strip().lstrip("/")
        if clean.startswith("v1/atlas/"):
            return "/" + clean
        if clean.startswith("atlas/"):
            clean = clean[len("atlas/"):]
        return "/v1/atlas/" + clean


__all__ = ["AtlasAdapter"]


def main() -> int:
    """Exercise the JSON model-list contract over a real local HTTP socket."""
    class _SmokeHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            pass

        def do_GET(self):  # noqa: N802
            if self.path != "/v1/models":
                self.send_error(404)
                return
            body = json.dumps({"object": "list", "data": [{"id": "smoke-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SmokeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = AtlasAdapter(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        models = adapter.list_models()
        if len(models) != 1 or models[0].get("id") != "smoke-model":
            raise RuntimeError(f"unexpected model-list response: {models!r}")
        print("APEX-011_ATLAS_ADAPTER_OK")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
