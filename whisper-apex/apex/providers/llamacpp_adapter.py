"""llama.cpp server adapter (APEX-017).

Talks to llama-server on /health, /v1/models, /props, and
/v1/chat/completions. Streaming responses are OpenAI-style SSE.
"""
from __future__ import annotations

import json
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities
from apex.providers.base import BaseProvider, ProviderConfig, ProviderError


class LlamaCppAdapter(BaseProvider):
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        name: str = "llamacpp",
    ) -> None:
        super().__init__(
            name,
            ProviderConfig(name=name, base_url=base_url.rstrip("/"), api_key=api_key, timeout_s=timeout_s),
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _open(self, method: str, path: str, payload: dict[str, Any] | None = None):
        headers = {"Accept": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            return urlopen(request, timeout=self.timeout_s)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                "LLAMACPP_HTTP_ERROR",
                f"llama-server returned HTTP {exc.code}: {detail}",
                recoverable=exc.code >= 500,
                cause=str(exc.code),
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError(
                "LLAMACPP_UNAVAILABLE",
                f"llama-server request failed: {exc}",
                recoverable=True,
                cause=str(exc),
            ) from exc

    def _json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._open(method, path, payload) as response:
            raw = response.read()
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("LLAMACPP_INVALID_RESPONSE", "llama-server returned invalid JSON", cause=str(exc)) from exc
        if not isinstance(body, dict):
            raise ProviderError("LLAMACPP_INVALID_RESPONSE", "llama-server JSON response must be an object")
        return body

    def health(self) -> dict[str, Any]:
        body = self._json("GET", "/health")
        status = str(body.get("status", "")).lower()
        if status not in {"ok", "healthy"}:
            raise ProviderError("LLAMACPP_UNHEALTHY", f"llama-server health status is {status!r}")
        return body

    def props(self) -> dict[str, Any]:
        return self._json("GET", "/props")

    def list_models(self) -> list[dict[str, Any]]:
        body = self._json("GET", "/v1/models")
        data = body.get("data")
        if not isinstance(data, list):
            raise ProviderError("LLAMACPP_INVALID_RESPONSE", "/v1/models has no data list")
        models = []
        for item in data:
            if isinstance(item, dict):
                copied = dict(item)
                copied.setdefault("provider", self.name)
                models.append(copied)
        return models

    def capabilities(self, model: str) -> ProviderCapabilities:
        known = {item.get("id") for item in self.list_models()}
        if model not in known:
            raise ProviderError("MODEL_NOT_FOUND", f"llama-server model {model!r} is not loaded")
        ctx = 8192
        try:
            settings = self.props().get("default_generation_settings") or {}
            if isinstance(settings, dict) and settings.get("n_ctx"):
                ctx = int(settings["n_ctx"])
        except ProviderError:
            ctx = 8192
        return ProviderCapabilities(
            context_length=ctx,
            supports_streaming=True,
            supports_tools=False,
            is_local=True,
        )

    def _payload(self, model: str, messages: list[ChatMessage], *, temperature: float, max_tokens: int, stream: bool) -> dict[str, Any]:
        return {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }

    def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        del tools
        self.health()
        payload = self._payload(model, messages, temperature=temperature, max_tokens=max_tokens, stream=True)
        with self._open("POST", "/v1/chat/completions", payload) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ProviderError("LLAMACPP_INVALID_RESPONSE", "SSE event was not JSON", cause=str(exc)) from exc
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield str(piece)

    def generate(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> GenerationResponse:
        parts = list(self.stream(
            model, messages, tools=tools, temperature=temperature, max_tokens=max_tokens,
        ))
        content = "".join(parts)
        return GenerationResponse(
            content=content,
            model=model,
            provider=self.name,
            finish_reason="stop",
            completion_tokens=len(parts),
        )
