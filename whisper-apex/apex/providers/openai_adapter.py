"""OpenAI-compatible cloud adapter for Whisper APEX (APEX-018).

One adapter for every endpoint that speaks the OpenAI Chat Completions wire
protocol - OpenAI, OpenRouter, DeepInfra, a Token Router gateway, and local
servers such as vLLM, llama.cpp ``llama-server`` or LM Studio:

* ``GET  {base}/models``            -> model list + capability metadata
* ``POST {base}/chat/completions``  -> completion, SSE stream, tool calls

Model selection
    ``default_model`` / :meth:`resolve_model` for a fixed choice, and
    :meth:`select_model` to pick from the live model list by preference order
    and constraints (tools, vision, minimum context, price).
Streaming
    Server-sent events are parsed strictly (comments and keep-alives ignored,
    ``[DONE]`` honoured, in-stream ``error`` objects raised). :meth:`stream`
    yields text; :meth:`stream_events` also carries reasoning text, aggregates
    fragmented tool-call deltas into complete :class:`ToolCall` objects and
    reports usage; a ``threading.Event`` aborts a stream and closes the socket.
Tool calling
    Requests carry OpenAI ``tools``; assistant tool calls and ``tool`` result
    messages are serialised in OpenAI form; responses are parsed into
    :class:`ToolCall` with JSON arguments validated - malformed arguments raise
    ``INVALID_TOOL_ARGUMENTS`` instead of being passed on.
Errors & resilience
    HTTP failures map to stable codes (AUTH_ERROR, RATE_LIMITED,
    MODEL_NOT_FOUND, CONTEXT_LENGTH_EXCEEDED, INSUFFICIENT_CREDITS,
    PROVIDER_UNAVAILABLE, ...). Rate limits, 5xx and connection failures are
    retried with ``Retry-After``/exponential backoff before any stream byte has
    been consumed.
Secrets
    The API key comes from the argument, the APEX :class:`SecretStore`
    (``secret://name``) or an environment variable; it is masked in ``repr``
    and scrubbed from every error message, and is never sent over plain HTTP to
    a non-local host unless explicitly allowed.

Pass token for the self-check: ``APEX-018 PASS``.
"""
from __future__ import annotations

import fnmatch
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities, ToolCall
from apex.providers.base import BaseProvider, ProviderConfig, ProviderError
from apex.providers.secrets import SecretStore, mask_secret, resolve_provider_key

__all__ = [
    "OpenAIAdapter",
    "OpenAIError",
    "PRESETS",
    "main",
]

PASS_TOKEN = "APEX-018 PASS"
USER_AGENT = "whisper-apex/1.0 (openai-adapter)"
VALID_ROLES = ("system", "developer", "user", "assistant", "tool")
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_PAYLOAD_KEYS = frozenset({"model", "messages", "stream", "tools"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

# name -> (base_url or None when it must be supplied, api-key env var)
PRESETS: dict = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
    "tokenrouter": (None, "TOKEN_ROUTER_API_KEY"),   # a gateway you host: base_url is mandatory
    "vllm": ("http://127.0.0.1:8000/v1", "VLLM_API_KEY"),
    "llamacpp": ("http://127.0.0.1:8080/v1", "LLAMA_API_KEY"),
    "lmstudio": ("http://127.0.0.1:1234/v1", "LMSTUDIO_API_KEY"),
}


class OpenAIError(ProviderError):
    """ProviderError carrying the HTTP status and any server-provided detail."""

    def __init__(self, code: str, message: str, *, recoverable: bool = False, cause: Optional[str] = None,
                 status: Optional[int] = None, retry_after: Optional[float] = None,
                 error_type: Optional[str] = None):
        super().__init__(code, message, recoverable=recoverable, cause=cause)
        self.status = status
        self.retry_after = retry_after
        self.error_type = error_type


def _is_local(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS or host.endswith(".localhost")


class OpenAIAdapter(BaseProvider):
    """ModelProvider for any OpenAI-compatible Chat Completions endpoint."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, *, name: str = "openai",
                 default_model: Optional[str] = None, timeout_s: float = 60.0, max_retries: int = 2,
                 retry_backoff_s: float = 0.5, max_backoff_s: float = 30.0,
                 headers: Optional[Mapping[str, str]] = None, model_cache_ttl_s: float = 300.0,
                 max_tokens_param: str = "max_tokens", stream_usage: bool = True,
                 allow_insecure: bool = False, require_auth: Optional[bool] = None,
                 sleep: Callable[[float], None] = time.sleep):
        if not isinstance(base_url, str) or urlparse(base_url).scheme not in ("http", "https") \
                or not urlparse(base_url).netloc:
            raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
        if max_tokens_param not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("max_tokens_param must be 'max_tokens' or 'max_completion_tokens'")
        for label, value, lo in (("timeout_s", timeout_s, 0), ("retry_backoff_s", retry_backoff_s, 0),
                                 ("max_backoff_s", max_backoff_s, 0), ("model_cache_ttl_s", model_cache_ttl_s, 0)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < lo or (label == "timeout_s" and value == 0):
                raise ValueError(f"{label} must be a {'positive' if label == 'timeout_s' else 'non-negative'} number")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        base_url = base_url.rstrip("/")
        self._local = _is_local(base_url)
        if urlparse(base_url).scheme == "http" and not self._local and api_key and not allow_insecure:
            raise OpenAIError("INSECURE_ENDPOINT", "refusing to send an API key over plain http to a non-local host "
                              "(pass allow_insecure=True to override)")
        super().__init__(name, ProviderConfig(name=name, base_url=base_url, api_key=None, timeout_s=float(timeout_s),
                                             max_retries=max_retries))
        self.base_url = base_url
        self._api_key = api_key or None
        self.default_model = default_model
        self.timeout_s = float(timeout_s)
        self.max_retries = max_retries
        self.retry_backoff_s = float(retry_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.model_cache_ttl_s = float(model_cache_ttl_s)
        self.max_tokens_param = max_tokens_param
        self.stream_usage = bool(stream_usage)
        self.require_auth = (not self._local) if require_auth is None else bool(require_auth)
        self.extra_headers = dict(headers or {})
        self._sleep = sleep
        self._models_cache: Optional[tuple] = None
        self._models_lock = threading.Lock()

    # ------------------------------------------------------------ construction
    @classmethod
    def from_preset(cls, preset: str, *, api_key: Optional[str] = None, base_url: Optional[str] = None,
                    env: Optional[Mapping[str, str]] = None, **kwargs: Any) -> "OpenAIAdapter":
        """Build an adapter for a known provider; the key falls back to its env var."""
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        default_url, env_var = PRESETS[preset]
        url = base_url or default_url
        if not url:
            raise ValueError(f"preset {preset!r} has no default endpoint: pass base_url=")
        env = os.environ if env is None else env
        key = api_key or env.get(env_var) or None
        kwargs.setdefault("name", preset)
        return cls(url, key, **kwargs)

    @classmethod
    def from_config(cls, config: Any, store: Optional[SecretStore] = None, **kwargs: Any) -> "OpenAIAdapter":
        """Build from a ProviderConfig-like object; ``secret://name`` keys resolve through ``store``."""
        key = resolve_provider_key(config, store) if store is not None else getattr(config, "api_key", None)
        if isinstance(key, str) and key.startswith("secret://"):
            raise OpenAIError("AUTH_MISSING", f"api key reference {key!r} needs a SecretStore")
        base_url = getattr(config, "base_url", None) or (config.get("base_url") if isinstance(config, dict) else None)
        name = getattr(config, "name", None) or (config.get("name") if isinstance(config, dict) else None) or "openai"
        kwargs.setdefault("name", name)
        if hasattr(config, "timeout_s"):
            kwargs.setdefault("timeout_s", config.timeout_s)
        if hasattr(config, "max_retries"):
            kwargs.setdefault("max_retries", config.max_retries)
        return cls(base_url or "", key, **kwargs)

    def __repr__(self) -> str:
        key = mask_secret(self._api_key) if self._api_key else "none"
        return f"OpenAIAdapter(name={self.name!r}, base_url={self.base_url!r}, api_key={key})"

    # ---------------------------------------------------------------- plumbing
    def _scrub(self, text: str) -> str:
        return text.replace(self._api_key, "***") if self._api_key and self._api_key in text else text

    def _headers(self, *, has_body: bool, stream: bool) -> dict:
        if self.require_auth and not self._api_key:
            raise OpenAIError("AUTH_MISSING", f"provider {self.name!r} requires an API key and none was configured")
        headers = {"Accept": "text/event-stream" if stream else "application/json", "User-Agent": USER_AGENT}
        if has_body:
            headers["Content-Type"] = "application/json"
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        headers.update(self.extra_headers)
        return headers

    @staticmethod
    def _parse_error_body(raw: str) -> tuple:
        """-> (message, error_type, error_code) from the common OpenAI/OpenRouter error shapes."""
        try:
            body = json.loads(raw)
        except (ValueError, TypeError):
            return raw.strip()[:500] or "no error detail", None, None
        err = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or json.dumps(err)[:500]
            return str(msg), err.get("type"), err.get("code")
        return str(err)[:500], None, None

    def _http_error(self, status: int, raw: str, retry_after: Optional[float]) -> OpenAIError:
        message, etype, ecode = self._parse_error_body(raw)
        message = self._scrub(message)
        low = f"{message} {etype} {ecode}".lower()
        if status in (401, 403):
            code, rec = "AUTH_ERROR", False
        elif status == 402:
            code, rec = "INSUFFICIENT_CREDITS", False
        elif status == 404 or "model_not_found" in low or ("model" in low and "does not exist" in low):
            code, rec = ("MODEL_NOT_FOUND" if "model" in low or status == 404 else "NOT_FOUND"), False
        elif status == 429:
            code, rec = "RATE_LIMITED", True
        elif "context_length" in low or "maximum context length" in low or "too many tokens" in low:
            code, rec = "CONTEXT_LENGTH_EXCEEDED", False
        elif status == 408:
            code, rec = "TIMEOUT", True
        elif status >= 500:
            code, rec = "PROVIDER_UNAVAILABLE", True
        else:
            code, rec = "INVALID_REQUEST", False
        return OpenAIError(code, f"{self.name} returned HTTP {status}: {message}", recoverable=rec,
                           cause=f"http {status}", status=status, retry_after=retry_after, error_type=etype)

    def _open(self, path: str, payload: Optional[dict] = None, *, stream: bool = False):
        """Open a request with retries on 429/5xx/connection errors; returns the live response."""
        url = self.base_url + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        attempt = 0
        while True:
            request = Request(url, data=data, headers=self._headers(has_body=data is not None, stream=stream),
                              method="POST" if data is not None else "GET")
            try:
                return urlopen(request, timeout=self.timeout_s)
            except HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                retry_after = None
                header = exc.headers.get("Retry-After") if exc.headers else None
                if header:
                    try:
                        retry_after = max(0.0, float(header))
                    except ValueError:
                        retry_after = None
                error = self._http_error(exc.code, raw, retry_after)
                if exc.code in RETRYABLE_STATUS and attempt < self.max_retries:
                    self._pause(attempt, retry_after)
                    attempt += 1
                    continue
                raise error from exc
            except (URLError, TimeoutError, ConnectionError, OSError) as exc:
                if attempt < self.max_retries:
                    self._pause(attempt, None)
                    attempt += 1
                    continue
                raise OpenAIError("PROVIDER_UNAVAILABLE", self._scrub(f"{self.name} request failed: {exc}"),
                                  recoverable=True, cause=self._scrub(str(exc))) from exc

    def _pause(self, attempt: int, retry_after: Optional[float]) -> None:
        delay = retry_after if retry_after is not None else self.retry_backoff_s * (2 ** attempt)
        self._sleep(min(delay, self.max_backoff_s))

    def _json(self, path: str, payload: Optional[dict] = None) -> dict:
        with self._open(path, payload) as response:
            raw = response.read()
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise OpenAIError("INVALID_RESPONSE", f"{self.name} returned invalid JSON", cause=str(exc)) from exc
        if not isinstance(body, dict):
            raise OpenAIError("INVALID_RESPONSE", f"{self.name} response must be a JSON object")
        if body.get("error"):
            message, etype, _ = self._parse_error_body(json.dumps(body))
            raise OpenAIError("PROVIDER_ERROR", self._scrub(f"{self.name} error: {message}"), recoverable=True,
                              error_type=etype)
        return body

    # ------------------------------------------------------------------ models
    def list_models(self, *, refresh: bool = False) -> list:
        now = time.monotonic()
        with self._models_lock:
            if not refresh and self._models_cache and now - self._models_cache[0] < self.model_cache_ttl_s:
                return [dict(m) for m in self._models_cache[1]]
        body = self._json("/models")
        items = body.get("data")
        if not isinstance(items, list):
            raise OpenAIError("INVALID_RESPONSE", f"`/models` response from {self.name} has no `data` list")
        models = [self._normalise_model(item) for item in items if isinstance(item, dict) and item.get("id")]
        with self._models_lock:
            self._models_cache = (now, models)
        return [dict(m) for m in models]

    def _normalise_model(self, item: dict) -> dict:
        def number(*keys: str) -> Optional[int]:
            for key in keys:
                v = item.get(key)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    return int(v)
            return None

        arch = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
        params = item.get("supported_parameters")
        modalities = arch.get("input_modalities") or item.get("input_modalities") or []
        pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
        price: dict = {}
        for key in ("prompt", "completion"):
            try:
                price[key] = float(pricing[key])
            except (KeyError, TypeError, ValueError):
                pass
        return {
            "id": str(item["id"]), "name": str(item["id"]), "provider": self.name,
            "owned_by": item.get("owned_by"),
            "context_length": number("context_length", "context_window", "max_model_len", "max_context_length"),
            "supports_tools": ("tools" in params) if isinstance(params, list) else None,
            "supports_structured_output": (any(p in params for p in ("response_format", "structured_outputs"))
                                           if isinstance(params, list) else None),
            "supports_vision": ("image" in modalities) if isinstance(modalities, list) and modalities else None,
            "pricing": price,
        }

    def _entry(self, model: str) -> dict:
        for entry in self.list_models():
            if entry["id"] == model:
                return entry
        raise OpenAIError("MODEL_NOT_FOUND", f"model {model!r} is not offered by {self.name}", status=404)

    def capabilities(self, model: str) -> ProviderCapabilities:
        entry = self._entry(model)
        tools = entry["supports_tools"]
        return ProviderCapabilities(
            context_length=entry["context_length"] or 8192, supports_streaming=True,
            supports_tools=True if tools is None else tools,
            supports_structured_output=bool(entry["supports_structured_output"]),
            supports_vision=bool(entry["supports_vision"]), is_local=self._local)

    def resolve_model(self, model: Optional[str] = None) -> str:
        """The explicit model, else ``default_model``; never guesses."""
        chosen = model or self.default_model
        if not chosen or not isinstance(chosen, str):
            raise OpenAIError("MODEL_REQUIRED", "no model given and no default_model configured")
        return chosen

    def select_model(self, preferred: Sequence[str] = (), *, require_tools: bool = False,
                     require_vision: bool = False, min_context: int = 0) -> str:
        """Pick a model from the live list: first matching ``preferred`` pattern, else the cheapest/first fit.

        ``preferred`` entries are exact ids or ``fnmatch`` patterns, tried in order. A model
        with unknown capability metadata is accepted for ``require_tools`` (most chat models
        support tools) but rejected for ``require_vision``/``min_context`` only when it
        *declares* otherwise.
        """
        def fits(m: dict) -> bool:
            if require_tools and m["supports_tools"] is False:
                return False
            if require_vision and not m["supports_vision"]:
                return False
            if min_context and (m["context_length"] or 0) < min_context:
                return False
            return True

        candidates = [m for m in self.list_models() if fits(m)]
        for pattern in preferred:
            for m in candidates:
                if m["id"] == pattern or fnmatch.fnmatchcase(m["id"], pattern):
                    return m["id"]
        if self.default_model and any(m["id"] == self.default_model for m in candidates):
            return self.default_model
        if not candidates:
            raise OpenAIError("NO_MODEL_AVAILABLE", f"{self.name} offers no model satisfying the requirements")

        def cost(m: dict) -> tuple:
            p = m["pricing"]
            total = p.get("prompt", float("inf")) + p.get("completion", float("inf")) if p else float("inf")
            return (total, m["id"])
        return min(candidates, key=cost)["id"]

    # --------------------------------------------------------------- messages
    @staticmethod
    def _tool_call_payload(call: Any, index: int) -> dict:
        if isinstance(call, ToolCall):
            call = {"id": call.id, "name": call.name, "arguments": call.arguments}
        if not isinstance(call, dict):
            raise ValueError(f"tool call #{index} must be a dict or ToolCall, got {type(call).__name__}")
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = fn.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"tool call #{index} has no function name")
        args = fn.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {})
        return {"id": str(call.get("id") or f"call_{index}"), "type": "function",
                "function": {"name": name, "arguments": args}}

    @classmethod
    def _message(cls, message: ChatMessage) -> dict:
        if message.role not in VALID_ROLES:
            raise ValueError(f"unsupported message role {message.role!r}; expected one of {VALID_ROLES}")
        out: dict = {"role": message.role}
        if message.role == "tool":
            if not message.tool_call_id:
                raise ValueError("a tool message needs tool_call_id")
            out["tool_call_id"] = message.tool_call_id
        if message.name:
            out["name"] = message.name
        if message.tool_calls:
            if message.role != "assistant":
                raise ValueError("only assistant messages may carry tool_calls")
            out["tool_calls"] = [cls._tool_call_payload(c, i) for i, c in enumerate(message.tool_calls)]
            out["content"] = message.content or None
        else:
            out["content"] = message.content
        return out

    def _payload(self, model: Optional[str], messages: Sequence[ChatMessage], tools: Optional[list],
                 temperature: float, max_tokens: int, stream: bool, extra: Optional[Mapping[str, Any]]) -> dict:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be a number in [0, 2]")
        if not messages:
            raise ValueError("messages must not be empty")
        payload: dict = {"model": self.resolve_model(model), "messages": [self._message(m) for m in messages],
                         "temperature": float(temperature), self.max_tokens_param: max_tokens, "stream": stream}
        if tools:
            payload["tools"] = list(tools)
        if stream and self.stream_usage:
            payload["stream_options"] = {"include_usage": True}
        if extra:
            clash = _RESERVED_PAYLOAD_KEYS & set(extra)
            if clash:
                raise ValueError(f"extra may not override {sorted(clash)}")
            payload.update(extra)
        return payload

    # --------------------------------------------------------------- responses
    def _parse_tool_calls(self, raw_calls: Any) -> list:
        calls = []
        for i, item in enumerate(raw_calls or []):
            fn = item.get("function") if isinstance(item, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                raise OpenAIError("INVALID_RESPONSE", f"tool call #{i} has no function name")
            calls.append(ToolCall(id=str(item.get("id") or f"call-{i}"), name=str(fn["name"]),
                                  arguments=self._arguments(fn.get("arguments"), str(fn["name"]))))
        return calls

    @staticmethod
    def _arguments(raw: Any, name: str) -> dict:
        if raw is None or raw == "":
            return {}
        if isinstance(raw, dict):
            return raw
        try:
            value = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise OpenAIError("INVALID_TOOL_ARGUMENTS", f"tool {name!r} arguments are not valid JSON",
                              cause=str(exc)) from exc
        if not isinstance(value, dict):
            raise OpenAIError("INVALID_TOOL_ARGUMENTS", f"tool {name!r} arguments must be a JSON object")
        return value

    def generate(self, model: str, messages: list, *, tools: Optional[list] = None, temperature: float = 0.2,
                 max_tokens: int = 1024, extra: Optional[Mapping[str, Any]] = None) -> GenerationResponse:
        payload = self._payload(model, messages, tools, temperature, max_tokens, False, extra)
        started = time.perf_counter()
        body = self._json("/chat/completions", payload)
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OpenAIError("INVALID_RESPONSE", f"{self.name} response has no choices")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return GenerationResponse(
            content=str(message.get("content") or ""), model=str(body.get("model") or payload["model"]),
            provider=self.name, tool_calls=self._parse_tool_calls(message.get("tool_calls")),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0), completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=(time.perf_counter() - started) * 1000)

    # --------------------------------------------------------------- streaming
    def _sse(self, response: Any, cancel: Optional[threading.Event]) -> Iterator[Optional[dict]]:
        """Yield decoded ``data:`` JSON objects; ``None`` signals cancellation. Stops at ``[DONE]``."""
        for raw in response:
            if cancel is not None and cancel.is_set():
                yield None
                return
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue  # blank separators, comments/keep-alives, event:/id:/retry: fields
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                obj = json.loads(data)
            except ValueError as exc:
                raise OpenAIError("INVALID_RESPONSE", f"{self.name} sent a malformed stream frame",
                                  cause=str(exc)) from exc
            if not isinstance(obj, dict):
                raise OpenAIError("INVALID_RESPONSE", f"{self.name} stream frame must be a JSON object")
            if obj.get("error"):
                message, etype, _ = self._parse_error_body(json.dumps(obj))
                raise OpenAIError("STREAM_ERROR", self._scrub(f"{self.name} stream error: {message}"),
                                  recoverable=True, error_type=etype)
            yield obj

    def stream_events(self, model: str, messages: list, *, tools: Optional[list] = None,
                      temperature: float = 0.2, max_tokens: int = 1024, extra: Optional[Mapping[str, Any]] = None,
                      cancel: Optional[threading.Event] = None) -> Iterator[dict]:
        """Yield ``{"content", "reasoning", "done"}`` events; the last one has the aggregated tool calls and usage."""
        payload = self._payload(model, messages, tools, temperature, max_tokens, True, extra)
        pending: dict = {}      # index -> {"id", "name", "arguments"}
        finish: Optional[str] = None
        usage: dict = {}
        model_name = payload["model"]
        cancelled = False
        response = self._open("/chat/completions", payload, stream=True)
        try:
            for obj in self._sse(response, cancel):
                if obj is None:
                    cancelled = True
                    break
                model_name = str(obj.get("model") or model_name)
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                    for frag in delta.get("tool_calls") or []:
                        if not isinstance(frag, dict):
                            continue
                        slot = pending.setdefault(frag.get("index", len(pending)),
                                                  {"id": None, "name": "", "arguments": ""})
                        fn = frag.get("function") if isinstance(frag.get("function"), dict) else {}
                        slot["id"] = frag.get("id") or slot["id"]
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                    text = delta.get("content") or ""
                    reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if text or reasoning:
                        yield {"content": text, "reasoning": reasoning, "done": False}
                    if choice.get("finish_reason"):
                        finish = str(choice["finish_reason"])
        finally:
            response.close()
        calls = []
        for i, key in enumerate(sorted(pending, key=lambda k: (not isinstance(k, int), k))):
            slot = pending[key]
            if not slot["name"]:
                raise OpenAIError("INVALID_RESPONSE", f"streamed tool call #{i} has no function name")
            calls.append(ToolCall(id=str(slot["id"] or f"call-{i}"), name=slot["name"],
                                  arguments=self._arguments(slot["arguments"], slot["name"])))
        yield {"content": "", "reasoning": "", "done": True, "model": model_name, "tool_calls": calls,
               "finish_reason": "cancelled" if cancelled else (finish or "stop"),
               "prompt_tokens": int(usage.get("prompt_tokens") or 0),
               "completion_tokens": int(usage.get("completion_tokens") or 0)}

    def stream(self, model: str, messages: list, *, tools: Optional[list] = None, temperature: float = 0.2,
               max_tokens: int = 1024, extra: Optional[Mapping[str, Any]] = None,
               cancel: Optional[threading.Event] = None) -> Iterator[str]:
        for event in self.stream_events(model, messages, tools=tools, temperature=temperature,
                                        max_tokens=max_tokens, extra=extra, cancel=cancel):
            if event["content"]:
                yield event["content"]

    def stream_response(self, model: str, messages: list, *, tools: Optional[list] = None,
                        temperature: float = 0.2, max_tokens: int = 1024, extra: Optional[Mapping[str, Any]] = None,
                        cancel: Optional[threading.Event] = None) -> GenerationResponse:
        """Consume a stream and return it as one :class:`GenerationResponse`."""
        started = time.perf_counter()
        parts: list = []
        final: dict = {}
        for event in self.stream_events(model, messages, tools=tools, temperature=temperature,
                                        max_tokens=max_tokens, extra=extra, cancel=cancel):
            if event["done"]:
                final = event
            else:
                parts.append(event["content"])
        return GenerationResponse(content="".join(parts), model=final.get("model", model), provider=self.name,
                                  tool_calls=final.get("tool_calls", []), finish_reason=final.get("finish_reason", "stop"),
                                  prompt_tokens=final.get("prompt_tokens", 0),
                                  completion_tokens=final.get("completion_tokens", 0),
                                  latency_ms=(time.perf_counter() - started) * 1000)


# --------------------------------------------------------------------------- self-check
def main() -> int:
    """Local socket self-check: list models, generate, stream - against a throwaway OpenAI-style server."""
    access_log: list = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep stderr quiet but record every request
            access_log.append(fmt % args)

        def _send(self, body: dict) -> None:
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            self._send({"data": [{"id": "smoke-model", "context_length": 4096}]})

        def do_POST(self):  # noqa: N802
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if not req.get("stream"):
                return self._send({"model": req["model"], "choices": [{"message": {"content": "pong"},
                                                                       "finish_reason": "stop"}],
                                   "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("po", "ng"):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = OpenAIAdapter(f"http://127.0.0.1:{server.server_port}/v1", default_model="smoke-model",
                                timeout_s=5, max_retries=0)
        msgs = [ChatMessage("user", "ping")]
        ok = (adapter.list_models()[0]["id"] == "smoke-model"
              and adapter.generate("smoke-model", msgs).content == "pong"
              and "".join(adapter.stream("smoke-model", msgs)) == "pong")
        if not ok or len(access_log) < 3:  # models + generate + stream must all have hit the server
            return 1
        print(PASS_TOKEN)
        return 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
