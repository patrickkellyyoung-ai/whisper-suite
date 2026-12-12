"""ATLAS-167: OpenAI-compatible model routes (`GET /v1/models`).

Builds the OpenAI model-list schema from registered models:

```json
{"object": "list", "data": [
  {"id": "golden-llama", "object": "model", "created": 1765500000, "owned_by": "atlas"}
]}
```

Model sources are duck-typed so the route works against the real
`atlas.registry.ModelRegistry` (``list_models()`` -> `RegisteredModel`
rows, surfaced under their human alias) as well as plain lists, dicts,
objects with ``id``/``alias``/``model_id``/``name``, or zero-arg
callables returning any of those. `created` is taken from an explicit
epoch/datetime/ISO-8601 `registered_at` when available, else the
injected/current time. Duplicate ids are an explicit `ValueError`,
never silently merged.

`handle_models_route(method, path, provider)` is transport-agnostic:
it returns `(status, payload)` for `/v1/models` and
`/v1/models/{id}`, and `None` for any other path so a host router can
delegate. Retrieval misses use the OpenAI error shape with
``code: "model_not_found"``.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from urllib.parse import unquote

DEFAULT_OWNED_BY = "atlas"
MODELS_PATH = "/v1/models"


def _field(obj, *names):
    for name in names:
        if isinstance(obj, dict):
            if obj.get(name) not in (None, ""):
                return obj.get(name)
        elif getattr(obj, name, None) not in (None, ""):
            return getattr(obj, name)
    return None


def _created_epoch(value, fallback: int) -> int:
    if value is None:
        return fallback
    if isinstance(value, bool):
        return fallback
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return fallback
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    return fallback


def collect_models(source) -> list:
    """Normalize a provider (registry/list/callable/object) to a list."""
    if source is None:
        return []
    list_models = getattr(source, "list_models", None)
    if callable(list_models):
        return list(list_models())
    if callable(source):
        return collect_models(source())
    models_attr = getattr(source, "models", None)
    if models_attr is not None:
        return collect_models(models_attr() if callable(models_attr) else models_attr)
    if isinstance(source, dict):
        # A single model mapping vs a registry-style {"models": [...]}.
        if isinstance(source.get("models"), list):
            return list(source["models"])
        return [source]
    if isinstance(source, (list, tuple)):
        return list(source)
    # A single model-like object.
    if _field(source, "id", "alias", "model_id", "name") is not None:
        return [source]
    try:
        return list(source)
    except TypeError:
        return []


def normalize_model(obj, *, now: int | None = None,
                    default_owned_by: str = DEFAULT_OWNED_BY) -> dict:
    """One registered model -> one OpenAI model object (exact keys)."""
    fallback_now = int(time.time()) if now is None else int(now)
    model_id = _field(obj, "id", "alias", "model_id", "name")
    if model_id is None or not str(model_id).strip():
        raise ValueError(f"registered model has no usable id/alias/model_id/name: {obj!r}")
    created_raw = _field(obj, "created", "registered_at", "created_at")
    # _field skips ""/None; re-read explicitly so epoch 0 is honored.
    if isinstance(obj, dict) and "created" in obj:
        created_raw = obj["created"]
    owned_by = _field(obj, "owned_by", "owner") or default_owned_by
    return {
        "id": str(model_id),
        "object": "model",
        "created": _created_epoch(created_raw, fallback_now),
        "owned_by": str(owned_by),
    }


def build_model_list(source, *, now: int | None = None,
                     default_owned_by: str = DEFAULT_OWNED_BY) -> dict:
    """OpenAI `{"object": "list", "data": [...]}` from any provider.

    Entries are sorted by id for determinism; duplicate ids raise
    `ValueError` (a registry handing out two models under one id is a
    bug the caller should see, not have papered over).
    """
    data = [normalize_model(m, now=now, default_owned_by=default_owned_by)
            for m in collect_models(source)]
    seen: set[str] = set()
    for entry in data:
        if entry["id"] in seen:
            raise ValueError(f"duplicate model id in registry: {entry['id']!r}")
        seen.add(entry["id"])
    data.sort(key=lambda e: e["id"])
    return {"object": "list", "data": data}


def build_model_object(source_model, *, now: int | None = None,
                       default_owned_by: str = DEFAULT_OWNED_BY) -> dict:
    """Single OpenAI model object from one registered model."""
    return normalize_model(source_model, now=now, default_owned_by=default_owned_by)


def openai_error(message: str, *, code: str = "invalid_request_error",
                 error_type: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": error_type, "code": code}}


def handle_models_route(method: str, path: str, provider, *,
                        now: int | None = None) -> tuple[int, dict] | None:
    """Route `/v1/models[/{id}]`; return None for unrelated paths.

    Returns `(status, payload)` with OpenAI-shaped bodies, including
    the standard error envelope for 404 (model_not_found) and 405.
    """
    clean = path.split("?", 1)[0]
    if clean != MODELS_PATH and not clean.startswith(MODELS_PATH + "/"):
        return None
    if method.upper() != "GET":
        return 405, openai_error(f"method {method.upper()} not allowed on {MODELS_PATH}",
                                 code="method_not_allowed")
    try:
        listing = build_model_list(provider, now=now)
    except Exception as exc:  # registry/validation failure: honest 500, OpenAI shape
        return 500, openai_error(f"failed to list models: {exc}", code="internal_error",
                                 error_type="server_error")
    if clean in (MODELS_PATH, MODELS_PATH + "/"):
        return 200, listing
    model_id = unquote(clean[len(MODELS_PATH) + 1:])
    if not model_id or "/" in model_id:
        return 404, openai_error(f"model '{model_id}' not found", code="model_not_found")
    for entry in listing["data"]:
        if entry["id"] == model_id:
            return 200, entry
    return 404, openai_error(f"model '{model_id}' not found", code="model_not_found")


__all__ = [
    "DEFAULT_OWNED_BY",
    "MODELS_PATH",
    "build_model_list",
    "build_model_object",
    "collect_models",
    "handle_models_route",
    "normalize_model",
    "openai_error",
]


# --- ATLAS-168: POST /v1/chat/completions (JSON + SSE) ---
import json as _json
import time as _time
import uuid as _uuid
from typing import Any as _Any, Callable as _Callable, Iterator as _Iterator, Optional as _Optional
from atlas.api.tool_calls import parse_assistant_message as _parse_assistant_message


def format_chat_prompt(messages: list[dict[str, str]]) -> str:
    """Format OpenAI-style chat messages into a deterministic prompt string."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def usage_from_lengths(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    """OpenAI usage object. Counts must already be tokenizer lengths."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must be >= 0")
    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
    }


def chat_completions(
    payload: dict[str, _Any],
    generate_fn: _Optional[_Callable[[str, dict[str, _Any]], _Iterator[str]]] = None,
    cancel_token: _Any = None,
    encode: _Optional[_Callable[[str], list]] = None,
) -> dict[str, _Any] | _Iterator[str]:
    """Handle POST /v1/chat/completions for both JSON and stream=True SSE."""
    model = str(payload.get("model", "atlas-tiny"))
    messages = payload.get("messages", [])
    stream = bool(payload.get("stream", False))
    params = {
        "temperature": float(payload.get("temperature", 0.7)),
        "top_p": float(payload.get("top_p", 1.0)),
        "max_tokens": int(payload.get("max_tokens", 64)),
        "stop": payload.get("stop") or [],
    }
    prompt = format_chat_prompt(messages)
    tools = payload.get("tools")
    if tools:
        params["tools"] = tools
        params["tool_choice"] = payload.get("tool_choice", "auto")
        prompt = ("Available tools (JSON):\n" + _json.dumps(tools) +
                  "\nFor a tool invocation emit <tool_call>"
                  '{"name":"function_name","arguments":{}}</tool_call>.\n' + prompt)
    if encode is None:
        encode = lambda text: text.split()  # noqa: E731 - whitespace tokenizer fallback

    if generate_fn is None:
        def _default_gen(_p: str, _cfg: dict[str, _Any]) -> _Iterator[str]:
            yield "Hello"
            yield " from"
            yield " ATLAS."
        generate_fn = _default_gen

    req_id = f"chatcmpl-{_uuid.uuid4().hex[:12]}"
    created = int(_time.time())

    if not stream:
        chunks: list[str] = []
        for tok in generate_fn(prompt, params):
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                break
            chunks.append(tok)
        text = "".join(chunks)
        message = _parse_assistant_message(text, allow_json=bool(tools))
        prompt_ids = encode(prompt)
        completion_ids = encode(text)
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                }
            ],
            "usage": usage_from_lengths(len(prompt_ids), len(completion_ids)),
        }

    def _sse_stream() -> _Iterator[str]:
        # Tool-enabled requests buffer until the JSON is complete; ordinary
        # text streams keep their existing token-by-token delivery.
        buffered: list[str] = []
        finish_reason = "stop"
        for tok in generate_fn(prompt, params):
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                break
            if tools:
                buffered.append(tok)
                continue
            chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
            }
            yield f"data: {_json.dumps(chunk)}\n\n"
        if tools and not (cancel_token is not None and getattr(cancel_token, "is_cancelled", False)):
            try:
                message = _parse_assistant_message("".join(buffered), allow_json=True)
            except ValueError as exc:
                error = openai_error(str(exc), code="invalid_tool_call", error_type="server_error")
                yield f"data: {_json.dumps(error)}\n\n"
                yield "data: [DONE]\n\n"
                return
            delta: dict[str, _Any] = {"role": "assistant"}
            if message.get("content") is not None:
                delta["content"] = message["content"]
            if message.get("tool_calls"):
                delta["tool_calls"] = [{"index": i, **call}
                                       for i, call in enumerate(message["tool_calls"])]
                finish_reason = "tool_calls"
            chunk = {
                "id": req_id, "object": "chat.completion.chunk", "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            yield f"data: {_json.dumps(chunk)}\n\n"
        done_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        yield f"data: {_json.dumps(done_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return _sse_stream()


# --- ATLAS-169: POST /v1/completions (raw prompt, JSON + SSE) ---
#
# Raw prompt completion with no chat template. Unlike the chat route's
# `generate_fn(prompt, params) -> Iterator[str]` hook, this drives the real
# engine: `GeneratorCompletionEngine` binds a `ModelBackend` (and optionally a
# `TokenizerAdapter`) to `atlas.engine.generator.StreamingGenerator`, so the
# ids and text a client receives are exactly what the engine produced.
#
# `completions(payload, engine)` returns the OpenAI `text_completion` dict, or
# (with ``stream: true``) an iterator of SSE strings ending in ``data: [DONE]``.
# Validation and prompt encoding happen eagerly, so a bad request is a real
# 400 and never a half-open stream. `handle_completions_route(...)` is the
# transport-agnostic router, shaped like `handle_models_route`.
#
# Honest limits: this engine samples only by temperature (+ seed), so
# top_p != 1, n > 1, best_of, logprobs, suffix, logit_bias and non-zero
# presence/frequency penalties are refused with 400 `unsupported_parameter`
# rather than silently ignored. Prompts are one string or one list of token
# ids per request (a batch of one is accepted). An EOS token ends generation
# and is neither emitted nor counted. Opt-in extension: ``"return_token_ids":
# true`` adds ``choices[0].token_ids`` (every generated token, including the
# one that completed a stop sequence).
import threading as _threading
from dataclasses import dataclass as _dataclass

COMPLETIONS_PATH = "/v1/completions"
DEFAULT_COMPLETION_MAX_TOKENS = 16
MAX_COMPLETION_TOKENS = 32768
MAX_STOP_SEQUENCES = 4


class CompletionRequestError(ValueError):
    """A request the endpoint refuses; carries the OpenAI error fields."""

    def __init__(self, message: str, *, param: _Optional[str] = None,
                 code: str = "invalid_request_error", status: int = 400) -> None:
        super().__init__(message)
        self.message, self.param, self.code, self.status = message, param, code, status

    def to_payload(self) -> dict:
        payload = openai_error(self.message, code=self.code,
                               error_type="invalid_request_error" if self.status < 500 else "server_error")
        payload["error"]["param"] = self.param
        return payload


@_dataclass(frozen=True)
class CompletionRequest:
    model: str
    prompt: _Any  # str, or a non-empty list of token ids
    max_tokens: int
    temperature: float
    seed: _Optional[int]
    stream: bool
    stop: tuple
    echo: bool
    include_usage: bool
    return_token_ids: bool


def _is_int(value: _Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: _Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _unsupported(name: str, why: str) -> CompletionRequestError:
    return CompletionRequestError(f"{name}: {why}", param=name, code="unsupported_parameter")


def parse_completion_request(payload: _Any) -> CompletionRequest:
    """Validate a `/v1/completions` body; raise `CompletionRequestError` (400) if refused."""
    if not isinstance(payload, dict):
        raise CompletionRequestError("request body must be a JSON object")

    model = payload.get("model", "atlas-tiny")
    if not isinstance(model, str) or not model.strip():
        raise CompletionRequestError("model must be a non-empty string", param="model")

    if "prompt" not in payload or payload["prompt"] is None:
        raise CompletionRequestError("prompt is required", param="prompt")
    prompt = payload["prompt"]
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
        prompt = prompt[0]  # a batch of exactly one
    elif isinstance(prompt, list) and prompt and all(isinstance(p, (str, list)) for p in prompt):
        raise CompletionRequestError("batched prompts are not supported; send one prompt per request", param="prompt")
    if isinstance(prompt, str):
        if not prompt:
            raise CompletionRequestError("prompt must not be empty", param="prompt")
    elif isinstance(prompt, list):
        if not prompt or not all(_is_int(t) and t >= 0 for t in prompt):
            raise CompletionRequestError("a token-id prompt must be a non-empty list of non-negative integers", param="prompt")
    else:
        raise CompletionRequestError("prompt must be a string or a list of token ids", param="prompt")

    max_tokens = payload.get("max_tokens")
    if max_tokens is None:
        max_tokens = DEFAULT_COMPLETION_MAX_TOKENS
    if not _is_int(max_tokens) or not 0 <= max_tokens <= MAX_COMPLETION_TOKENS:
        raise CompletionRequestError(f"max_tokens must be an integer from 0 to {MAX_COMPLETION_TOKENS}", param="max_tokens")

    temperature = payload.get("temperature")
    if temperature is None:
        temperature = 1.0  # the OpenAI default
    if not _is_number(temperature) or not 0.0 <= float(temperature) <= 2.0:
        raise CompletionRequestError("temperature must be a number from 0 to 2", param="temperature")

    seed = payload.get("seed")
    if seed is not None and not _is_int(seed):
        raise CompletionRequestError("seed must be an integer", param="seed")

    stream = payload.get("stream", False)
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise CompletionRequestError("stream must be a boolean", param="stream")

    options = payload.get("stream_options")
    include_usage = False
    if options is not None:
        if not stream:
            raise CompletionRequestError("stream_options is only allowed when stream is true", param="stream_options")
        if not isinstance(options, dict) or not isinstance(options.get("include_usage", False), bool):
            raise CompletionRequestError("stream_options must be an object with a boolean include_usage", param="stream_options")
        include_usage = options.get("include_usage", False)

    stop = payload.get("stop")
    if stop is None:
        stops: tuple = ()
    else:
        items = [stop] if isinstance(stop, str) else stop
        if (not isinstance(items, list) or not items or len(items) > MAX_STOP_SEQUENCES
                or not all(isinstance(s, str) and s for s in items)):
            raise CompletionRequestError(
                f"stop must be a non-empty string or a list of 1 to {MAX_STOP_SEQUENCES} non-empty strings", param="stop")
        stops = tuple(dict.fromkeys(items))

    echo = payload.get("echo", False)
    if echo is None:
        echo = False
    if not isinstance(echo, bool):
        raise CompletionRequestError("echo must be a boolean", param="echo")

    want_ids = payload.get("return_token_ids", False)
    if not isinstance(want_ids, bool):
        raise CompletionRequestError("return_token_ids must be a boolean", param="return_token_ids")

    for name, default in (("n", 1), ("best_of", 1), ("top_p", 1.0), ("presence_penalty", 0), ("frequency_penalty", 0)):
        value = payload.get(name)
        if value is not None and not (_is_number(value) and float(value) == float(default)):
            raise _unsupported(name, f"only {default} is supported by this engine")
    for name in ("logprobs", "suffix", "logit_bias"):
        if payload.get(name) not in (None, {}):
            raise _unsupported(name, "not supported by this engine")

    return CompletionRequest(
        model=model, prompt=prompt, max_tokens=int(max_tokens), temperature=float(temperature),
        seed=seed, stream=stream, stop=stops, echo=echo, include_usage=include_usage,
        return_token_ids=want_ids)


class _StopMatcher:
    """Streaming stop-sequence matcher: text that might still become a stop is held back.

    ``feed`` returns ``(text_to_emit, stopped)``. A stop sequence is never
    emitted; once one completes, everything before it is released and the
    rest (held text included) is discarded. ``flush`` releases whatever was
    held when generation ends without a stop.
    """

    def __init__(self, stops: tuple) -> None:
        self._stops, self._held = stops, ""

    def feed(self, text: str) -> tuple:
        if not self._stops:
            return text, False
        buf = self._held + text
        hits = [i for i in (buf.find(s) for s in self._stops) if i >= 0]
        if hits:
            self._held = ""
            return buf[:min(hits)], True
        keep = 0  # longest suffix of buf that is a proper prefix of some stop sequence
        for s in self._stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self._held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep], False

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held


class GeneratorCompletionEngine:
    """The real engine behind `/v1/completions`: tokenizer + `StreamingGenerator`.

    ``backend`` is any `atlas.engine.generator.ModelBackend`; ``tokenizer`` is
    an optional `TokenizerAdapter` (needed for text prompts and for ``echo`` of
    a token-id prompt). Requests are serialised with a lock because backends
    keep per-request KV state; an abandoned stream releases it when closed.
    """

    def __init__(self, backend: _Any, tokenizer: _Any = None, *, eos_token_ids: _Optional[tuple] = None) -> None:
        self.backend, self.tokenizer = backend, tokenizer
        if eos_token_ids is None:
            eos = tokenizer.eos_token_id() if tokenizer is not None else None
            eos_token_ids = (eos,) if eos is not None else ()
        self.eos_token_ids = tuple(eos_token_ids)
        self._lock = _threading.Lock()

    def encode_prompt(self, prompt: _Any) -> list:
        if isinstance(prompt, list):
            ids = list(prompt)
        else:
            if self.tokenizer is None:
                raise CompletionRequestError("a text prompt needs a tokenizer; send token ids instead",
                                             param="prompt", code="tokenizer_unavailable")
            try:
                ids = list(self.tokenizer.encode(prompt))
            except Exception as exc:
                raise CompletionRequestError(f"prompt could not be tokenized: {exc}", param="prompt") from exc
        vocab = getattr(self.backend, "vocab_size", None)  # optional: a client error beats a backend crash
        if isinstance(vocab, int) and ids and max(ids) >= vocab:
            raise CompletionRequestError(
                f"prompt has token id {max(ids)}, outside the model vocabulary of {vocab}", param="prompt")
        return ids

    def decode(self, token_ids: list) -> str:
        if self.tokenizer is None:
            raise CompletionRequestError("echo of a token-id prompt needs a tokenizer", param="echo", code="tokenizer_unavailable")
        return self.tokenizer.decode(token_ids)

    def stream(self, prompt_ids: list, *, max_tokens: int, temperature: float, seed: _Optional[int],
               cancel_token: _Any = None) -> _Iterator:
        from atlas.engine.generator import GenerationConfig, StreamingGenerator

        config = GenerationConfig(max_new_tokens=max_tokens, eos_token_ids=self.eos_token_ids,
                                  temperature=temperature, seed=seed)
        with self._lock:
            yield from StreamingGenerator(self.backend).generate(prompt_ids, config, cancel_token)


def _cancelled(token: _Any) -> bool:
    if token is None:
        return False
    flag = getattr(token, "is_cancelled", False)
    return bool(flag() if callable(flag) else flag)


def _completion_events(req: CompletionRequest, engine: _Any, prompt_ids: list, echo_text: str,
                       cancel_token: _Any) -> _Iterator:
    """Yield ``("text", text, ids)`` pieces, then one ``("done", finish_reason, completion_tokens)``."""
    from atlas.cancellation import CancelledError

    matcher = _StopMatcher(req.stop)
    finish, produced, stopped = "length", 0, False
    if echo_text:
        yield "text", echo_text, []
    if req.max_tokens > 0:
        source = engine.stream(prompt_ids, max_tokens=req.max_tokens, temperature=req.temperature,
                               seed=req.seed, cancel_token=cancel_token)
        try:
            for token in source:
                if _cancelled(cancel_token):
                    finish = "cancelled"
                    break
                if token.finish_reason == "eos":  # the end marker itself is not output
                    finish = "stop"
                    break
                produced += 1
                text, stopped = matcher.feed(token.text)
                if text or req.return_token_ids:
                    yield "text", text, [token.token_id]
                if stopped:
                    finish = "stop"
                    break
        except CancelledError:
            finish = "cancelled"
        finally:  # release the engine (and its request lock) now, not whenever the GC gets to it
            close = getattr(source, "close", None)
            if callable(close):
                close()
    if not stopped:
        tail = matcher.flush()
        if tail:
            yield "text", tail, []
    yield "done", finish, produced


def completions(payload: dict, engine: _Any, cancel_token: _Any = None) -> _Any:
    """Handle ``POST /v1/completions``: a dict, or an SSE string iterator when ``stream`` is true."""
    req = parse_completion_request(payload)
    prompt_ids = engine.encode_prompt(req.prompt)
    if not prompt_ids:
        raise CompletionRequestError("prompt encoded to zero tokens", param="prompt")
    echo_text = ""
    if req.echo:
        echo_text = req.prompt if isinstance(req.prompt, str) else engine.decode(prompt_ids)

    req_id = f"cmpl-{_uuid.uuid4().hex[:24]}"
    created = int(_time.time())
    events = _completion_events(req, engine, prompt_ids, echo_text, cancel_token)

    def usage(completion_tokens: int) -> dict:
        return {"prompt_tokens": len(prompt_ids), "completion_tokens": completion_tokens,
                "total_tokens": len(prompt_ids) + completion_tokens}

    def envelope(choice: dict, **extra: _Any) -> dict:
        return {"id": req_id, "object": "text_completion", "created": created, "model": req.model,
                "choices": [choice], **extra}

    if not req.stream:
        texts: list = []
        ids: list = []
        finish, produced = "length", 0
        for kind, a, b in events:
            if kind == "text":
                texts.append(a)
                ids.extend(b)
            else:
                finish, produced = a, b
        choice = {"text": "".join(texts), "index": 0, "logprobs": None, "finish_reason": finish}
        if req.return_token_ids:
            choice["token_ids"] = ids
        return envelope(choice, usage=usage(produced))

    def sse() -> _Iterator:
        produced = 0
        try:
            for kind, a, b in events:
                if kind == "text":
                    choice = {"text": a, "index": 0, "logprobs": None, "finish_reason": None}
                    if req.return_token_ids:
                        choice["token_ids"] = b
                    yield f"data: {_json.dumps(envelope(choice))}\n\n"
                else:
                    produced = b
                    done = {"text": "", "index": 0, "logprobs": None, "finish_reason": a}
                    if req.return_token_ids:
                        done["token_ids"] = []  # same chunk shape as the token chunks
                    yield f"data: {_json.dumps(envelope(done))}\n\n"
        except Exception as exc:  # a failure mid-stream cannot change the HTTP status; say so in-band
            err = openai_error(f"generation failed: {exc}", code="internal_error", error_type="server_error")
            err["error"]["param"] = None
            yield f"data: {_json.dumps(err)}\n\n"
        else:
            if req.include_usage:
                yield f"data: {_json.dumps({'id': req_id, 'object': 'text_completion', 'created': created, 'model': req.model, 'choices': [], 'usage': usage(produced)})}\n\n"
        yield "data: [DONE]\n\n"

    return sse()


def handle_completions_route(method: str, path: str, body: _Any, engine: _Any,
                             cancel_token: _Any = None) -> _Optional[tuple]:
    """Route ``POST /v1/completions``; None for other paths, else ``(status, dict | SSE iterator)``."""
    clean = path.split("?", 1)[0]
    if clean not in (COMPLETIONS_PATH, COMPLETIONS_PATH + "/"):
        return None
    if method.upper() != "POST":
        return 405, openai_error(f"method {method.upper()} not allowed on {COMPLETIONS_PATH}", code="method_not_allowed")
    try:
        payload = _json.loads(body) if isinstance(body, (bytes, bytearray, str)) and len(body) else body
    except (ValueError, UnicodeDecodeError) as exc:
        err = CompletionRequestError(f"request body is not valid JSON: {exc}")
        return err.status, err.to_payload()
    try:
        return 200, completions(payload, engine, cancel_token)
    except CompletionRequestError as exc:
        return exc.status, exc.to_payload()
    except Exception as exc:  # engine/tokenizer failure before streaming started
        return 500, openai_error(f"completion failed: {exc}", code="internal_error", error_type="server_error")


__all__ += [
    "COMPLETIONS_PATH",
    "CompletionRequest",
    "CompletionRequestError",
    "GeneratorCompletionEngine",
    "completions",
    "handle_completions_route",
    "parse_completion_request",
]


def main() -> int:
    res = chat_completions({"model": "atlas-tiny", "messages": [{"role": "user", "content": "hi"}]})
    assert isinstance(res, dict)
    assert res["choices"][0]["message"]["content"] == "Hello from ATLAS."

    sse = list(chat_completions({"model": "atlas-tiny", "messages": [{"role": "user", "content": "hi"}], "stream": True}))
    assert sse[-1] == "data: [DONE]\n\n"
    assert len(sse) >= 3
    encode = lambda text: text.split()
    usage = res["usage"]
    prompt = format_chat_prompt([{"role": "user", "content": "hi"}])
    completion = res["choices"][0]["message"]["content"]
    assert usage["prompt_tokens"] == len(encode(prompt))
    assert usage["completion_tokens"] == len(encode(completion))
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["completion_tokens"] == 3
    print("OPENAI_CHAT_COMPLETIONS_PASS")
    print("ATLAS_247_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
