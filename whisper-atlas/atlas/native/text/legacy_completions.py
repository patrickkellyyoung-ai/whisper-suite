"""Native OpenAI `/v1/completions` (legacy) endpoint handler (ATLAS3-102).

Framework-free. ``handle_completions`` takes a parsed JSON body and an engine
and returns ``(status, payload)``. For streaming it returns an iterator of SSE
``data:`` lines instead. The engine is any object with:

* ``encode(text) -> list[int]``
* ``decode(ids) -> str``
* ``generate(prompt_ids, max_tokens, temperature, top_p, seed) -> (ids, finish)``
  where ``finish`` is ``"eos"`` or ``"length"``

Supported: ``prompt`` as a string, a list of strings, a token list, or a list of
token lists; ``max_tokens``; ``temperature``; ``top_p``; ``n``; ``stop`` (up to 4
strings, truncated out of the text); ``stream``; ``seed``; ``echo``; ``user``.
Refused with a 400 error: ``suffix``, ``logprobs`` and ``best_of``, since this
engine does not return them.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Iterator, Mapping

MAX_STOP = 4
DEFAULT_MAX_TOKENS = 16
REFUSED = ("suffix", "logprobs", "best_of")


class CompletionError(ValueError):
    def __init__(self, message: str, param: str | None = None, status: int = 400):
        super().__init__(message)
        self.param = param
        self.status = status


def error_payload(exc: CompletionError) -> dict:
    return {"error": {"message": str(exc), "type": "invalid_request_error",
                      "param": exc.param, "code": None}}


def _num(body, key, default, lo, hi, kind=float):
    v = body.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise CompletionError(f"{key} must be a number", key)
    if not lo <= v <= hi:
        raise CompletionError(f"{key} must be between {lo} and {hi}", key)
    return kind(v)


def parse_prompts(prompt: Any, encode) -> list[list[int]]:
    """Normalise the prompt field to a list of token-id lists."""
    if prompt is None:
        raise CompletionError("prompt is required", "prompt")
    if isinstance(prompt, str):
        return [encode(prompt)]
    if isinstance(prompt, list):
        if not prompt:
            raise CompletionError("prompt must not be empty", "prompt")
        if all(isinstance(p, str) for p in prompt):
            return [encode(p) for p in prompt]
        if all(isinstance(p, int) and not isinstance(p, bool) for p in prompt):
            if any(p < 0 for p in prompt):
                raise CompletionError("token ids must be non-negative", "prompt")
            return [list(prompt)]
        if all(isinstance(p, list) and p and all(isinstance(t, int) for t in p) for p in prompt):
            return [list(p) for p in prompt]
    raise CompletionError("prompt must be a string, a list of strings, or token ids", "prompt")


def parse_stop(stop: Any) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise CompletionError("stop must be a non-empty string or list of non-empty strings", "stop")
    if len(stop) > MAX_STOP:
        raise CompletionError(f"at most {MAX_STOP} stop sequences", "stop")
    return stop


def truncate_at_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    """Cut text at the earliest stop sequence. Returns (text, hit_stop)."""
    cut = None
    for s in stops:
        i = text.find(s)
        if i != -1 and (cut is None or i < cut):
            cut = i
    if cut is None:
        return text, False
    return text[:cut], True


def validate(body: Mapping[str, Any]) -> dict:
    if not isinstance(body, Mapping):
        raise CompletionError("request body must be a JSON object")
    for key in REFUSED:
        if body.get(key) is not None:
            raise CompletionError(f"{key} is not supported by this server", key)
    if "model" in body and not isinstance(body["model"], str):
        raise CompletionError("model must be a string", "model")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise CompletionError("stream must be a boolean", "stream")
    n = _num(body, "n", 1, 1, 8, int)
    if stream and n != 1:
        raise CompletionError("streaming supports n = 1 only", "n")
    echo = body.get("echo", False)
    if not isinstance(echo, bool):
        raise CompletionError("echo must be a boolean", "echo")
    if stream and echo:
        raise CompletionError("echo is not supported with streaming", "echo")
    return {
        "max_tokens": _num(body, "max_tokens", DEFAULT_MAX_TOKENS, 1, 4096, int),
        "temperature": _num(body, "temperature", 1.0, 0.0, 2.0),
        "top_p": _num(body, "top_p", 1.0, 0.0, 1.0),
        "n": n,
        "seed": _num(body, "seed", 0, 0, 2 ** 31 - 1, int),
        "stop": parse_stop(body.get("stop")),
        "stream": stream,
        "echo": echo,
        "model": body.get("model", "atlas-native"),
    }


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens}


def handle_completions(body: Mapping[str, Any], engine, *, now=None):
    """Return ``(200, payload)``, ``(status, error_payload)``, or ``(200, sse_iterator)``."""
    try:
        opts = validate(body)
        prompts = parse_prompts(body.get("prompt"), engine.encode)
        if opts["stream"] and len(prompts) != 1:
            raise CompletionError("streaming supports a single prompt", "prompt")
        created = int(now() if now else time.time())
        cid = "cmpl-" + uuid.uuid4().hex[:24]
        if opts["stream"]:
            return 200, _stream(cid, created, opts, prompts[0], engine)
        choices = []
        prompt_tokens = 0
        completion_tokens = 0
        idx = 0
        for p_ids in prompts:
            prompt_tokens += len(p_ids)
            for k in range(opts["n"]):
                ids, finish = engine.generate(p_ids, opts["max_tokens"], opts["temperature"],
                                              opts["top_p"], opts["seed"] + k)
                text = engine.decode(ids)
                text, hit = truncate_at_stop(text, opts["stop"])
                if opts["echo"]:
                    text = engine.decode(p_ids) + text
                finish_reason = "stop" if (hit or finish == "eos") else "length"
                completion_tokens += len(ids)
                choices.append({"text": text, "index": idx, "logprobs": None,
                                "finish_reason": finish_reason})
                idx += 1
        return 200, {"id": cid, "object": "text_completion", "created": created,
                     "model": opts["model"], "choices": choices,
                     "usage": _usage(prompt_tokens, completion_tokens)}
    except CompletionError as exc:
        return exc.status, error_payload(exc)


def _stream(cid, created, opts, p_ids, engine) -> Iterator[str]:
    import json  # noqa: PLC0415

    ids, finish = engine.generate(p_ids, opts["max_tokens"], opts["temperature"],
                                  opts["top_p"], opts["seed"])
    total = len(ids)
    text, hit = truncate_at_stop(engine.decode(ids), opts["stop"])
    for piece in _chunks(text):
        chunk = {"id": cid, "object": "text_completion", "created": created,
                 "model": opts["model"],
                 "choices": [{"text": piece, "index": 0, "logprobs": None,
                              "finish_reason": None}]}
        yield "data: " + json.dumps(chunk) + "\n\n"
    final_reason = "stop" if (hit or finish == "eos") else "length"
    last = {"id": cid, "object": "text_completion", "created": created, "model": opts["model"],
            "choices": [{"text": "", "index": 0, "logprobs": None,
                         "finish_reason": final_reason}],
            "usage": _usage(len(p_ids), total)}
    yield "data: " + json.dumps(last) + "\n\n"
    yield "data: [DONE]\n\n"


def _chunks(text: str, size: int = 4) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)] or []
