"""Anthropic `/v1/messages` compatibility shim for the native engine (ATLAS3-104).

Framework-free. ``handle_messages`` takes a parsed JSON body and an engine,
and returns ``(status, payload)``. When ``stream`` is true it returns
``(200, iterator)`` of SSE strings in the Anthropic event order:

    message_start, content_block_start, content_block_delta*,
    content_block_stop, message_delta, message_stop

Engine interface (as in the other adapters): ``encode``, ``decode``,
``generate(prompt_ids, max_tokens, temperature, top_p, seed) -> (ids, finish)``.

Prompts are rendered with the Qwen ChatML formatter in ``tool_prompt_fmt``
(ATLAS3-089), with ``system`` as the first turn.

Supported: text content blocks (string or list of text blocks), ``system``,
``max_tokens`` (required), ``temperature``, ``top_p``, ``stop_sequences`` (up
to 4), ``stream``. Refused with a 400 invalid_request_error: image, tool_use
and tool_result blocks, a non-empty ``tools`` list, and ``top_k``.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterator, Mapping

MAX_STOP = 4
SERVER_CAP = 8192


class ShimError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def error_body(message: str) -> dict:
    return {"type": "error", "error": {"type": "invalid_request_error", "message": message}}


def _blocks(content: Any, where: str) -> str:
    """Flatten content (string or list of blocks) to text. Only text blocks are allowed."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if not isinstance(b, Mapping) or b.get("type") != "text" or not isinstance(
                    b.get("text"), str):
                kind = b.get("type") if isinstance(b, Mapping) else type(b).__name__
                raise ShimError(f"{where}: content block type {kind!r} is not supported")
            parts.append(b["text"])
        return "".join(parts)
    raise ShimError(f"{where}: content must be a string or a list of text blocks")


def _validate(body: Mapping[str, Any]) -> dict:
    if not isinstance(body, Mapping):
        raise ShimError("request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise ShimError("model is required")
    mt = body.get("max_tokens")
    if isinstance(mt, bool) or not isinstance(mt, int) or not 1 <= mt <= SERVER_CAP:
        raise ShimError(f"max_tokens must be an integer between 1 and {SERVER_CAP}")
    if body.get("tools"):
        raise ShimError("tools are not supported by this server")
    if "top_k" in body:
        raise ShimError("top_k is not supported by this server")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ShimError("messages must be a non-empty list")
    turns = []
    for i, m in enumerate(msgs):
        if not isinstance(m, Mapping) or m.get("role") not in ("user", "assistant"):
            raise ShimError(f"messages[{i}].role must be 'user' or 'assistant'")
        turns.append({"role": m["role"], "content": _blocks(m.get("content"), f"messages[{i}]")})
    system = body.get("system")
    system_text = None if system is None else _blocks(system, "system")
    stops = body.get("stop_sequences", [])
    if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops):
        raise ShimError("stop_sequences must be a list of non-empty strings")
    if len(stops) > MAX_STOP:
        raise ShimError(f"at most {MAX_STOP} stop_sequences")
    temperature = body.get("temperature", 1.0)
    top_p = body.get("top_p", 1.0)
    for name, v, hi in (("temperature", temperature, 1.0), ("top_p", top_p, 1.0)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= hi:
            raise ShimError(f"{name} must be a number between 0 and {hi}")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise ShimError("stream must be a boolean")
    return {"model": model, "max_tokens": mt, "messages": turns, "system": system_text,
            "stop": stops, "temperature": float(temperature), "top_p": float(top_p),
            "stream": stream}


def _truncate(text: str, stops: list[str]) -> tuple[str, str | None]:
    cut = None
    hit = None
    for s in stops:
        i = text.find(s)
        if i != -1 and (cut is None or i < cut):
            cut, hit = i, s
    if cut is None:
        return text, None
    return text[:cut], hit


def _prompt(opts: dict) -> str:
    from tool_prompt_fmt import format_prompt  # noqa: PLC0415

    msgs = []
    if opts["system"]:
        msgs.append({"role": "system", "content": opts["system"]})
    msgs.extend(opts["messages"])
    return format_prompt(msgs, style="qwen", add_generation_prompt=True)


def handle_messages(body: Mapping[str, Any], engine, *, msg_id: str | None = None):
    try:
        opts = _validate(body)
    except ShimError as exc:
        return exc.status, error_body(str(exc))
    prompt_ids = engine.encode(_prompt(opts))
    ids, finish = engine.generate(prompt_ids, opts["max_tokens"], opts["temperature"],
                                  opts["top_p"], 0)
    text, hit_stop = _truncate(engine.decode(ids), opts["stop"])
    if hit_stop is not None:
        stop_reason, stop_seq = "stop_sequence", hit_stop
    elif finish == "eos":
        stop_reason, stop_seq = "end_turn", None
    else:
        stop_reason, stop_seq = "max_tokens", None
    mid = msg_id or "msg_" + uuid.uuid4().hex[:24]
    usage_in = len(prompt_ids)
    usage_out = len(ids)
    if not opts["stream"]:
        return 200, {"id": mid, "type": "message", "role": "assistant",
                     "model": opts["model"],
                     "content": [{"type": "text", "text": text}],
                     "stop_reason": stop_reason, "stop_sequence": stop_seq,
                     "usage": {"input_tokens": usage_in, "output_tokens": usage_out}}
    return 200, _sse(mid, opts["model"], text, stop_reason, stop_seq, usage_in, usage_out)


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _sse(mid, model, text, stop_reason, stop_seq, usage_in, usage_out) -> Iterator[str]:
    yield _event("message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": model,
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": usage_in, "output_tokens": 0}}})
    yield _event("content_block_start", {"type": "content_block_start", "index": 0,
                                         "content_block": {"type": "text", "text": ""}})
    for i in range(0, len(text), 4):
        yield _event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                             "delta": {"type": "text_delta",
                                                       "text": text[i:i + 4]}})
    yield _event("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield _event("message_delta", {"type": "message_delta",
                                   "delta": {"stop_reason": stop_reason,
                                             "stop_sequence": stop_seq},
                                   "usage": {"output_tokens": usage_out}})
    yield _event("message_stop", {"type": "message_stop"})
