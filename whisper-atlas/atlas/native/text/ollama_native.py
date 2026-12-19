"""Native Ollama `/api/generate` and `/api/chat` adapter (ATLAS3-103).

Framework-free. Each handler takes a parsed JSON body and an engine, and
returns ``(status, payload)``. When ``stream`` is on (the Ollama default) it
returns ``(200, iterator)`` of NDJSON lines, one JSON object per line.

Engine interface (same as the legacy completions handler):
``encode(text)``, ``decode(ids)`` and
``generate(prompt_ids, max_tokens, temperature, top_p, seed) -> (ids, finish)``.

* ``/api/generate`` sends ``prompt`` as plain text. ``raw`` is accepted and
  has no effect, because no template is applied on this path. ``system`` is
  prepended as a line of text.
* ``/api/chat`` renders ``messages`` through the Qwen ChatML formatter in
  ``tool_prompt_fmt`` (ATLAS3-089) and returns ``message.role = "assistant"``.

Options map to sampling as Ollama does: ``num_predict`` (default 128, -1 means
the server cap), ``temperature``, ``top_p``, ``seed``, ``stop``. ``format`` set
to ``"json"`` or a schema is refused with a 400, because grammar-constrained
output is a separate ticket.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping

DEFAULT_NUM_PREDICT = 128
SERVER_CAP = 4096
MAX_STOP = 4


class OllamaError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _rfc3339(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _options(body: Mapping[str, Any]) -> dict:
    opts = body.get("options") or {}
    if not isinstance(opts, Mapping):
        raise OllamaError("options must be an object")

    def num(key, default, lo, hi, kind=float):
        v = opts.get(key, default)
        if v is None:
            v = default
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise OllamaError(f"options.{key} must be a number")
        if not lo <= v <= hi:
            raise OllamaError(f"options.{key} must be between {lo} and {hi}")
        return kind(v)

    n_pred = num("num_predict", DEFAULT_NUM_PREDICT, -1, SERVER_CAP, int)
    max_tokens = SERVER_CAP if n_pred == -1 else n_pred
    stop = opts.get("stop", [])
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise OllamaError("options.stop must be a string or list of non-empty strings")
    if len(stop) > MAX_STOP:
        raise OllamaError(f"at most {MAX_STOP} stop sequences")
    return {
        "max_tokens": max_tokens,
        "temperature": num("temperature", 0.8, 0.0, 2.0),
        "top_p": num("top_p", 0.9, 0.0, 1.0),
        "seed": num("seed", 0, 0, 2 ** 31 - 1, int),
        "stop": stop,
    }


def _truncate(text: str, stops: list[str]) -> tuple[str, bool]:
    cut = None
    for s in stops:
        i = text.find(s)
        if i != -1 and (cut is None or i < cut):
            cut = i
    return (text, False) if cut is None else (text[:cut], True)


def _require_model(body):
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise OllamaError("model is required")
    return model


def _stream_flag(body) -> bool:
    s = body.get("stream", True)
    if not isinstance(s, bool):
        raise OllamaError("stream must be a boolean")
    return s


def _refuse_format(body):
    if body.get("format") not in (None, ""):
        raise OllamaError("format is not supported by this server")


def _run(engine, prompt_text: str, opts: dict, model: str, now: float, stream: bool,
         chat: bool):
    ids_in = engine.encode(prompt_text)
    ids, finish = engine.generate(ids_in, opts["max_tokens"], opts["temperature"],
                                  opts["top_p"], opts["seed"])
    text, hit = _truncate(engine.decode(ids), opts["stop"])
    reason = "stop" if (hit or finish == "eos") else "length"
    stamp = _rfc3339(now)
    counts = {"prompt_eval_count": len(ids_in), "eval_count": len(ids)}
    if not stream:
        if chat:
            return {"model": model, "created_at": stamp,
                    "message": {"role": "assistant", "content": text},
                    "done": True, "done_reason": reason, **counts}
        return {"model": model, "created_at": stamp, "response": text,
                "done": True, "done_reason": reason, **counts}
    return _ndjson(model, stamp, text, reason, counts, chat)


def _ndjson(model, stamp, text, reason, counts, chat) -> Iterator[str]:
    size = 4
    for i in range(0, len(text), size):
        piece = text[i:i + size]
        obj = {"model": model, "created_at": stamp, "done": False}
        if chat:
            obj["message"] = {"role": "assistant", "content": piece}
        else:
            obj["response"] = piece
        yield json.dumps(obj) + "\n"
    final = {"model": model, "created_at": stamp, "done": True, "done_reason": reason,
             **counts}
    if chat:
        final["message"] = {"role": "assistant", "content": ""}
    else:
        final["response"] = ""
    yield json.dumps(final) + "\n"


def handle_generate(body: Mapping[str, Any], engine, now=None):
    try:
        if not isinstance(body, Mapping):
            raise OllamaError("request body must be a JSON object")
        model = _require_model(body)
        _refuse_format(body)
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            raise OllamaError("prompt must be a string")
        system = body.get("system")
        if system is not None and not isinstance(system, str):
            raise OllamaError("system must be a string")
        text = f"{system}\n{prompt}" if system else prompt
        stream = _stream_flag(body)
        opts = _options(body)
        ts = now() if now else time.time()
        out = _run(engine, text, opts, model, ts, stream, chat=False)
        return 200, out
    except OllamaError as exc:
        return exc.status, {"error": str(exc)}


def handle_chat(body: Mapping[str, Any], engine, now=None):
    from tool_prompt_fmt import format_prompt  # noqa: PLC0415

    try:
        if not isinstance(body, Mapping):
            raise OllamaError("request body must be a JSON object")
        model = _require_model(body)
        _refuse_format(body)
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise OllamaError("messages must be a non-empty list")
        for m in msgs:
            if not isinstance(m, Mapping) or m.get("role") not in (
                    "system", "user", "assistant", "tool"):
                raise OllamaError("each message needs a role of system, user, assistant or tool")
            if not isinstance(m.get("content", ""), str):
                raise OllamaError("message content must be a string")
        stream = _stream_flag(body)
        opts = _options(body)
        text = format_prompt(msgs, style="qwen", add_generation_prompt=True)
        ts = now() if now else time.time()
        out = _run(engine, text, opts, model, ts, stream, chat=True)
        return 200, out
    except OllamaError as exc:
        return exc.status, {"error": str(exc)}
