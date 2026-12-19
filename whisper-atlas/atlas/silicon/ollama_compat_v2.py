"""SILICON-130: Ollama `/api/chat` & `/api/generate` Pure-Silicon streaming compatibility.

The v2 protocol layer over the pure-silicon generation stack:
requests are parsed/validated Ollama-style (``model``, ``messages`` /
``prompt``, ``stream`` defaulting true, ``options`` with
``num_predict``/``temperature``/``top_k``/``top_p``/``min_p``/``seed``/
``stop``), tokens come from a pluggable source — by default
:class:`SamplerTokenSource`, which feeds each step's last-token
logits through the SILICON-186 WGSL sampler (temperature/top-k/
top-p/min-p on-device) — and replies stream as NDJSON lines in
Ollama's exact chunk shapes for both endpoints, with stop-sequence
filtering, mid-stream error lines, and duration/count metrics on
the final ``done`` object. Non-streaming requests aggregate to a
single JSON response. Zero llama.cpp: generation is ATLAS-native.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from typing import Callable, Iterator

import numpy as np

MAX_NEW_TOKENS = 4096
DEFAULT_NUM_PREDICT = 128


class OllamaCompatError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class CompatOptions:
    num_predict: int = DEFAULT_NUM_PREDICT
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    seed: int | None = None
    stop: list = field(default_factory=list)


def _num(options: dict, key: str, types, lo=None, hi=None):
    v = options.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, types):
        raise OllamaCompatError(400, f"options.{key} has the wrong type")
    if lo is not None and v < lo:
        raise OllamaCompatError(400, f"options.{key} must be >= {lo}")
    if hi is not None and v > hi:
        raise OllamaCompatError(400, f"options.{key} must be <= {hi}")
    return v


def parse_options(raw) -> CompatOptions:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise OllamaCompatError(400, "options must be an object")
    o = CompatOptions()
    n = _num(raw, "num_predict", int, -2)
    if n is not None:
        o.num_predict = MAX_NEW_TOKENS if n < 0 else min(n, MAX_NEW_TOKENS)
    t = _num(raw, "temperature", (int, float), 0)
    if t is not None:
        o.temperature = float(t)
    k = _num(raw, "top_k", int, 0)
    if k is not None:
        o.top_k = k
    p = _num(raw, "top_p", (int, float))
    if p is not None:
        if not (0 < float(p) <= 1.0):
            raise OllamaCompatError(400, "options.top_p must be in (0, 1]")
        o.top_p = float(p)
    mp = _num(raw, "min_p", (int, float))
    if mp is not None:
        if not (0.0 <= float(mp) <= 1.0):
            raise OllamaCompatError(400, "options.min_p must be in [0, 1]")
        o.min_p = float(mp)
    s = _num(raw, "seed", int)
    if s is not None:
        o.seed = s
    stop = raw.get("stop")
    if stop is not None:
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise OllamaCompatError(400, "options.stop must be a list of strings")
        o.stop = list(stop)
    return o


class StopFilter:
    """Incremental stop-sequence filter (holds back partial matches)."""

    def __init__(self, stops: list[str]):
        self._stops = [s for s in stops if s]
        self._stopped = False
        self._pending = ""

    @property
    def stopped(self) -> bool:
        return self._stopped

    def push(self, text: str) -> str:
        if self._stopped:
            return ""
        buf = self._pending + text
        cut = len(buf)
        for stop in self._stops:
            idx = buf.find(stop)
            if idx >= 0:
                cut = min(cut, idx)
        if cut < len(buf):
            self._stopped = True
            self._pending = ""
            return buf[:cut]
        # Hold back any suffix that is a proper prefix of a stop sequence.
        hold = 0
        for stop in self._stops:
            for n in range(1, min(len(stop), len(buf) + 1)):
                if buf.endswith(stop[:n]):
                    hold = max(hold, n)
        self._pending = buf[len(buf) - hold:] if hold else ""
        return buf[: len(buf) - hold] if hold else buf

    def flush(self) -> str:
        out, self._pending = self._pending, ""
        return "" if self._stopped else out


# ---------------------------------------------------------------------------
# Token sources
# ---------------------------------------------------------------------------

class SamplerTokenSource:
    """Next-token generation: logits provider + SILICON-186 WGSL sampler.

    ``logits_fn(ids)`` returns last-position logits (1-D array). Each
    step draws one uniform (from ``uniforms`` iterator if given, else
    a seeded RNG) and samples via the GPU sampler with the request's
    temperature/top_k/top_p/min_p, so CPU mirror parity is testable
    token-for-token.
    """

    def __init__(self, logits_fn: Callable[[list[int]], np.ndarray],
                 sampler, *, uniforms=None, seed: int | None = None):
        self._logits_fn = logits_fn
        self._sampler = sampler
        self._uniforms = iter(uniforms) if uniforms is not None else None
        self._rng = np.random.default_rng(seed)

    def generate(self, prompt_ids: list[int], options: CompatOptions) -> Iterator[int]:
        ids = list(prompt_ids)
        temp = options.temperature
        top_k = options.top_k
        if temp <= 0:  # greedy: sampler contract needs temp > 0; use top-1
            temp, top_k = 1.0, 1
        for _ in range(options.num_predict):
            logits = np.asarray(self._logits_fn(ids), dtype=np.float32).reshape(-1)
            uniform = next(self._uniforms) if self._uniforms is not None \
                else float(self._rng.random())
            tokens, _probs = self._sampler.sample(
                logits[None, :], temperature=temp, top_k=top_k,
                top_p=options.top_p, min_p=options.min_p,
                uniforms=np.array([uniform], dtype=np.float32))
            nxt = int(tokens[0])
            ids.append(nxt)
            yield nxt


# ---------------------------------------------------------------------------
# Protocol rendering
# ---------------------------------------------------------------------------

def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _metrics(started: float, prompt_count: int, eval_count: int) -> dict:
    now = time.perf_counter()
    return {
        "total_duration": int((now - started) * 1e9),
        "load_duration": 0,
        "prompt_eval_count": int(prompt_count),
        "prompt_eval_duration": 0,
        "eval_count": int(eval_count),
        "eval_duration": int((now - started) * 1e9),
    }


def _iter_chunks(kind: str, model: str, token_ids, decode_feed, decode_flush,
                 options: CompatOptions, prompt_count: int):
    """Yield Ollama-shaped chunk dicts for chat/generate streaming."""
    started = time.perf_counter()
    created = _iso(time.time())
    stop_filter = StopFilter(options.stop)
    produced = 0
    try:
        for tid in token_ids:
            text = decode_feed(int(tid))
            if not text:
                continue
            visible = stop_filter.push(text)
            produced += 1
            if visible:
                if kind == "chat":
                    yield {"model": model, "created_at": created,
                           "message": {"role": "assistant", "content": visible},
                           "done": False}
                else:
                    yield {"model": model, "created_at": created,
                           "response": visible, "done": False}
            if stop_filter.stopped:
                break
        tail = stop_filter.flush()
        text = decode_flush() if not stop_filter.stopped else ""
        tail = stop_filter.push(text) if text else tail
        if tail:
            produced += 1
            if kind == "chat":
                yield {"model": model, "created_at": created,
                       "message": {"role": "assistant", "content": tail},
                       "done": False}
            else:
                yield {"model": model, "created_at": created,
                       "response": tail, "done": False}
    except Exception as exc:  # noqa: BLE001 - Ollama emits a terminal error line
        yield {"error": f"{type(exc).__name__}: {exc}"}
        return
    metrics = _metrics(started, prompt_count, produced)
    if kind == "chat":
        yield {"model": model, "created_at": created,
               "message": {"role": "assistant", "content": ""},
               "done": True, **metrics}
    else:
        yield {"model": model, "created_at": created,
               "response": "", "done": True, **metrics}


def _ndjson(chunks) -> Iterator[bytes]:
    for chunk in chunks:
        yield (json.dumps(chunk, ensure_ascii=False) + "\n").encode("utf-8")


def _aggregate(chunks) -> dict:
    """Non-streaming: merge NDJSON chunks into one Ollama response."""
    text_parts, final, model = [], None, None
    for chunk in chunks:
        if "error" in chunk:
            raise OllamaCompatError(500, chunk["error"])
        model = chunk.get("model", model)
        if chunk.get("done"):
            final = chunk
            continue
        if "message" in chunk:
            text_parts.append(chunk["message"].get("content", ""))
        elif "response" in chunk:
            text_parts.append(chunk["response"])
    if final is None:
        raise OllamaCompatError(500, "stream ended without a done object")
    return "".join(text_parts), final, model


def _validate_payload(payload, kind: str):
    if not isinstance(payload, dict):
        raise OllamaCompatError(400, "request body must be a JSON object")
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise OllamaCompatError(400, "model (string) is required")
    stream = payload.get("stream", True)
    if not isinstance(stream, bool):
        raise OllamaCompatError(400, "stream must be a boolean")
    options = parse_options(payload.get("options"))
    if kind == "chat":
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and isinstance(m.get("content"), str)
                for m in messages):
            raise OllamaCompatError(
                400, "messages must be a non-empty list of {role, content} objects")
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        roles = [str(m.get("role", "user")) for m in messages]
        return model, prompt, roles, stream, options
    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        raise OllamaCompatError(400, "prompt (string) is required")
    return model, prompt, None, stream, options


def handle_chat(payload, *, token_source, encode, decode_feed, decode_flush,
                prompt_counter=None):
    """Returns (status, body_iter_or_dict, is_stream) for /api/chat."""
    model, prompt, _roles, stream, options = _validate_payload(payload, "chat")
    prompt_ids = list(encode(prompt))
    token_ids = token_source.generate(prompt_ids, options)
    chunks = _iter_chunks("chat", model, token_ids, decode_feed, decode_flush,
                          options, len(prompt_ids))
    if stream:
        return 200, _ndjson(chunks), True
    text, final, _model = _aggregate(chunks)
    body = {"model": model, "created_at": final["created_at"],
            "message": {"role": "assistant", "content": text}, "done": True}
    for key in ("total_duration", "load_duration", "prompt_eval_count",
                "prompt_eval_duration", "eval_count", "eval_duration"):
        body[key] = final[key]
    return 200, body, False


def handle_generate(payload, *, token_source, encode, decode_feed, decode_flush):
    """Returns (status, body_iter_or_dict, is_stream) for /api/generate."""
    model, prompt, _roles, stream, options = _validate_payload(payload, "generate")
    prompt_ids = list(encode(prompt))
    token_ids = token_source.generate(prompt_ids, options)
    chunks = _iter_chunks("generate", model, token_ids, decode_feed, decode_flush,
                          options, len(prompt_ids))
    if stream:
        return 200, _ndjson(chunks), True
    text, final, _model = _aggregate(chunks)
    body = {"model": model, "created_at": final["created_at"],
            "response": text, "done": True}
    for key in ("total_duration", "load_duration", "prompt_eval_count",
                "prompt_eval_duration", "eval_count", "eval_duration"):
        body[key] = final[key]
    return 200, body, False


def make_handler(token_source_factory, *, encode, decode_feed, decode_flush,
                 models: list[str], version: str = "0.0.0-silicon"):
    """BaseHTTPRequestHandler subclass serving the compat endpoints."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send_json(self, status: int, obj) -> None:
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type",
                             "application/x-ndjson" if isinstance(obj, bytes)
                             else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_payload(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError) as exc:
                raise OllamaCompatError(400, f"invalid JSON body: {exc}")
            if not isinstance(data, dict):
                raise OllamaCompatError(400, "JSON body must be an object")
            return data

        def do_GET(self):  # noqa: N802
            if self.path == "/api/tags":
                self._send_json(200, {"models": [{"name": m} for m in models]})
            elif self.path == "/api/version":
                self._send_json(200, {"version": version})
            else:
                self._send_json(404, {"error": f"no route {self.path}"})

        def do_POST(self):  # noqa: N802
            try:
                payload = self._read_payload()
                source = token_source_factory()
                if self.path == "/api/chat":
                    _status, body, is_stream = handle_chat(
                        payload, token_source=source, encode=encode,
                        decode_feed=decode_feed, decode_flush=decode_flush)
                elif self.path == "/api/generate":
                    _status, body, is_stream = handle_generate(
                        payload, token_source=source, encode=encode,
                        decode_feed=decode_feed, decode_flush=decode_flush)
                else:
                    self._send_json(404, {"error": f"no route {self.path}"})
                    return
                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for line in body:
                        self.wfile.write(f"{len(line):X}\r\n".encode()
                                         + line + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    self._send_json(200, body)
            except OllamaCompatError as exc:
                self._send_json(exc.status, {"error": exc.message})

    return Handler


__all__ = [
    "OllamaCompatError", "CompatOptions", "parse_options", "StopFilter",
    "SamplerTokenSource", "handle_chat", "handle_generate", "make_handler",
]
