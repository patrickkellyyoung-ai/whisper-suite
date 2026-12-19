"""OpenAI-compatible SSE streaming for /v1/chat/completions (ATLAS3-101-R2).

Turns an iterator of generated token strings into the exact wire format the
OpenAI streaming API uses:

  data: {"id": ..., "object": "chat.completion.chunk", ...}\n\n
  ...
  data: [DONE]\n\n

Behaviour:
  * first chunk carries delta.role = "assistant"
  * each token becomes a content delta
  * stop sequences are honoured: text that could be the start of a stop string
    is held back until it is known to be safe, and the stop string itself is
    never emitted
  * max_tokens caps generation and sets finish_reason "length"
  * include_usage adds a final usage chunk with empty choices (OpenAI style)

No network, no llama-server: this is pure formatting over a token iterator.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Iterable, Iterator, Optional, Sequence


def make_chunk(
    completion_id: str,
    model: str,
    created: int,
    delta: dict,
    finish_reason: Optional[str] = None,
) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def format_sse(obj: dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def _holdback(pending: str, stops: Sequence[str]) -> int:
    """Length of the longest suffix of pending that is a proper prefix of any stop."""
    best = 0
    for stop in stops:
        for k in range(min(len(stop) - 1, len(pending)), 0, -1):
            if pending.endswith(stop[:k]):
                best = max(best, k)
                break
    return best


def stream_chat_completion(
    model: str,
    tokens: Iterable[str],
    *,
    max_tokens: Optional[int] = None,
    stop: Sequence[str] = (),
    include_usage: bool = False,
    prompt_tokens: int = 0,
    completion_id: Optional[str] = None,
    created: Optional[int] = None,
) -> Iterator[str]:
    """Yield SSE strings for one chat completion. Final yield is 'data: [DONE]'."""
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be >= 1 when given")
    stops = [s for s in stop if s]
    cid = completion_id or "chatcmpl-" + uuid.uuid4().hex[:24]
    ts = int(time.time()) if created is None else created

    def chunk(delta: dict, finish: Optional[str] = None) -> str:
        return format_sse(make_chunk(cid, model, ts, delta, finish))

    yield chunk({"role": "assistant", "content": ""})

    pending = ""
    produced = 0
    finish = None
    for tok in tokens:
        if tok == "":
            continue
        produced += 1
        pending += tok
        hit = None
        for s in stops:
            idx = pending.find(s)
            if idx != -1 and (hit is None or idx < hit[0]):
                hit = (idx, s)
        if hit is not None:
            if hit[0] > 0:
                yield chunk({"content": pending[:hit[0]]})
            pending = ""
            finish = "stop"
            break
        hold = _holdback(pending, stops)
        safe = pending[:len(pending) - hold]
        pending = pending[len(pending) - hold:]
        if safe:
            yield chunk({"content": safe})
        if max_tokens is not None and produced >= max_tokens:
            finish = "length"
            break

    if pending:
        yield chunk({"content": pending})
    if finish is None:
        finish = "stop"
    yield chunk({}, finish)

    if include_usage:
        usage = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": ts,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": produced,
                "total_tokens": prompt_tokens + produced,
            },
        }
        yield format_sse(usage)
    yield "data: [DONE]\n\n"


def collect_content(sse_events: Iterable[str]) -> tuple[str, Optional[str]]:
    """Parse a stream back into (full_text, finish_reason). Used by tests and clients."""
    text = []
    finish = None
    for ev in sse_events:
        if not ev.startswith("data: "):
            raise ValueError(f"not an SSE data line: {ev[:40]!r}")
        body = ev[len("data: "):].strip()
        if body == "[DONE]":
            break
        obj = json.loads(body)
        for choice in obj.get("choices", []):
            delta = choice.get("delta", {})
            if "content" in delta:
                text.append(delta["content"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return "".join(text), finish


__all__ = ["make_chunk", "format_sse", "stream_chat_completion", "collect_content"]
