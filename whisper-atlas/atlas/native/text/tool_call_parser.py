"""Streaming OpenAI tool_calls parser that tolerates partial chunks (ATLAS3-090-R2).

OpenAI-compatible servers stream tool calls as SSE ``data:`` lines. Each delta
carries ``choices[0].delta.tool_calls``: a list of fragments keyed by ``index``.
The first fragment for an index carries ``id``, ``type`` and ``function.name``;
later fragments carry pieces of ``function.arguments`` that must be concatenated
in arrival order. A fragment can split anywhere, including inside a JSON string
or inside a multi-byte UTF-8 sequence.

``StreamingToolCallParser`` accepts either decoded delta fragments
(``feed_delta``) or raw SSE bytes (``feed_bytes``), in any split. ``finish()``
validates each call's accumulated arguments as JSON and returns the calls in
index order. Malformed or incomplete calls raise ``ToolCallStreamError``; nothing
is returned half-parsed.
"""

from __future__ import annotations

import codecs
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ToolCallStreamError(ValueError):
    """Raised for malformed deltas, malformed SSE, or invalid final arguments."""


@dataclass
class ToolCall:
    index: int
    id: str
    name: str
    arguments: Any  # parsed JSON value (usually a dict)
    raw_arguments: str


@dataclass
class _Acc:
    id: str = ""
    type: str = ""
    name: str = ""
    args: List[str] = field(default_factory=list)


class StreamingToolCallParser:
    def __init__(self) -> None:
        self._calls: Dict[int, _Acc] = {}
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._line_buf = ""
        self._done = False

    # ----- decoded deltas --------------------------------------------------------------
    def feed_delta(self, tool_calls: Optional[List[Dict[str, Any]]]) -> None:
        """Accept the ``delta.tool_calls`` list of one streamed chunk."""
        if tool_calls is None:
            return
        if not isinstance(tool_calls, list):
            raise ToolCallStreamError("tool_calls must be a list")
        for frag in tool_calls:
            if not isinstance(frag, dict) or not isinstance(frag.get("index"), int) or isinstance(frag.get("index"), bool):
                raise ToolCallStreamError("every tool_call fragment needs an integer index")
            idx = frag["index"]
            if idx < 0:
                raise ToolCallStreamError("tool_call index must be non-negative")
            acc = self._calls.setdefault(idx, _Acc())
            if frag.get("id"):
                if acc.id and acc.id != frag["id"]:
                    raise ToolCallStreamError(f"index {idx} changed id mid-stream")
                acc.id = frag["id"]
            if frag.get("type"):
                acc.type = frag["type"]
            fn = frag.get("function") or {}
            if not isinstance(fn, dict):
                raise ToolCallStreamError("function must be an object")
            if fn.get("name"):
                if acc.name and acc.name != fn["name"]:
                    raise ToolCallStreamError(f"index {idx} changed name mid-stream")
                acc.name = fn["name"]
            piece = fn.get("arguments")
            if piece is not None:
                if not isinstance(piece, str):
                    raise ToolCallStreamError("function.arguments fragments must be strings")
                acc.args.append(piece)

    def partial_arguments(self, index: int) -> str:
        """The arguments text accumulated so far for one call (may be incomplete JSON)."""
        acc = self._calls.get(index)
        return "".join(acc.args) if acc else ""

    # ----- raw SSE bytes ---------------------------------------------------------------
    def feed_bytes(self, data: bytes) -> None:
        """Accept raw SSE bytes; splits may fall anywhere, including inside UTF-8 sequences."""
        text = self._decoder.decode(data)
        if self._done:
            # Only the blank line(s) that terminate the [DONE] event may still arrive.
            if text.strip():
                raise ToolCallStreamError("data received after [DONE]")
            return
        self._line_buf += text
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            self._handle_line(line.rstrip("\r"))

    def _handle_line(self, line: str) -> None:
        if not line or line.startswith(":"):
            return
        if not line.startswith("data:"):
            return  # other SSE fields (event:, id:, retry:) carry nothing we need
        payload = line[5:].lstrip(" ")
        if payload == "[DONE]":
            self._done = True
            return
        try:
            event = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ToolCallStreamError(f"invalid SSE JSON: {exc}") from exc
        choices = event.get("choices") or []
        for choice in choices:
            delta = choice.get("delta") or {}
            self.feed_delta(delta.get("tool_calls"))

    # ----- completion ------------------------------------------------------------------
    def finish(self) -> List[ToolCall]:
        """Flush the decoder, check the stream ended cleanly, and validate every call."""
        tail = self._decoder.decode(b"", final=True)
        self._line_buf += tail
        if self._line_buf.strip():
            # A trailing SSE line without a newline still counts.
            self._handle_line(self._line_buf.rstrip("\r"))
            self._line_buf = ""
        out: List[ToolCall] = []
        for idx in sorted(self._calls):
            acc = self._calls[idx]
            if not acc.name:
                raise ToolCallStreamError(f"call {idx} has no function name")
            if not acc.id:
                raise ToolCallStreamError(f"call {idx} has no id")
            raw = "".join(acc.args)
            if not raw.strip():
                raise ToolCallStreamError(f"call {idx} has no arguments")
            try:
                args = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ToolCallStreamError(f"call {idx} arguments are not valid JSON: {exc}") from exc
            out.append(ToolCall(index=idx, id=acc.id, name=acc.name, arguments=args, raw_arguments=raw))
        return out


def parse_sse_stream(chunks: List[bytes]) -> List[ToolCall]:
    """Convenience: feed every byte chunk, then finish."""
    p = StreamingToolCallParser()
    for c in chunks:
        p.feed_bytes(c)
    return p.finish()


def main() -> int:
    stream = (
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
        b'"function":{"name":"get_weather","arguments":""}}]}}]}\n\n'
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"city\\":\\"Oslo\\""}}]}}]}\n\n'
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":",\\"unit\\":\\"c\\"}"}}]}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    calls = parse_sse_stream([stream])
    assert len(calls) == 1 and calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Oslo", "unit": "c"}
    print("tool_call_parser self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
