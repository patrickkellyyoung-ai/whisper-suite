"""SILICON-089: Reasoning `<think>...</think>` & tool-call `<tool_call>` stream parser.

Parses streaming AI output, extracting reasoning blocks and tool calls
from the token stream in real time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, List, Optional


@dataclass(frozen=True)
class ParsedChunk:
    """A parsed chunk from the stream."""
    kind: str  # "text" | "think" | "tool_call"
    content: str
    complete: bool = True


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"


class StreamParser:
    """Incremental parser for reasoning and tool-call blocks in a token stream.

    Feed tokens one at a time via `feed()`, or parse a complete string
    via `parse()`. Handles partial tags split across chunk boundaries.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False
        self._in_tool = False

    def feed(self, token: str) -> List[ParsedChunk]:
        """Feed a token chunk and return any completed parsed chunks."""
        self._buffer += token
        chunks: List[ParsedChunk] = []

        while True:
            if self._in_think:
                end = self._buffer.find(_THINK_CLOSE)
                if end == -1:
                    break
                content = self._buffer[:end]
                self._buffer = self._buffer[end + len(_THINK_CLOSE):]
                self._in_think = False
                chunks.append(ParsedChunk(kind="think", content=content))
            elif self._in_tool:
                end = self._buffer.find(_TOOL_CLOSE)
                if end == -1:
                    break
                content = self._buffer[:end]
                self._buffer = self._buffer[end + len(_TOOL_CLOSE):]
                self._in_tool = False
                chunks.append(ParsedChunk(kind="tool_call", content=content))
            else:
                # Look for next tag
                think_idx = self._buffer.find(_THINK_OPEN)
                tool_idx = self._buffer.find(_TOOL_OPEN)

                # Find earliest tag
                candidates = []
                if think_idx != -1:
                    candidates.append((think_idx, "think"))
                if tool_idx != -1:
                    candidates.append((tool_idx, "tool"))

                if not candidates:
                    break

                candidates.sort()
                idx, kind = candidates[0]

                # Emit preceding text
                if idx > 0:
                    chunks.append(ParsedChunk(kind="text", content=self._buffer[:idx]))

                if kind == "think":
                    self._buffer = self._buffer[idx + len(_THINK_OPEN):]
                    self._in_think = True
                else:
                    self._buffer = self._buffer[idx + len(_TOOL_OPEN):]
                    self._in_tool = True

        return chunks

    def flush(self) -> List[ParsedChunk]:
        """Flush remaining buffer as final chunks."""
        chunks: List[ParsedChunk] = []
        if self._buffer:
            if self._in_think:
                chunks.append(ParsedChunk(kind="think", content=self._buffer, complete=False))
            elif self._in_tool:
                chunks.append(ParsedChunk(kind="tool_call", content=self._buffer, complete=False))
            else:
                chunks.append(ParsedChunk(kind="text", content=self._buffer))
            self._buffer = ""
        self._in_think = False
        self._in_tool = False
        return chunks

    def parse(self, text: str) -> List[ParsedChunk]:
        """Parse a complete string into chunks."""
        chunks = self.feed(text)
        chunks.extend(self.flush())
        return chunks


def parse_stream(text: str) -> List[ParsedChunk]:
    """Convenience: parse a complete string."""
    return StreamParser().parse(text)


def extract_thinking(text: str) -> List[str]:
    """Extract all <think>...</think> contents."""
    return [c.content for c in parse_stream(text) if c.kind == "think"]


def extract_tool_calls(text: str) -> List[str]:
    """Extract all <tool_call>...</tool_call> contents."""
    return [c.content for c in parse_stream(text) if c.kind == "tool_call"]


def main() -> int:
    """Self-test."""
    text = "Hello <think>Let me think...</think> world <tool_call>{\"name\": \"search\"}</tool_call> done"
    chunks = parse_stream(text)
    assert chunks[0].kind == "text" and chunks[0].content == "Hello "
    assert chunks[1].kind == "think" and chunks[1].content == "Let me think..."
    assert chunks[2].kind == "text" and chunks[2].content == " world "
    assert chunks[3].kind == "tool_call" and "search" in chunks[3].content
    assert chunks[4].kind == "text" and chunks[4].content == " done"

    # Incremental feeding
    parser = StreamParser()
    all_chunks = []
    for token in ["Hel", "lo <thi", "nk>reason", "ing</think>", " world"]:
        all_chunks.extend(parser.feed(token))
    all_chunks.extend(parser.flush())
    think_contents = [c.content for c in all_chunks if c.kind == "think"]
    assert think_contents == ["reasoning"]

    print("SILICON-089 PASS: Stream parser verified")
    print("SILICON089_STREAM_PARSER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
