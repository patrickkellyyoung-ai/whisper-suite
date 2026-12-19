"""Split native reasoning markers across arbitrary generation chunk boundaries."""
from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

_OPEN = "<think>"
_CLOSE = "</think>"


class ReasoningSplitter:
    """Keep only a partial marker buffered, never an entire reasoning block."""

    def __init__(self) -> None:
        self._tail = ""
        self._reasoning = False

    def feed(self, chunk: str) -> Iterator[tuple[str, str]]:
        text = self._tail + chunk
        self._tail = ""
        offset = 0
        while offset < len(text):
            marker = _CLOSE if self._reasoning else _OPEN
            field = "reasoning_content" if self._reasoning else "content"
            index = text.find(marker, offset)
            if index != -1:
                if index > offset:
                    yield field, text[offset:index]
                offset = index + len(marker)
                self._reasoning = not self._reasoning
                continue
            tail_limit = min(len(text) - offset, len(marker) - 1)
            for size in range(tail_limit, 0, -1):
                if text.endswith(marker[:size]):
                    self._tail = text[-size:]
                    break
            end = len(text) - len(self._tail)
            if end > offset:
                yield field, text[offset:end]
            break

    def finish(self) -> Iterator[tuple[str, str]]:
        """Preserve a truncated marker as literal text in its current channel."""
        tail, self._tail = self._tail, ""
        field = "reasoning_content" if self._reasoning else "content"
        self._reasoning = False
        if tail:
            yield field, tail


def split_reasoning(chunks: Iterable[str]) -> Iterator[tuple[str, str]]:
    splitter = ReasoningSplitter()
    for chunk in chunks:
        yield from splitter.feed(chunk)
    yield from splitter.finish()


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_think_splitter.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_088_OK: reasoning split across chunks and OpenAI response modes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
