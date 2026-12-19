"""Streaming reasoning-tag parser and display filter for Whisper AI output.

Reasoning models emit a single token stream in which private chain-of-thought
is wrapped in ``<think> ... </think>`` and the user-visible answer follows
outside the tags.  Consumers (CLI renderer, LSP hover, notebook view) receive
that stream in arbitrary chunks -- a chunk may end in the middle of a tag, and
a tag may be split over three or more chunks -- so a naive ``str.split`` loses
or misplaces text.

This module provides:

* :class:`Segment` -- an immutable ``(kind, text)`` pair where ``kind`` is
  ``"reasoning"`` or ``"answer"``.
* :class:`ThinkParser` -- an incremental parser with ``feed(chunk)`` and
  ``flush()`` that never emits a partial tag and never drops a character.
* :func:`parse` -- one-shot convenience wrapper returning a :class:`ParsedMessage`.
* :class:`ReasoningFilter` -- a display filter whose ``feed()`` returns only
  the answer text, suitable for ``print`` style streaming.
* :func:`strip_reasoning` / :func:`extract_reasoning` -- string helpers.

Guarantees
----------
For any partition of an input string into chunks, the concatenation of all
segment text equals the input with only the tag markers removed.  Emitted text
is therefore never duplicated and never lost, regardless of where the chunk
boundaries fall.

Example
-------
>>> p = ThinkParser()
>>> p.feed("Thinking... 42")
[Segment(kind='reasoning', text='Thinking...'), Segment(kind='answer', text=' 42')]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Sequence, Tuple

__all__ = [
    "ANSWER",
    "REASONING",
    "Segments",
    "Segment",
    "ParsedMessage",
    "ThinkParser",
    "ReasoningFilter",
    "parse",
    "strip_reasoning",
    "extract_reasoning",
    "PASS_TOKEN",
]

REASONING = "reasoning"
ANSWER = "answer"

DEFAULT_OPEN_TAG = "<" + "think" + ">"
DEFAULT_CLOSE_TAG = "</" + "think" + ">"

PASS_TOKEN = "WHISP-363 PASS"


@dataclass(frozen=True)
class Segment:
    """One contiguous run of text attributed to a single channel."""

    kind: str
    text: str

    def __post_init__(self) -> None:
        if self.kind not in (REASONING, ANSWER):
            raise ValueError(f"unknown segment kind: {self.kind!r}")
        if not isinstance(self.text, str):
            raise TypeError("segment text must be str")

    def __len__(self) -> int:
        return len(self.text)


Segments = Tuple[Segment, ...]


@dataclass(frozen=True)
class ParsedMessage:
    """Result of parsing a complete message in one shot."""

    segments: Segments
    reasoning: str
    answer: str
    unterminated: bool = False

    @property
    def has_reasoning(self) -> bool:
        return bool(self.reasoning)

    def __iter__(self) -> Iterator[Segment]:
        return iter(self.segments)


def _partial_prefix_length(text: str, tag: str) -> int:
    """Length of the longest suffix of ``text`` that starts ``tag``.

    Only proper prefixes count: a fully present tag is handled by ``find``
    before this helper is consulted.
    """
    limit = min(len(text), len(tag) - 1)
    for size in range(limit, 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


class ThinkParser:
    """Incremental splitter for reasoning vs answer channels.

    Parameters
    ----------
    open_tag, close_tag:
        Marker strings.  Defaults are the ``think`` tags.
    case_sensitive:
        When false, tags are matched case-insensitively.  Matching is done on
        a casefolded copy of the buffer while emission still uses original
        text, so no characters are altered.

    Attributes
    ----------
    mode:
        Current channel, ``REASONING`` or ``ANSWER``.
    unterminated:
        True after :meth:`flush` if the stream ended inside a reasoning block.
    """

    def __init__(
        self,
        open_tag: str = DEFAULT_OPEN_TAG,
        close_tag: str = DEFAULT_CLOSE_TAG,
        *,
        case_sensitive: bool = True,
    ) -> None:
        if not open_tag or not close_tag:
            raise ValueError("tags must be non-empty strings")
        if not isinstance(open_tag, str) or not isinstance(close_tag, str):
            raise TypeError("tags must be strings")
        self.open_tag = open_tag
        self.close_tag = close_tag
        self.case_sensitive = bool(case_sensitive)
        self.mode = ANSWER
        self.unterminated = False
        self._buffer = ""
        self._emitted: List[Segment] = []
        self._reasoning: List[str] = []
        self._answer: List[str] = []

    # -- internals ---------------------------------------------------------
    def _find(self, haystack: str, needle: str) -> int:
        if self.case_sensitive:
            return haystack.find(needle)
        return haystack.casefold().find(needle.casefold())

    def _emit(self, kind: str, text: str) -> None:
        if not text:
            return
        self._emitted.append(Segment(kind, text))
        (self._reasoning if kind == REASONING else self._answer).append(text)

    def _drain(self) -> None:
        while self._buffer:
            if self.mode == ANSWER:
                index = self._find(self._buffer, self.open_tag)
                if index >= 0:
                    self._emit(ANSWER, self._buffer[:index])
                    self._buffer = self._buffer[index + len(self.open_tag):]
                    self.mode = REASONING
                    continue
                hold = _partial_prefix_length(self._buffer, self.open_tag)
                self._emit(ANSWER, self._buffer[: len(self._buffer) - hold])
                self._buffer = self._buffer[len(self._buffer) - hold:]
                return
            index = self._find(self._buffer, self.close_tag)
            if index >= 0:
                self._emit(REASONING, self._buffer[:index])
                self._buffer = self._buffer[index + len(self.close_tag):]
                self.mode = ANSWER
                continue
            hold = _partial_prefix_length(self._buffer, self.close_tag)
            self._emit(REASONING, self._buffer[: len(self._buffer) - hold])
            self._buffer = self._buffer[len(self._buffer) - hold:]
            return

    # -- public API --------------------------------------------------------
    def feed(self, chunk: str) -> Segments:
        """Consume one chunk and return the segments it completed."""
        if not isinstance(chunk, str):
            raise TypeError("chunk must be str")
        if not chunk:
            return ()
        before = len(self._emitted)
        self._buffer += chunk
        self._drain()
        return tuple(self._emitted[before:])

    def flush(self) -> Segments:
        """Emit any buffered partial text at end of stream.

        A stream that ends inside a reasoning block keeps its text (it is real
        model output) and sets :attr:`unterminated`; a trailing partial tag
        prefix in answer mode is emitted as plain answer text.
        """
        before = len(self._emitted)
        if self._buffer:
            self._emit(self.mode, self._buffer)
            self._buffer = ""
        if self.mode == REASONING:
            self.unterminated = True
        return tuple(self._emitted[before:])

    def feed_all(self, chunks: Iterable[str]) -> Segments:
        out: List[Segment] = []
        for chunk in chunks:
            out.extend(self.feed(chunk))
        out.extend(self.flush())
        return tuple(out)

    @property
    def pending(self) -> str:
        """Text held back because it may be a partial tag."""
        return self._buffer

    @property
    def segments(self) -> Segments:
        return tuple(self._emitted)

    @property
    def reasoning(self) -> str:
        return "".join(self._reasoning)

    @property
    def answer(self) -> str:
        return "".join(self._answer)

    def to_message(self) -> ParsedMessage:
        if self._buffer:
            raise RuntimeError("buffer not flushed; call flush() first")
        return ParsedMessage(
            segments=self.segments,
            reasoning=self.reasoning,
            answer=self.answer,
            unterminated=self.unterminated,
        )


def parse(
    text: str,
    *,
    open_tag: str = DEFAULT_OPEN_TAG,
    close_tag: str = DEFAULT_CLOSE_TAG,
    case_sensitive: bool = True,
) -> ParsedMessage:
    """Parse an entire message and return text split by channel."""
    parser = ThinkParser(open_tag, close_tag, case_sensitive=case_sensitive)
    parser.feed(text)
    parser.flush()
    return parser.to_message()


class ReasoningFilter:
    """Display filter that forwards only user-visible answer text.

    Useful in front of any streaming sink: feed raw model chunks, print what
    comes back.  Reasoning text is counted but never forwarded.
    """

    def __init__(
        self,
        open_tag: str = DEFAULT_OPEN_TAG,
        close_tag: str = DEFAULT_CLOSE_TAG,
        *,
        case_sensitive: bool = True,
        placeholder: str = "",
    ) -> None:
        self._parser = ThinkParser(open_tag, close_tag, case_sensitive=case_sensitive)
        self.placeholder = placeholder
        self._announced = False
        self.reasoning_chars = 0

    def feed(self, chunk: str) -> str:
        out: List[str] = []
        for seg in self._parser.feed(chunk):
            if seg.kind == ANSWER:
                out.append(seg.text)
            else:
                self.reasoning_chars += len(seg.text)
                if self.placeholder and not self._announced:
                    out.append(self.placeholder)
                    self._announced = True
        return "".join(out)

    def flush(self) -> str:
        out = "".join(s.text for s in self._parser.flush() if s.kind == ANSWER)
        return out

    @property
    def unterminated(self) -> bool:
        return self._parser.unterminated


def strip_reasoning(text: str, *, separator: str = "") -> str:
    """Return only the answer channel of ``text``."""
    message = parse(text)
    pieces = [s.text for s in message.segments if s.kind == ANSWER]
    return separator.join(pieces).strip()


def extract_reasoning(text: str, *, separator: str = "\n") -> str:
    """Return only the reasoning channel of ``text``."""
    message = parse(text)
    pieces = [s.text for s in message.segments if s.kind == REASONING]
    return separator.join(pieces).strip()


def iter_chunks(text: str, size: int) -> Iterator[str]:
    """Split ``text`` into fixed-size chunks (helper for callers/tests)."""
    if size <= 0:
        raise ValueError("size must be positive")
    for start in range(0, len(text), size):
        yield text[start:start + size]


def main(argv: Sequence[str] | None = None) -> int:
    """Demo entry point: parse a sample stream in awkward chunk sizes."""
    sample = (
        DEFAULT_OPEN_TAG + "Adding 40 and 2 gives 42."
        + DEFAULT_CLOSE_TAG + "42 is the answer.\n"
        + DEFAULT_OPEN_TAG + "Sanity check passed." + DEFAULT_CLOSE_TAG
        + "Done."
    )
    parser = ThinkParser()
    print("chunks:")
    for chunk in iter_chunks(sample, 3):
        for seg in parser.feed(chunk):
            print(f"  {seg.kind:>9}: {seg.text!r}")
    for seg in parser.flush():
        print(f"  {seg.kind:>9}: {seg.text!r}")
    message = parser.to_message()
    print("reasoning:", message.reasoning.strip())
    print("answer:", message.answer.strip())
    print("unterminated:", message.unterminated)
    assert message.reasoning == "Adding 40 and 2 gives 42.Sanity check passed."
    assert message.answer.strip() == "42 is the answer.\nDone."
    display = ReasoningFilter()
    filtered = display.feed(sample) + display.flush()
    print("filtered:", repr(filtered))
    assert DEFAULT_OPEN_TAG not in filtered and "Adding 40" not in filtered
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
