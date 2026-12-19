"""Lossless character-bounded text windows with exact overlap and source offsets.

Boundaries: character (fixed windows), word (prefer whitespace), paragraph
(prefer blank lines). Oversized words/paragraphs fall back to fixed windows.
Offsets and overlap count Unicode code points, not bytes, graphemes or tokens.
No whitespace is stripped; repeated overlap is the only duplicated content.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pathlib import Path

from whisper_lang.stdlib.data_formats import to_value
from whisper_lang.stdlib.text_lib import err
from whisper_lang.vm.values import Int, Result, Str

__all__ = ["split", "chunks"]


class _SplitError(ValueError):
    pass


def _text(value, name):
    if isinstance(value, Str):
        return value.text
    if isinstance(value, str):
        return value
    raise _SplitError(f"{name} must be str or Str")


def _integer(value, name):
    if isinstance(value, Int):
        value = value.n
    if isinstance(value, bool) or not isinstance(value, int):
        raise _SplitError(f"{name} must be int or Int")
    return value


def _end(text, start, hard_end, overlap, boundary):
    minimum = start + overlap + 1
    if boundary == "word":
        for end in range(hard_end, minimum - 1, -1):
            if text[end - 1].isspace():
                if end < len(text) and text[end - 1:end + 1] == "\r\n":
                    continue
                return end
    elif boundary == "paragraph":
        candidates = []
        for separator in ("\n\n", "\r\n\r\n"):
            index = text.rfind(separator, max(start, minimum - len(separator)), hard_end)
            end = index + len(separator)
            if index >= start and end >= minimum:
                candidates.append(end)
        if candidates:
            return max(candidates)
    return hard_end


def _records(text, chunk_size, overlap, boundary):
    text = _text(text, "text")
    size = _integer(chunk_size, "chunk_size")
    overlap = _integer(overlap, "overlap")
    boundary = _text(boundary, "boundary")
    if size < 1 or not 0 <= overlap < size:
        raise _SplitError("require chunk_size >= 1 and 0 <= overlap < chunk_size")
    if boundary not in ("character", "word", "paragraph"):
        raise _SplitError("boundary must be character, word or paragraph")
    records = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _end(text, start, end, overlap, boundary)
        records.append({"index": len(records), "start": start, "end": end, "text": text[start:end]})
        if end == len(text):
            break
        start = end - overlap
    return records


def chunks(text, chunk_size=1000, overlap=100, boundary="word") -> Result:
    """Result[List[Map{index,start,end,text}]]; all offsets refer to the input."""
    try:
        return Result(True, to_value(_records(text, chunk_size, overlap, boundary)))
    except _SplitError as exc:
        return err("text_ai_bad_option", str(exc))


def split(text, chunk_size=1000, overlap=100, boundary="word") -> Result:
    """Result[List[Str]] with the same windows as chunks()."""
    try:
        return Result(True, to_value([record["text"] for record in _records(text, chunk_size, overlap, boundary)]))
    except _SplitError as exc:
        return err("text_ai_bad_option", str(exc))


EXPORTS = {name: globals()[name] for name in __all__}


def main() -> int:
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_368_text_ai.py"), "-q"])
    if result == 0:
        print("WHISP368_TEXT_AI_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
