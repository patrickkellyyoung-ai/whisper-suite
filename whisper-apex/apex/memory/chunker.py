"""Split a source into chunks whose refs stay put when other text changes."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.contracts import ApexError


@dataclass(frozen=True)
class Chunk:
    ref: str
    source_id: str
    index: int
    text: str
    start: int
    end: int


def _ref(source_id: str, text: str, occurrence: int) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{source_id}:{digest}:{occurrence}"


class ChunkIndex:
    def __init__(self):
        self.by_ref: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self.by_ref[chunk.ref] = chunk

    def get(self, ref: str) -> Chunk:
        if ref not in self.by_ref:
            raise ApexError("missing", ref)
        return self.by_ref[ref]


def chunk_text(source_id: str, text: str, size: int = 240, overlap: int = 40) -> list[Chunk]:
    if not source_id:
        raise ApexError("malformed", "source_id is required")
    if size < 1 or overlap < 0 or overlap >= size:
        raise ApexError("malformed", "size must exceed overlap")
    pieces: list[tuple[int, str]] = []
    cursor = 0
    for para in text.split("\n\n"):
        start = text.find(para, cursor)
        if start < 0:
            start = cursor
        body = para.strip()
        if not body:
            cursor = start + len(para)
            continue
        if len(body) <= size:
            pieces.append((start, body))
        else:
            step = size - overlap
            offset = 0
            while offset < len(body):
                window = body[offset:offset + size]
                pieces.append((start + offset, window))
                if offset + size >= len(body):
                    break
                offset += step
        cursor = start + len(para)
    seen: dict[str, int] = {}
    chunks: list[Chunk] = []
    for index, (start, body) in enumerate(pieces):
        occurrence = seen.get(body, 0)
        seen[body] = occurrence + 1
        chunks.append(Chunk(
            ref=_ref(source_id, body, occurrence),
            source_id=source_id,
            index=index,
            text=body,
            start=start,
            end=start + len(body),
        ))
    return chunks


def main() -> None:
    original = "Alpha paragraph stays.\n\nBeta paragraph is the stable one.\n\nGamma ends here."
    first = chunk_text("notes", original)
    again = chunk_text("notes", original)
    if [c.ref for c in first] != [c.ref for c in again]:
        raise SystemExit("refs changed on an identical document")
    edited = "A brand new opening.\n\n" + original
    later = chunk_text("notes", edited)
    first_refs = {c.text: c.ref for c in first}
    later_refs = {c.text: c.ref for c in later}
    for text, ref in first_refs.items():
        if later_refs.get(text) != ref:
            raise SystemExit(f"ref moved for {text!r}")
    index = ChunkIndex()
    index.add(later)
    if index.get(first_refs["Beta paragraph is the stable one."]).text != "Beta paragraph is the stable one.":
        raise SystemExit("index missed the stable chunk")
    long = "word " * 80
    windows = chunk_text("long", long.strip(), size=50, overlap=10)
    if len(windows) < 2:
        raise SystemExit("long text was not windowed")
    if windows[1].start <= windows[0].start:
        raise SystemExit("windows did not advance")
    print(f"chunks={len(later)} stable={len(first_refs)} windows={len(windows)}")
    print("APEX-112_OK")
    print("PASS")


if __name__ == "__main__":
    main()
