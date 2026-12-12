"""APEX-111: Document & code ingestion for Whisper APEX memory.

Ingestion turns a workspace tree into grounded, retrievable chunks: every
chunk carries its source path, exact character offsets, line span, and a
SHA-256 of its text, so anything a retrieval layer later cites can be
checked against the file on disk - where it is, not just what it says.

Rules are explicit and reported, never silent:

  * Only text-bearing suffixes are ingested; everything else is listed in
    ``skipped`` with a reason. Binary-looking content (NUL bytes) inside an
    allowed suffix is skipped the same way.
  * Encoding is detected honestly: strict UTF-8 first, latin-1 fallback,
    and the encoding actually used is recorded per document.
  * Per-file size caps skip oversized files with a reason instead of
    reading them whole.
  * Chunking is line/paragraph aware with a fixed character overlap, and
    offsets always refer to the decoded text, so a citation span can be
    re-sliced from the source and hash-checked.
  * Re-ingestion is a diff: documents are fingerprinted by full-file
    SHA-256, so a second pass reports added/changed/removed documents
    instead of blindly re-chunking the world.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TEXT_SUFFIXES = frozenset({
    ".py", ".md", ".txt", ".rst", ".json", ".toml", ".yaml", ".yml",
    ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".rs", ".go", ".java",
    ".c", ".h", ".cpp", ".sh", ".ps1", ".ini", ".cfg", ".xml", ".csv",
})
SKIP_DIRS = {"venv", ".git", "node_modules", "target", "__pycache__", ".pytest_cache"}
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_OVERLAP = 200

PathLike = Union[str, Path]


@dataclass(frozen=True)
class Chunk:
    source: str  # workspace-relative POSIX path
    index: int
    start: int  # char offset into decoded text
    end: int  # exclusive
    line_start: int  # 1-based
    line_end: int  # 1-based inclusive
    sha256: str
    text: str

    @property
    def token_estimate(self) -> int:
        return max(1, len(self.text) // 4)

    def to_dict(self) -> Dict:
        return {
            "source": self.source,
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "lines": [self.line_start, self.line_end],
            "sha256": self.sha256,
            "token_estimate": self.token_estimate,
            "text": self.text,
        }


@dataclass(frozen=True)
class DocumentRecord:
    path: str
    sha256: str
    size: int
    mtime_ns: int
    encoding: str
    chunk_count: int


@dataclass
class IngestIndex:
    root: str
    documents: List[DocumentRecord] = field(default_factory=list)
    chunks: List[Chunk] = field(default_factory=list)
    skipped: List[Dict[str, str]] = field(default_factory=list)

    def by_path(self) -> Dict[str, DocumentRecord]:
        return {doc.path: doc for doc in self.documents}

    def chunks_for(self, relative_path: str) -> List[Chunk]:
        return [c for c in self.chunks if c.source == relative_path]

    def find(self, term: str) -> List[Chunk]:
        """Case-insensitive substring search returning grounded chunk refs."""
        if not term:
            return []
        needle = term.lower()
        return [c for c in self.chunks if needle in c.text.lower()]

    def duplicate_chunks(self) -> List[List[str]]:
        """Groups of (path#index) sharing one chunk hash - copy-paste detector."""
        by_hash: Dict[str, List[str]] = {}
        for chunk in self.chunks:
            by_hash.setdefault(chunk.sha256, []).append(f"{chunk.source}#{chunk.index}")
        return [sorted(v) for v in by_hash.values() if len(v) > 1]

    def diff_against(self, previous: "IngestIndex") -> Dict[str, List[str]]:
        before = {d.path: d.sha256 for d in previous.documents}
        now = {d.path: d.sha256 for d in self.documents}
        return {
            "added": sorted(set(now) - set(before)),
            "removed": sorted(set(before) - set(now)),
            "changed": sorted(p for p in set(now) & set(before) if now[p] != before[p]),
            "unchanged": sorted(p for p in set(now) & set(before) if now[p] == before[p]),
        }

    def to_dict(self) -> Dict:
        return {
            "root": self.root,
            "documents": [vars(d) for d in self.documents],
            "chunk_count": len(self.chunks),
            "skipped": self.skipped,
        }


def _decode(data: bytes) -> Tuple[str, str]:
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _is_binary(data: bytes) -> bool:
    sample = data[:8192]
    return b"\x00" in sample


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> List[Chunk]:
    """Split decoded text into line-aware overlapping chunks with exact spans."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    chunks: List[Chunk] = []
    if not text:
        return chunks

    lines = text.splitlines(keepends=True)
    starts = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line)

    def line_at(offset: int) -> int:
        # 1-based line containing offset (last line starting at or before it).
        lo, hi = 0, len(starts) - 1
        result = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if starts[mid] <= offset:
                result = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return result + 1

    start = 0
    index = 0
    total = len(text)
    while start < total:
        end = min(total, start + chunk_size)
        if end < total:
            # Prefer breaking at a newline inside the window for clean spans.
            cut = text.rfind("\n", start + chunk_size // 2, end)
            if cut != -1:
                end = cut + 1
        piece = text[start:end]
        chunks.append(
            Chunk(
                source=source,
                index=index,
                start=start,
                end=end,
                line_start=line_at(start),
                line_end=line_at(max(start, end - 1)),
                sha256=hashlib.sha256(piece.encode("utf-8")).hexdigest(),
                text=piece,
            )
        )
        index += 1
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_file(
    path: PathLike,
    root: PathLike,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> Tuple[Optional[DocumentRecord], List[Chunk], Optional[Dict[str, str]]]:
    """Ingest one file. Returns (record, chunks, skip_reason)."""
    target = Path(path)
    root_path = Path(root).resolve(strict=False)
    try:
        relative = target.resolve(strict=False).relative_to(root_path).as_posix()
    except ValueError:
        return None, [], {"path": str(path), "reason": "outside_root"}
    if target.suffix.lower() not in TEXT_SUFFIXES:
        return None, [], {"path": relative, "reason": "unsupported_suffix"}
    size = target.stat().st_size
    if size > max_file_bytes:
        return None, [], {"path": relative, "reason": f"oversized:{size}>{max_file_bytes}"}
    data = target.read_bytes()
    if _is_binary(data):
        return None, [], {"path": relative, "reason": "binary_content"}
    text, encoding = _decode(data)
    chunks = chunk_text(text, relative, chunk_size=chunk_size, overlap=overlap)
    record = DocumentRecord(
        path=relative,
        sha256=hashlib.sha256(data).hexdigest(),
        size=size,
        mtime_ns=target.stat().st_mtime_ns,
        encoding=encoding,
        chunk_count=len(chunks),
    )
    return record, chunks, None


def ingest_directory(
    root: PathLike,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> IngestIndex:
    """Ingest a whole tree deterministically (sorted, size-capped, reported)."""
    root_path = Path(root).expanduser().resolve(strict=False)
    if not root_path.is_dir():
        raise NotADirectoryError(f"not a directory: {root_path}")
    index = IngestIndex(root=str(root_path))
    for current, dirs, files in _walk(root_path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            record, chunks, skip = ingest_file(
                Path(current) / name,
                root_path,
                chunk_size=chunk_size,
                overlap=overlap,
                max_file_bytes=max_file_bytes,
            )
            if skip is not None:
                index.skipped.append(skip)
            elif record is not None:
                index.documents.append(record)
                index.chunks.extend(chunks)
    index.documents.sort(key=lambda d: d.path)
    index.chunks.sort(key=lambda c: (c.source, c.index))
    return index


def _walk(root: Path):
    import os

    for current, dirs, files in os.walk(root):
        yield Path(current), dirs, files


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Self-check entry point; with a path argument, ingest and summarise it."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        target = Path(args[0])
        if target.is_file():
            record, chunks, skip = ingest_file(target, target.parent)
            print({"record": vars(record) if record else None, "skipped": skip, "chunks": len(chunks)})
        else:
            index = ingest_directory(target)
            print({"documents": len(index.documents), "chunks": len(index.chunks), "skipped": index.skipped})
        print("APEX111_INGEST_OK", file=sys.stderr)
        return 0

    import tempfile

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    with tempfile.TemporaryDirectory(prefix="apex111_") as tmp:
        root = Path(tmp)
        (root / "README.md").write_text("# Title\n\n" + ("word " * 400) + "\n", encoding="utf-8")
        (root / "main.py").write_text("def main():\n    return 'héllo'\n", encoding="utf-8")
        (root / "blob.txt").write_bytes(b"\x00\x01\x02" * 100)
        index = ingest_directory(root)
        check("documents and chunks ingested", len(index.documents) == 2 and len(index.chunks) >= 2)
        check("binary file skipped with reason", any(s["reason"] == "binary_content" for s in index.skipped))
        again = ingest_directory(root)
        diff = again.diff_against(index)
        check("re-ingest diff is clean", diff["added"] == [] and diff["changed"] == [] and diff["removed"] == [])
        (root / "main.py").write_text("def main():\n    return 'changed'\n", encoding="utf-8")
        changed = ingest_directory(root).diff_against(index)
        check("mutation detected by diff", changed["changed"] == ["main.py"])
        hits = index.find("héllo")
        check("grounded find returns chunk refs", len(hits) == 1 and hits[0].source == "main.py")
        readme_chunk = [c for c in index.chunks if c.source == "README.md"][0]
        # Decode raw bytes (not read_text) so spans compare against the exact
        # decoded text chunking saw, CRLF translation included.
        source_now = (root / "README.md").read_bytes().decode("utf-8")
        check("chunk span re-slices exactly from source on disk",
              source_now[readme_chunk.start:readme_chunk.end] == readme_chunk.text)
        check("chunk hash matches its text",
              readme_chunk.sha256 == hashlib.sha256(readme_chunk.text.encode("utf-8")).hexdigest())

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"APEX111_INGEST_FAIL {failed}/{len(checks)}")
        return 1
    print(f"APEX111_INGEST_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
