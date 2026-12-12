"""APEX-111 acceptance tests: document & code ingestion."""

import hashlib
import json

import pytest

from apex.memory.ingest import (
    chunk_text,
    ingest_directory,
    ingest_file,
)


def _tree(tmp_path):
    (tmp_path / "README.md").write_text("# Title\n\n" + ("alpha beta gamma\n" * 120), encoding="utf-8")
    (tmp_path / "main.py").write_text("def main():\n    return 42\n", encoding="utf-8")
    (tmp_path / "data.json").write_text(json.dumps({"k": [1, 2, 3]}), encoding="utf-8")
    return tmp_path


def test_ingests_documents_with_grounded_spans(tmp_path):
    _tree(tmp_path)
    index = ingest_directory(tmp_path)
    assert [d.path for d in index.documents] == ["README.md", "data.json", "main.py"]
    for chunk in index.chunks:
        # Decode raw bytes: spans refer to the decoded text exactly as
        # ingested, independent of platform newline translation in read_text.
        source_text = (tmp_path / chunk.source).read_bytes().decode("utf-8")
        assert source_text[chunk.start:chunk.end] == chunk.text
        assert chunk.sha256 == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        assert 1 <= chunk.line_start <= chunk.line_end


def test_chunking_covers_text_with_overlap(tmp_path):
    text = "".join(f"line {i}\n" for i in range(500))
    chunks = chunk_text(text, "big.txt", chunk_size=200, overlap=50)
    assert len(chunks) >= 3
    starts = [c.start for c in chunks]
    assert starts[0] == 0
    assert chunks[-1].end == len(text)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:])), "chunks must overlap"
    assert all(len(c.text) <= 200 for c in chunks)


def test_binary_and_unsupported_suffixes_skipped_with_reasons(tmp_path):
    (tmp_path / "blob.py").write_bytes(b"\x00\x01\x02" * 100)
    (tmp_path / "image.png").write_bytes(b"\x89PNG" + b"\x00" * 50)
    (tmp_path / "ok.txt").write_text("hello\n", encoding="utf-8")
    index = ingest_directory(tmp_path)
    reasons = {s["path"]: s["reason"] for s in index.skipped}
    assert reasons["blob.py"] == "binary_content"
    assert reasons["image.png"] == "unsupported_suffix"
    assert [d.path for d in index.documents] == ["ok.txt"]


def test_latin1_fallback_encoding_recorded(tmp_path):
    (tmp_path / "old.txt").write_bytes("café résumé".encode("latin-1"))
    index = ingest_directory(tmp_path)
    record = index.by_path()["old.txt"]
    assert record.encoding == "latin-1"
    assert "café" in index.chunks[0].text


def test_oversized_file_skipped_not_read(tmp_path):
    (tmp_path / "big.txt").write_text("x" * 5000, encoding="utf-8")
    index = ingest_directory(tmp_path, max_file_bytes=1000)
    assert index.documents == []
    assert index.skipped[0]["reason"].startswith("oversized:")


def test_outside_root_rejected(tmp_path):
    outside = tmp_path.parent / "outside-secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    record, chunks, skip = ingest_file(outside, tmp_path)
    assert record is None and chunks == []
    assert skip["reason"] == "outside_root"


def test_reingest_diff_added_changed_removed(tmp_path):
    _tree(tmp_path)
    first = ingest_directory(tmp_path)
    (tmp_path / "main.py").write_text("def main():\n    return 43\n", encoding="utf-8")
    (tmp_path / "new.md").write_text("# new\n", encoding="utf-8")
    (tmp_path / "data.json").unlink()
    second = ingest_directory(tmp_path)
    diff = second.diff_against(first)
    assert diff["added"] == ["new.md"]
    assert diff["changed"] == ["main.py"]
    assert diff["removed"] == ["data.json"]
    assert diff["unchanged"] == ["README.md"]


def test_find_returns_grounded_refs(tmp_path):
    _tree(tmp_path)
    index = ingest_directory(tmp_path)
    hits = index.find("ALPHA")
    assert hits, "case-insensitive find must hit README"
    assert all(h.source == "README.md" for h in hits)
    assert index.find("no-such-term") == []
    assert index.find("") == []


def test_duplicate_chunk_detection(tmp_path):
    body = "identical payload line\n" * 50
    (tmp_path / "a.txt").write_text(body, encoding="utf-8")
    (tmp_path / "b.txt").write_text(body, encoding="utf-8")
    index = ingest_directory(tmp_path, chunk_size=10_000)
    groups = index.duplicate_chunks()
    assert groups == [["a.txt#0", "b.txt#0"]]


def test_empty_file_and_empty_dir(tmp_path):
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    index = ingest_directory(tmp_path)
    record = index.by_path()["empty.txt"]
    assert record.chunk_count == 0
    assert record.sha256 == hashlib.sha256(b"").hexdigest()
    with pytest.raises(NotADirectoryError):
        ingest_directory(tmp_path / "missing")


def test_invalid_chunk_parameters():
    with pytest.raises(ValueError):
        chunk_text("abc", "x.txt", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", "x.txt", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("abc", "x.txt", chunk_size=10, overlap=-1)
