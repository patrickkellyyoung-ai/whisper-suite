"""WHISP-454 acceptance: std.index file-tree search indexer.

Run: python tests/v02/test_whisp_454_file_index.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.file_index import FileIndex, FileIndexError  # noqa: E402
from whisper_lang.stdlib.fs import Err, Ok  # noqa: E402


def make_tree(root: Path):
    (root / "src").mkdir(parents=True)
    (root / "src" / "lexer.py").write_text(
        "def tokenize(source):\n    tokens = []\n    return tokens\n", encoding="utf-8")
    (root / "src" / "parser.py").write_text(
        "from lexer import tokenize\n\ndef parse(tokens):\n    return tokenize\n",
        encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "guide.md").write_text(
        "# Parser guide\nThe parser consumes lexer tokens.\n", encoding="utf-8")
    (root / "src" / "blob.bin").write_bytes(b"\x00\x01\x02binary tokenize inside")
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "junk.py").write_text("tokenize junk\n", encoding="utf-8")
    return root


def test_build_and_stats():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        assert idx.paths() == ["docs/guide.md", "src/blob.bin", "src/lexer.py", "src/parser.py"]
        st = idx.stats()
        assert st["files"] == 4 and st["binary_files"] == 1
        assert st["extensions"] == {".bin": 1, ".md": 1, ".py": 2}
        assert st["distinct_terms"] > 10
        assert idx.entry("src/lexer.py").line_count == 3
        assert idx.entry("src/blob.bin").binary is True


def test_search_and_semantics_and_snippet():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        hits = idx.search("parser tokens")
        paths = [h.path for h in hits]
        assert "docs/guide.md" in paths and "src/parser.py" in paths
        assert "src/lexer.py" not in paths  # has tokens but no 'parser' term... has 'parser'? no
        guide = [h for h in hits if h.path == "docs/guide.md"][0]
        assert "parser" in guide.snippet.lower()
        assert idx.search("tokenize nonexistentterm") == []
        assert idx.search("!!!") == []
        assert all(h.score > 0 for h in hits)


def test_filename_boost_ranks_first():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        hits = idx.search("lexer")
        assert hits[0].path == "src/lexer.py" and hits[0].name_match is True, hits
        assert hits[0].score > hits[1].score


def test_by_extension_name_recent():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        assert idx.by_extension(".py") == ["src/lexer.py", "src/parser.py"]
        assert idx.by_extension("md") == ["docs/guide.md"]
        assert idx.by_name("*.py") == ["src/lexer.py", "src/parser.py"]
        assert idx.by_name("guide.*") == ["docs/guide.md"]
        # set explicit mtimes: guide newest
        base = time.time() - 1000
        os.utime(root / "src/lexer.py", (base, base))
        os.utime(root / "src/parser.py", (base + 10, base + 10))
        os.utime(root / "src/blob.bin", (base + 10, base + 10))
        os.utime(root / "docs/guide.md", (base + 500, base + 500))
        idx.build()
        assert idx.recent(1) == ["docs/guide.md"]
        try:
            idx.recent(0)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for recent(0)")


def test_binary_not_content_searchable_but_nameable():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        hits = idx.search("tokenize")
        assert "src/blob.bin" not in [h.path for h in hits]  # binary content not tokenized
        assert idx.by_name("blob.bin") == ["src/blob.bin"]


def test_large_files_skipped_and_counted():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        (root / "big.txt").write_text("tokenize " * 100, encoding="utf-8")
        assert (root / "big.txt").stat().st_size > 100
        idx = FileIndex(root, max_bytes=100).build()
        assert "big.txt" not in idx.paths()
        assert idx.stats()["skipped_large"] >= 1
        assert "big.txt" not in [h.path for h in idx.search("tokenize")]


def test_refresh_detects_changes():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        assert idx.refresh().total_changes == 0
        (root / "src" / "newmod.py").write_text("tokenize new module\n", encoding="utf-8")
        (root / "docs" / "guide.md").write_text("# Changed\nbrand new lexer prose here\n",
                                                encoding="utf-8")
        (root / "src" / "parser.py").unlink()
        report = idx.refresh()
        assert report.added == 1 and report.removed == 1 and report.changed == 1, report
        assert "src/newmod.py" in idx.paths() and "src/parser.py" not in idx.paths()
        hits = idx.search("lexer prose")
        assert hits and hits[0].path == "docs/guide.md"


def test_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        idx = FileIndex(root).build()
        before = [(h.path, h.score) for h in idx.search("parser tokens")]
        path = Path(td) / "index.json"
        r = idx.save(path)
        assert isinstance(r, Ok) and path.is_file()
        loaded = FileIndex.load(path, root=root)
        assert isinstance(loaded, Ok), loaded
        idx2 = loaded.value
        assert idx2.paths() == idx.paths()
        after = [(h.path, h.score) for h in idx2.search("parser tokens")]
        assert before == after
        assert isinstance(FileIndex.load(Path(td) / "missing.json"), Err)
        bad = Path(td) / "bad.json"
        bad.write_text('{"format": "nope"}', encoding="utf-8")
        r2 = FileIndex.load(bad, root=root)
        assert isinstance(r2, Err) and r2.error.code == "EFORMAT"


def test_missing_root_raises():
    try:
        FileIndex("/definitely/not/a/real/dir-xyz")
    except FileIndexError:
        pass
    else:
        raise AssertionError("expected FileIndexError for missing root")


def test_limit_and_empty_tree():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "empty"
        root.mkdir()
        idx = FileIndex(root).build()
        assert len(idx) == 0 and idx.search("anything") == []
        assert idx.stats()["files"] == 0
        root2 = make_tree(Path(td) / "tree")
        idx2 = FileIndex(root2).build()
        assert len(idx2.search("tokenize", limit=1)) == 1
        try:
            idx2.search("tokenize", limit=0)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for limit=0")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-454 PASS: std.index ({len(tests)} tests) - file-tree inverted index search")
    print("WHISP454_FILE_INDEX_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
