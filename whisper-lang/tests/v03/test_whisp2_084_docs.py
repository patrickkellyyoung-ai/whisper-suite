"""WHISP2-084-R2: Self-hosting architecture & bootstrap guide tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_import_docs_selfhost():
    """docs_selfhost module can be imported."""
    from whisper_lang.selfhost import docs_selfhost
    assert hasattr(docs_selfhost, "generate_docs")
    assert hasattr(docs_selfhost, "main")


def test_generate_docs_writes_file():
    """generate_docs writes SELF_HOSTING.md to disk."""
    import tempfile
    from whisper_lang.selfhost.docs_selfhost import generate_docs
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "SELF_HOSTING.md"
        path = generate_docs(out)
        assert path == out
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Whisper Lang v2.0 Self-Hosting Architecture" in content
        assert "Stage 0" in content
        assert "Stage 1" in content
        assert "Stage 2" in content


def test_generate_docs_contains_architecture():
    """Generated docs describe all architecture layers."""
    import tempfile
    from whisper_lang.selfhost.docs_selfhost import generate_docs
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "SELF_HOSTING.md"
        generate_docs(out)
        content = out.read_text(encoding="utf-8")
        assert "bootstrap_stage1.py" in content
        assert "whc.wh" in content
        assert "lexer.wh" in content
        assert "typechecker.wh" in content
        assert "whir_opt.wh" in content
        assert "native_codegen.wh" in content
        assert "wasm_emit.wh" in content


def test_main_entrypoint_returns_zero():
    """main() returns 0 on success."""
    import tempfile
    from whisper_lang.selfhost.docs_selfhost import main
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "SELF_HOSTING.md"
        # Call main with the output path
        import sys
        old_argv = sys.argv
        sys.argv = ["docs_selfhost.py", str(out)]
        try:
            rc = main()
        finally:
            sys.argv = old_argv
        assert rc == 0


def main() -> int:
    import pytest
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == 0:
        print("WHISP2-084-R2_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
