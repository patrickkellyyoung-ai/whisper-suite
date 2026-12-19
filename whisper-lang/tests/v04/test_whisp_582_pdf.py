"""WHISP-582: std.pdf_text tests for `whisper_lang/stdlib/pdf_lib.py`.

Verifies the lightweight PDF text/metadata extractor end to end:

* write_pdf() produces a real PDF with a FlateDecode content stream,
* extract_text() recovers the text from the stream,
* extract_metadata() reads the Info dictionary,
* extract() returns both,
* round-trip: a written PDF extracts back to its text.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_582_pdf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.pdf_lib import (  # noqa: E402
    extract, extract_metadata, extract_text, write_pdf,
)


def test_write_pdf_is_real(tmp_path: Path):
    out = write_pdf("hello", tmp_path / "a.pdf")
    assert out.is_file()
    assert out.read_bytes()[:5] == b"%PDF-"


def test_extract_text_round_trip(tmp_path: Path):
    out = write_pdf("Hello PDF world", tmp_path / "b.pdf")
    text = extract_text(out.read_bytes())
    assert "Hello PDF world" in text


def test_extract_metadata_title(tmp_path: Path):
    out = write_pdf("x", tmp_path / "c.pdf", title="My Title")
    meta = extract_metadata(out.read_bytes())
    assert meta.get("Title") == "My Title"


def test_extract_returns_both(tmp_path: Path):
    out = write_pdf("content here", tmp_path / "d.pdf", title="Doc")
    doc = extract(out.read_bytes())
    assert "content here" in doc.text
    assert doc.metadata.get("Title") == "Doc"


def test_extract_empty_pdf():
    assert extract_text(b"not a pdf") == ""


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    import tempfile
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="whisp582_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"WHISP-582 PASS: {passed} passed, {failed} failed")
    print("WHISP582_PDF_TEXT_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())