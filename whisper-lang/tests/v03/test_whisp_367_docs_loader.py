import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.docs_loader import load_directory, load_document


def test_docs_loader():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "notes.md").write_text("# Whisper\nDocs", encoding="utf-8")
        (d / "readme.txt").write_text("hello txt", encoding="utf-8")
        (d / "sample.pdf").write_bytes(b"%PDF-1.4\n(Hello PDF World) Tj\n%%EOF")

        docs = load_directory(d)
        assert len(docs) == 3
        pdf_doc = load_document(d / "sample.pdf")
        assert "Hello PDF World" in pdf_doc.text


if __name__ == "__main__":
    test_docs_loader()
    print("WHISP-367_PASS")
