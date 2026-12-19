import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.pdf_lib import extract_pdf_metadata, extract_pdf_text


def test_pdf_lib():
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "doc.pdf"
        pdf.write_bytes(
            b"%PDF-1.4\n/Title (Whisper Spec)\n/Author (Andy)\n(Hello PDF) Tj\n%%EOF"
        )
        txt = extract_pdf_text(pdf)
        assert "Hello PDF" in txt
        meta = extract_pdf_metadata(pdf)
        assert meta["title"] == "Whisper Spec"
        assert meta["author"] == "Andy"


if __name__ == "__main__":
    test_pdf_lib()
    print("WHISP-582_PASS")
