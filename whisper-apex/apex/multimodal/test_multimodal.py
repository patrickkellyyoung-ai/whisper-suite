"""APEX2-111-R2: regression coverage for real image and document attachments."""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import pytest
from docx import Document
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.multimodal import doc_extractor, vision_payload


def test_webp_transcodes_into_openai_content_without_format_guessing():
    buffer = io.BytesIO()
    Image.new("RGB", (37, 89), "orange").save(buffer, format="WEBP", lossless=True)
    part = vision_payload.image_part(buffer.getvalue(), max_edge=50, detail="low")
    wire = json.loads(json.dumps({"role": "user", "content": [{"type": "text", "text": "Describe this"}, part]}))
    attachment = wire["content"][1]["image_url"]
    prefix, data = attachment["url"].split(",", 1)
    assert prefix == "data:image/jpeg;base64" and attachment["detail"] == "low"
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as pixels:
        assert pixels.size == (21, 50)
        red, green, blue = pixels.getpixel((10, 25))
        assert red > 230 and 135 < green < 185 and blue < 25


def test_decoded_pixel_limit_precedes_image_resize(monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    monkeypatch.setattr(vision_payload, "MAX_PIXELS", 399)
    with pytest.raises(ValueError, match="pixel limit"):
        vision_payload.image_part(buffer.getvalue(), max_edge=4)


def test_pdf_page_limit_and_blank_pages(tmp_path, monkeypatch):
    path = tmp_path / "multipage.pdf"
    canvas = Canvas(str(path))
    canvas.showPage()
    canvas.drawString(20, 500, "Second page")
    canvas.showPage()
    canvas.save()
    context = doc_extractor.extract_document(path)
    assert context.text == "Second page" and context.tables == ()
    monkeypatch.setattr(doc_extractor, "MAX_PAGES", 1)
    with pytest.raises(ValueError, match="page limit"):
        doc_extractor.extract_document(path)


def test_docx_limit_counts_table_cells_not_just_prose(tmp_path, monkeypatch):
    path = tmp_path / "table-only.docx"
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "first"
    table.cell(0, 1).text = "second"
    doc.save(path)
    context = doc_extractor.extract_document(path)
    assert context.text == "" and context.tables == ((("first", "second"),),)
    monkeypatch.setattr(doc_extractor, "MAX_CHARS", 8)
    with pytest.raises(ValueError, match="context limit"):
        doc_extractor.extract_document(path)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-111-R2 MULTIMODAL REGRESSIONS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
