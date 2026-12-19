"""Generate real PDF and DOCX attachments, then extract their contents."""
import pytest
from docx import Document
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

import doc_extractor
from doc_extractor import extract_document


def test_real_docx_prose_and_multicell_table(tmp_path):
    dest = tmp_path / "report.docx"
    doc = Document()
    doc.add_paragraph("Quarterly report")
    table = doc.add_table(rows=2, cols=2)
    for row, labels in zip(table.rows, [("Region", "Total"), ("North", "12")]):
        for cell, label in zip(row.cells, labels):
            cell.text = label
    doc.add_paragraph("End.")
    doc.save(dest)
    result = extract_document(dest)
    assert result.text == "Quarterly report\n\nEnd."
    assert result.tables == ((("Region", "Total"), ("North", "12")),)


def test_real_pdf_text_and_grid_table(tmp_path):
    dest = tmp_path / "report.pdf"
    table = Table([["Region", "Total"], ["West", "19"]])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
    SimpleDocTemplate(str(dest)).build([Paragraph("Inventory", getSampleStyleSheet()["Normal"]), table])
    result = extract_document(dest)
    assert "Inventory" in result.text
    assert result.tables == ((("Region", "Total"), ("West", "19")),)


def test_invalid_document_and_expansion_limit(tmp_path, monkeypatch):
    dest = tmp_path / "broken.docx"
    dest.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Cannot read DOCX"):
        extract_document(dest)
    Document().save(dest)
    monkeypatch.setattr(doc_extractor, "MAX_DOCX_EXPANDED_BYTES", 100)
    with pytest.raises(ValueError, match="archive size limit"):
        extract_document(dest)
    invalid_pdf = tmp_path / "broken.pdf"
    invalid_pdf.write_bytes(b"not a PDF")
    with pytest.raises(ValueError, match="Cannot read PDF"):
        extract_document(invalid_pdf)
