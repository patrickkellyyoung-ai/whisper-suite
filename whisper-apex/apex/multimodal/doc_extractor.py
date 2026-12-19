"""Extract bounded text and tables from PDF and DOCX attachments."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

MAX_BYTES = 16 * 1024 * 1024
MAX_DOCX_EXPANDED_BYTES = 64 * 1024 * 1024
MAX_CHARS = 100_000
MAX_PAGES = 100


@dataclass(frozen=True)
class DocumentContext:
    text: str
    tables: tuple[tuple[tuple[str, ...], ...], ...]


def extract_document(source: Path) -> DocumentContext:
    suffix = source.suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise ValueError(f"Unsupported document extension: {suffix}")
    with source.open("rb") as file:
        data = file.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Attachment must be nonempty and no larger than 16 MiB")
    stream = io.BytesIO(data)
    paragraphs: list[str] = []
    tables: list[tuple[tuple[str, ...], ...]] = []
    remaining = MAX_CHARS

    def consume(text: str) -> str:
        nonlocal remaining
        remaining -= len(text)
        if remaining < 0:
            raise ValueError("Extracted text and tables exceed the context limit")
        return text

    if suffix == ".docx":
        from docx import Document
        from docx.opc.exceptions import PackageNotFoundError
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        from lxml.etree import XMLSyntaxError

        try:
            with ZipFile(stream) as package:
                if sum(member.file_size for member in package.infolist()) > MAX_DOCX_EXPANDED_BYTES:
                    raise ValueError("Expanded DOCX exceeds the archive size limit")
            stream.seek(0)
            for block in Document(stream).iter_inner_content():
                if isinstance(block, Paragraph):
                    if block.text.strip():
                        paragraphs.append(consume(block.text))
                elif isinstance(block, Table):
                    tables.append(tuple(tuple(consume(cell.text) for cell in row.cells) for row in block.rows))
        except (BadZipFile, PackageNotFoundError, XMLSyntaxError, KeyError) as exc:
            raise ValueError(f"Cannot read DOCX: {exc}") from exc
    else:
        import pdfplumber
        from pdfminer.pdfdocument import PDFPasswordIncorrect
        from pdfminer.pdfparser import PDFSyntaxError
        from pdfplumber.utils.exceptions import PdfminerException

        try:
            with pdfplumber.open(stream) as pdf:
                if len(pdf.pages) > MAX_PAGES:
                    raise ValueError("PDF exceeds the page limit")
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        paragraphs.append(consume(text))
                    for table in page.extract_tables():
                        tables.append(tuple(tuple(consume(cell or "") for cell in row) for row in table))
                    page.close()
        except (PDFSyntaxError, PDFPasswordIncorrect, PdfminerException) as exc:
            raise ValueError(f"Cannot read PDF: {exc}") from exc

    return DocumentContext("\n\n".join(paragraphs), tuple(tables))


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_099_doc_extractor.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-099-R2 DOCUMENT EXTRACTION PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
