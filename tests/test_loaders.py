import io

import docx
import pytest
from fpdf import FPDF

from docqa.loaders import UnsupportedDocument, load_bytes


def _pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_pdf_pages_are_numbered_and_empty_pages_skipped() -> None:
    pages = load_bytes("a.PDF", _pdf(["Page one text.", "", "Third page with a hyphen-\nated word."]))
    assert [p.number for p in pages] == [1, 3]
    assert "Page one" in pages[0].text


def test_pdf_without_text_is_rejected() -> None:
    with pytest.raises(UnsupportedDocument, match="OCR"):
        load_bytes("scan.pdf", _pdf([""]))


def test_corrupt_pdf_is_rejected() -> None:
    with pytest.raises(UnsupportedDocument):
        load_bytes("bad.pdf", b"%PDF-1.4 not really a pdf")


def test_docx_headings_are_marked() -> None:
    d = docx.Document()
    d.add_heading("Garanti", level=1)
    d.add_paragraph("Ürünler iki yıl garantilidir.")
    buf = io.BytesIO()
    d.save(buf)
    [page] = load_bytes("g.docx", buf.getvalue())
    assert page.text == "# Garanti\n\nÜrünler iki yıl garantilidir."


def test_text_falls_back_to_windows_turkish_encoding() -> None:
    [page] = load_bytes("eski.txt", "Şirket çalışanları".encode("cp1254"))
    assert page.text == "Şirket çalışanları"


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedDocument, match="unsupported"):
        load_bytes("photo.jpg", b"...")
