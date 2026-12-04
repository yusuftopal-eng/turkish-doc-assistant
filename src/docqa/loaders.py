"""Turns PDF, DOCX, Markdown and plain-text files into pages of text."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}
MAX_BYTES = 20 * 1024 * 1024


class UnsupportedDocument(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    number: int | None  # 1-based page for PDFs, None for formats without pages
    text: str


def _clean_pdf_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return text.strip()


def load_bytes(filename: str, data: bytes) -> list[Page]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedDocument(
            f"unsupported file type: {suffix or 'none'} (supported: {', '.join(sorted(SUPPORTED))})"
        )
    if len(data) > MAX_BYTES:
        raise UnsupportedDocument("file is larger than 20 MB")

    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [Page(i + 1, _clean_pdf_text(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
        except PdfReadError as exc:
            raise UnsupportedDocument(f"could not read PDF: {exc}") from exc
        pages = [p for p in pages if p.text]
        if not pages:
            raise UnsupportedDocument("PDF has no extractable text (scanned documents need OCR first)")
        return pages

    if suffix == ".docx":
        import docx

        try:
            document = docx.Document(io.BytesIO(data))
        except Exception as exc:  # python-docx raises several unrelated types for corrupt files
            raise UnsupportedDocument(f"could not read DOCX: {exc}") from exc
        blocks: list[str] = []
        for para in document.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            blocks.append(f"# {text}" if style.lower().startswith(("heading", "başlık", "title")) else text)
        return [Page(None, "\n\n".join(blocks))]

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1254", errors="replace")  # legacy Windows Turkish encoding
    return [Page(None, text.strip())]


def load_path(path: Path) -> list[Page]:
    return load_bytes(path.name, path.read_bytes())
