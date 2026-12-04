"""Builds the PDF and DOCX samples from Markdown sources (dev only: needs fpdf2 and a DejaVu font)."""

import re
import sys
from pathlib import Path

import docx
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sample_sources"
OUT = ROOT.parent / "samples"
FONT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/usr/share/fonts/truetype/dejavu")


def sections(md: str) -> tuple[str, list[tuple[str | None, list[str]]]]:
    title, out = "", []
    for block in re.split(r"\n\s*\n", md.strip()):
        if block.startswith("# "):
            title = block[2:].strip()
        elif block.startswith("## "):
            out.append((block[3:].strip(), []))
        elif out:
            out[-1][1].append(block.strip())
        else:
            out.append((None, [block.strip()]))
    return title, out


def make_pdf(src: Path) -> None:
    title, secs = sections(src.read_text(encoding="utf-8"))
    pdf = FPDF()
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.set_margins(22, 22)
    for i, (heading, paras) in enumerate(secs):
        if i % 2 == 0:  # two sections per page, so citations show real page numbers
            pdf.add_page()
            if i == 0:
                pdf.set_font("DejaVu", "B", 16)
                pdf.multi_cell(0, 9, title)
                pdf.ln(4)
        if heading:
            pdf.set_font("DejaVu", "B", 12)
            pdf.multi_cell(0, 7, heading)
            pdf.ln(1)
        pdf.set_font("DejaVu", "", 10.5)
        for p in paras:
            pdf.multi_cell(0, 5.6, p)
            pdf.ln(3)
    pdf.output(str(OUT / f"{src.stem}.pdf"))


def make_docx(src: Path) -> None:
    title, secs = sections(src.read_text(encoding="utf-8"))
    d = docx.Document()
    d.add_heading(title, level=0)
    for heading, paras in secs:
        if heading:
            d.add_heading(heading, level=1)
        for p in paras:
            d.add_paragraph(p)
    d.save(str(OUT / f"{src.stem}.docx"))


if __name__ == "__main__":
    make_pdf(SOURCES / "bilgi-guvenligi-politikasi.md")
    make_docx(SOURCES / "iade-ve-garanti.md")
    print("samples written to", OUT)
