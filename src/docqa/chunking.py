"""Splits pages into overlapping, sentence-aligned chunks that remember their page and section heading."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .loaders import Page
from .text import split_sentences

_HEADING_MD = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    ord: int
    page: int | None
    section: str | None
    text: str


_LIST_ITEM = re.compile(r"^([-*•]|\d+[.)])\s+")
_TERMINAL = (".", ":", ";", ",", "?", "!", "…")


def _is_heading(block: str) -> str | None:
    if m := _HEADING_MD.match(block):
        return m.group(1).strip()
    # Short single lines without terminal punctuation are headings in most PDFs ("3. Yıllık İzin").
    if (
        "\n" not in block
        and len(block) <= 70
        and not block.rstrip().endswith(_TERMINAL)
        and not _LIST_ITEM.match(block)
    ):
        return block.strip()
    return None


def _blocks(text: str) -> Iterable[str]:
    """
    Yields paragraphs, headings and list items as separate blocks.

    PDF extraction loses blank lines, so inside a paragraph a short line that follows a finished sentence is
    treated as a heading too.
    """
    for raw in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        buf: list[str] = []
        for i, line in enumerate(lines):
            after_sentence = i == 0 or lines[i - 1].endswith(_TERMINAL)
            if len(lines) > 1 and after_sentence and _is_heading(line):
                if buf:
                    yield " ".join(buf)
                buf = []
                yield line
            elif _LIST_ITEM.match(line):
                if buf:
                    yield " ".join(buf)
                buf = [line]
            else:
                buf.append(line)
        if buf:
            yield " ".join(buf)


def chunk_pages(pages: list[Page], *, max_chars: int = 900, overlap_sentences: int = 1) -> list[Chunk]:
    """
    Packs whole sentences into chunks of at most ``max_chars`` (a single longer sentence becomes its own chunk).

    Chunks never span two pages or two sections, so every citation points at one exact place.
    The last ``overlap_sentences`` of a chunk are repeated at the start of the next one to keep context.
    """
    pieces: list[tuple[int | None, str | None, str]] = []
    section: str | None = None  # carried across pages: PDF sections often continue on the next page
    for page in pages:
        buf: list[str] = []
        fresh = 0  # sentences added since the last emitted chunk (the rest is overlap)

        for block in _blocks(page.text):
            heading = _is_heading(block)
            if heading is not None:
                if fresh:
                    pieces.append((page.number, section, " ".join(buf)))
                buf, fresh = [], 0
                section = heading.lstrip("#").strip()
                continue
            for sentence in split_sentences(block):
                if fresh and len(" ".join([*buf, sentence])) > max_chars:
                    pieces.append((page.number, section, " ".join(buf)))
                    buf, fresh = (buf[-overlap_sentences:] if overlap_sentences else []), 0
                if not fresh and buf and len(" ".join([*buf, sentence])) > max_chars:
                    buf = []  # overlap plus this sentence would not fit; drop the overlap
                buf.append(sentence)
                fresh += 1
        if fresh:
            pieces.append((page.number, section, " ".join(buf)))
    return [Chunk(i, page_no, section, text) for i, (page_no, section, text) in enumerate(pieces)]
