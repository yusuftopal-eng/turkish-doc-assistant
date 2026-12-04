import itertools

from docqa.chunking import chunk_pages
from docqa.loaders import Page
from docqa.text import split_sentences


def test_markdown_headings_become_sections() -> None:
    chunks = chunk_pages([Page(None, "# Başlık\n\nGiriş metni.\n\n## İzinler\n\nYıllık izin 14 gündür.")])
    assert [(c.section, c.text) for c in chunks] == [("Başlık", "Giriş metni."), ("İzinler", "Yıllık izin 14 gündür.")]


def test_pdf_style_headings_without_blank_lines_are_detected() -> None:
    text = "Parolalar\nParolalar en az 12 karakter olmalıdır. Paylaşılmaz.\nCihazlar\nDisk şifreleme açık olmalıdır."
    chunks = chunk_pages([Page(3, text)])
    assert [(c.page, c.section) for c in chunks] == [(3, "Parolalar"), (3, "Cihazlar")]
    assert chunks[1].text == "Disk şifreleme açık olmalıdır."


def test_chunks_respect_max_chars_and_overlap_by_one_sentence() -> None:
    sentences = [f"Bu {i}. cümle biraz uzun bir test cümlesidir." for i in range(1, 21)]
    chunks = chunk_pages([Page(1, " ".join(sentences))], max_chars=200, overlap_sentences=1)
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 for c in chunks)
    for prev, nxt in itertools.pairwise(chunks):
        assert split_sentences(nxt.text)[0] == split_sentences(prev.text)[-1]
    assert sentences[-1] in chunks[-1].text


def test_a_single_long_sentence_is_kept_whole() -> None:
    long = "Uzun " * 100 + "cümle."
    chunks = chunk_pages([Page(None, long.strip())], max_chars=100)
    assert len(chunks) == 1 and chunks[0].text == long.strip()


def test_chunks_never_span_pages_and_sections_continue_across_pages() -> None:
    chunks = chunk_pages([Page(1, "Garanti\nİki yıldır. Uzatılabilir."), Page(2, "Onarım 20 iş günü sürer.")])
    assert [(c.page, c.section) for c in chunks] == [(1, "Garanti"), (2, "Garanti")]


def test_list_items_are_not_treated_as_headings() -> None:
    text = "Gerekli belgeler şunlardır:\n- Fatura\n- Seri numarası"
    chunks = chunk_pages([Page(None, text)])
    assert chunks[0].section is None
    assert "- Fatura" in chunks[0].text
