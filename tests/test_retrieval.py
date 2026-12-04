from pathlib import Path
from typing import ClassVar

import pytest

from docqa.answer import ExtractiveAnswerer
from docqa.bm25 import BM25
from docqa.evaluation import evaluate, load_cases
from docqa.retrieval import rrf
from docqa.service import DocQA
from docqa.store import Store

ROOT = Path(__file__).resolve().parent.parent


def test_bm25_prefers_rare_matching_terms() -> None:
    bm = BM25([["garan", "iki", "yil"], ["izin", "yil"], ["izin", "hasta"]])
    assert bm.top(["garan", "yil"], 3)[0][0] == 0
    assert bm.top(["yok"], 3) == []


def test_rrf_rewards_agreement_between_rankings() -> None:
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(fused, key=fused.__getitem__) == 1
    assert fused[3] > fused[2]
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)


class FakeEmbedder:
    """Maps a few synonyms to the same direction to simulate a semantic model."""

    name = "fake-v1"
    vocab: ClassVar[dict[str, int]] = {
        "laptop": 0,
        "dizüstü": 0,
        "bilgisayar": 0,
        "parola": 1,
        "şifre": 1,
        "garanti": 2,
    }

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0, 0.0, 0.0, 0.01]
            for word, dim in self.vocab.items():
                if word in t.lower():
                    v[dim] += 1.0
            out.append(v)
        return out


def test_hybrid_search_finds_synonyms_that_lexical_search_misses(tmp_path: Path) -> None:
    lexical = DocQA(Store(tmp_path / "a.db"), ExtractiveAnswerer())
    hybrid = DocQA(Store(tmp_path / "b.db"), ExtractiveAnswerer(), FakeEmbedder())
    doc = b"# Cihazlar\n\nDizustu bilgisayar kaybolursa hemen bildirin.\n\n# Garanti\n\nUrunler iki yil garantilidir."
    for qa in (lexical, hybrid):
        qa.ingest("policy.md", doc)
    assert lexical.retriever.search("laptop", 1) == []
    [hit] = hybrid.retriever.search("laptop", 1)
    assert hit.chunk.section == "Cihazlar" and hit.dense_rank == 1 and hit.lexical_rank is None
    assert hybrid.retriever.mode == "hybrid"
    lexical.store.close()
    hybrid.store.close()


def test_changing_the_embedding_model_re_embeds_everything(tmp_path: Path) -> None:
    store = Store(tmp_path / "c.db")
    qa = DocQA(store, ExtractiveAnswerer(), FakeEmbedder())
    qa.ingest("a.md", b"Garanti iki yildir.")
    assert qa.retriever.embed_missing() == 0
    FakeEmbedder.name = "fake-v2"
    try:
        assert qa.retriever.embed_missing() == 1
    finally:
        FakeEmbedder.name = "fake-v1"
        store.close()


def test_search_can_be_limited_to_documents(loaded_qa: DocQA) -> None:
    docs = {d.name: d.id for d in loaded_qa.store.list_documents()}
    only = {docs["iade-ve-garanti.docx"]}
    hits = loaded_qa.retriever.search("gün içinde", 5, document_ids=only)
    assert hits and {h.chunk.document_name for h in hits} == {"iade-ve-garanti.docx"}
    assert loaded_qa.retriever.search("gün", 5, document_ids={999}) == []


def test_retrieval_quality_on_sample_questions(loaded_qa: DocQA) -> None:
    """Regression gate: lexical retrieval must keep finding the right passage for the labelled questions."""
    report = evaluate(loaded_qa.retriever, load_cases(ROOT / "eval" / "questions.jsonl"), k=5)
    assert report.total >= 20
    assert report.hit_rate >= 0.95
    assert report.mrr >= 0.9
