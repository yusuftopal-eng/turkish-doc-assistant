"""Application service: ingestion and question answering, shared by the API and the CLI."""

from __future__ import annotations

from dataclasses import dataclass

from .answer import Answer, Answerer, ClaudeAnswerer, ExtractiveAnswerer
from .chunking import chunk_pages
from .config import Settings
from .embeddings import Embedder, SentenceTransformerEmbedder
from .loaders import load_bytes
from .retrieval import Hit, Retriever
from .store import DocumentRow, Store, sha256
from .text import tokenize


@dataclass(frozen=True)
class IngestResult:
    document: DocumentRow
    duplicate: bool


@dataclass(frozen=True)
class Citation:
    n: int
    document_id: int
    document: str
    page: int | None
    section: str | None
    snippet: str


@dataclass(frozen=True)
class QAResult:
    question: str
    answer: str
    mode: str
    retrieval: str
    citations: list[Citation]
    sources: list[Citation]  # everything that was retrieved, cited or not


class DocQA:
    def __init__(
        self,
        store: Store,
        answerer: Answerer,
        embedder: Embedder | None = None,
        *,
        chunk_chars: int = 900,
        top_k: int = 5,
    ) -> None:
        self.store = store
        self.answerer = answerer
        self.retriever = Retriever(store, embedder)
        if isinstance(answerer, ExtractiveAnswerer) and answerer.weights is None:
            answerer.weights = self.retriever.term_weight
        self.chunk_chars = chunk_chars
        self.top_k = top_k

    @classmethod
    def from_settings(cls, settings: Settings) -> DocQA:
        answerer: Answerer = (
            ClaudeAnswerer(settings.anthropic_api_key, settings.model, settings.max_answer_tokens)
            if settings.anthropic_api_key
            else ExtractiveAnswerer()
        )
        embedder = SentenceTransformerEmbedder(settings.embedding_model) if settings.embedding_model else None
        qa = cls(Store(settings.db_path), answerer, embedder, chunk_chars=settings.chunk_chars, top_k=settings.top_k)
        qa.retriever.embed_missing()
        return qa

    def ingest(self, filename: str, data: bytes) -> IngestResult:
        digest = sha256(data)
        if existing := self.store.find_by_hash(digest):
            return IngestResult(existing, duplicate=True)
        pages = load_bytes(filename, data)
        chunks = chunk_pages(pages, max_chars=self.chunk_chars)
        if not chunks:
            from .loaders import UnsupportedDocument

            raise UnsupportedDocument("document contains no text")
        tokens = [tokenize(f"{c.section or ''} {c.text}") for c in chunks]
        page_count = max((p.number or 0) for p in pages) or None
        doc_id = self.store.add_document(filename, digest, page_count, chunks, tokens)
        self.retriever.embed_missing()
        doc = self.store.get_document(doc_id)
        assert doc is not None
        return IngestResult(doc, duplicate=False)

    def ask(self, question: str, *, top_k: int | None = None, document_ids: set[int] | None = None) -> QAResult:
        hits = self.retriever.search(question, top_k or self.top_k, document_ids=document_ids)
        answer: Answer = self.answerer.answer(question, hits)
        sources = [_citation(n, h) for n, h in enumerate(hits, start=1)]
        return QAResult(
            question=question,
            answer=answer.text,
            mode=answer.mode,
            retrieval=self.retriever.mode,
            citations=[sources[n - 1] for n in answer.cited],
            sources=sources,
        )


def _citation(n: int, hit: Hit) -> Citation:
    c = hit.chunk
    snippet = c.text if len(c.text) <= 280 else c.text[:277].rsplit(" ", 1)[0] + "…"
    return Citation(n, c.document_id, c.document_name, c.page, c.section, snippet)
