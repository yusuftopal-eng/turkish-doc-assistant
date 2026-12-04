"""Hybrid retrieval: BM25 and (optionally) dense vectors, merged with Reciprocal Rank Fusion."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from .bm25 import BM25
from .embeddings import Embedder, dot, from_blob, normalize, to_blob
from .store import ChunkRow, Store
from .text import tokenize

RRF_K = 60  # standard constant from Cormack et al. (2009); dampens the advantage of the very top ranks


@dataclass(frozen=True)
class Hit:
    chunk: ChunkRow
    score: float
    lexical_rank: int | None
    dense_rank: int | None


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: each list contributes 1 / (k + rank) for every item it ranks."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class Retriever:
    def __init__(self, store: Store, embedder: Embedder | None = None) -> None:
        self.store = store
        self.embedder = embedder
        self._lock = threading.Lock()
        self._built_version = -1
        self._chunks: list[ChunkRow] = []
        self._bm25 = BM25([])
        self._vectors: list[list[float] | None] = []

    @property
    def mode(self) -> str:
        return "hybrid" if self.embedder else "lexical"

    def _ensure_index(self) -> None:
        with self._lock:
            if self._built_version == self.store.version:
                return
            self._chunks = self.store.all_chunks()
            self._bm25 = BM25([c.tokens for c in self._chunks])
            self._vectors = [from_blob(c.embedding) if c.embedding else None for c in self._chunks]
            self._built_version = self.store.version

    def term_weight(self, term: str) -> float:
        """
        BM25 idf of a search term.

        Terms missing from the corpus get the average idf: they are often just a different inflection of an
        indexed word, so treating them as maximally important would make every such question "not found".
        """
        self._ensure_index()
        idf = self._bm25.idf
        return idf.get(term, sum(idf.values()) / len(idf) if idf else 1.0)

    def embed_missing(self) -> int:
        """Embeds chunks that have no vector yet (or were embedded with a different model)."""
        if not self.embedder:
            return 0
        if self.store.get_meta("embedder") != self.embedder.name:
            todo = self.store.all_chunks()
        else:
            todo = [c for c in self.store.all_chunks() if c.embedding is None]
        for start in range(0, len(todo), 64):
            batch = todo[start : start + 64]
            vectors = self.embedder.embed([_embed_text(c) for c in batch])
            self.store.set_embeddings([(c.id, to_blob(normalize(v))) for c, v in zip(batch, vectors, strict=True)])
        self.store.set_meta("embedder", self.embedder.name)
        return len(todo)

    def search(self, query: str, k: int = 5, *, document_ids: set[int] | None = None, pool: int = 30) -> list[Hit]:
        self._ensure_index()
        allowed = [i for i, c in enumerate(self._chunks) if document_ids is None or c.document_id in document_ids]
        if not allowed:
            return []
        allowed_set = set(allowed)

        lexical = [i for i, _ in self._bm25.top(tokenize(query), len(self._chunks)) if i in allowed_set][:pool]
        rankings = [lexical]

        dense: list[int] = []
        if self.embedder and any(self._vectors[i] is not None for i in allowed):
            q = normalize(self.embedder.embed([query])[0])
            scored = [(i, dot(q, v)) for i in allowed if (v := self._vectors[i]) is not None]
            dense = [i for i, _ in sorted(scored, key=lambda x: -x[1])[:pool]]
            rankings.append(dense)

        fused = rrf(rankings)
        lex_rank = {i: r for r, i in enumerate(lexical, start=1)}
        dense_rank = {i: r for r, i in enumerate(dense, start=1)}
        best = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [Hit(self._chunks[i], s, lex_rank.get(i), dense_rank.get(i)) for i, s in best]


def _embed_text(chunk: ChunkRow) -> str:
    return f"{chunk.section}: {chunk.text}" if chunk.section else chunk.text
