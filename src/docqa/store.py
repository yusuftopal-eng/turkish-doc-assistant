"""SQLite storage for documents, chunks and (optional) chunk embeddings."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .chunking import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    sha256      TEXT NOT NULL UNIQUE,
    pages       INTEGER,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord         INTEGER NOT NULL,
    page        INTEGER,
    section     TEXT,
    text        TEXT NOT NULL,
    tokens      TEXT NOT NULL,
    embedding   BLOB
);
CREATE INDEX IF NOT EXISTS ix_chunks_document ON chunks(document_id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class DocumentRow:
    id: int
    name: str
    sha256: str
    pages: int | None
    chunks: int
    created_at: str


@dataclass(frozen=True)
class ChunkRow:
    id: int
    document_id: int
    document_name: str
    ord: int
    page: int | None
    section: str | None
    text: str
    tokens: list[str]
    embedding: bytes | None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Store:
    """Thin repository over SQLite. A lock serialises writes; SQLite handles concurrent reads."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()
        self.version = 0  # bumped on every write so in-memory indexes know when to rebuild

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._conn:
            yield self._conn
        self.version += 1

    def close(self) -> None:
        self._conn.close()

    # --- documents -----------------------------------------------------------------

    def find_by_hash(self, digest: str) -> DocumentRow | None:
        row = self._conn.execute("SELECT id FROM documents WHERE sha256 = ?", (digest,)).fetchone()
        return None if row is None else self.get_document(int(row["id"]))

    def get_document(self, doc_id: int) -> DocumentRow | None:
        return next((d for d in self.list_documents() if d.id == doc_id), None)

    def add_document(
        self,
        name: str,
        digest: str,
        pages: int | None,
        chunks: list[Chunk],
        tokens: list[list[str]],
        embeddings: list[bytes] | None = None,
    ) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO documents (name, sha256, pages, created_at) VALUES (?, ?, ?, ?)",
                (name, digest, pages, datetime.now(UTC).isoformat(timespec="seconds")),
            )
            doc_id = cur.lastrowid
            assert doc_id is not None
            conn.executemany(
                "INSERT INTO chunks (document_id, ord, page, section, text, tokens, embedding) VALUES (?,?,?,?,?,?,?)",
                [
                    (doc_id, c.ord, c.page, c.section, c.text, json.dumps(t), embeddings[i] if embeddings else None)
                    for i, (c, t) in enumerate(zip(chunks, tokens, strict=True))
                ],
            )
        return doc_id

    def list_documents(self) -> list[DocumentRow]:
        rows = self._conn.execute(
            """SELECT d.*, COUNT(c.id) AS n FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               GROUP BY d.id ORDER BY d.id"""
        ).fetchall()
        return [DocumentRow(r["id"], r["name"], r["sha256"], r["pages"], r["n"], r["created_at"]) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self._tx() as conn:
            return conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0

    # --- chunks --------------------------------------------------------------------

    def all_chunks(self) -> list[ChunkRow]:
        rows = self._conn.execute(
            """SELECT c.*, d.name AS document_name FROM chunks c JOIN documents d ON d.id = c.document_id
               ORDER BY c.document_id, c.ord"""
        ).fetchall()
        return [
            ChunkRow(
                r["id"],
                r["document_id"],
                r["document_name"],
                r["ord"],
                r["page"],
                r["section"],
                r["text"],
                json.loads(r["tokens"]),
                r["embedding"],
            )
            for r in rows
        ]

    def set_embeddings(self, items: list[tuple[int, bytes]]) -> None:
        with self._tx() as conn:
            conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?", [(e, cid) for cid, e in items])

    # --- meta ----------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
