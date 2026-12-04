# Turkish Document Assistant

[![CI](https://github.com/yusuftopal-eng/turkish-doc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuftopal-eng/turkish-doc-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ask questions about your PDF, Word and Markdown documents in Turkish and get answers that **cite the exact document, page and section** they came from.
A retrieval-augmented generation (RAG) system built from the ground up for Turkish text, with a web UI, an HTTP API, a CLI and a measurable retrieval benchmark.

![Web UI](docs/ui-light.png)

## Why it is built this way

| Problem | Approach |
|---|---|
| Turkish is agglutinative: *sözleşme, sözleşmenin, sözleşmelerde* are one word for search | Fixed-prefix (5-char) stemming, shown by Can et al. (2008) to match lemmatisers for Turkish IR, plus Turkish-correct casing (`I → ı`, `İ → i`) |
| Users type without Turkish letters (*odeme* for *ödeme*) | Both documents and questions are folded to ASCII before indexing |
| Keyword search misses synonyms (*laptop* vs *dizüstü bilgisayar*) | Optional multilingual embeddings, fused with BM25 via Reciprocal Rank Fusion |
| LLMs make things up | Answers must cite numbered sources; "not in the documents" is an explicit, expected answer; document text is escaped and marked as data to resist prompt injection |
| Citations must point somewhere real | Chunks are sentence-aligned and never cross a page or section boundary; PDF headings are recovered even when extraction drops blank lines |
| No API key / no budget | Offline mode answers with verbatim quotes from the best-matching sentences (IDF-weighted), and refuses weak matches |
| "Does it actually work?" | A labelled question set and `docqa eval` report Hit@k and MRR; CI fails if retrieval quality regresses |

## Features

- **Formats**: PDF (per-page), DOCX (headings preserved), Markdown, TXT (UTF-8 or legacy Windows-1254).
- **Hybrid retrieval**: BM25 always; dense vectors when `DOCQA_EMBEDDING_MODEL` is set. Changing the model re-embeds automatically.
- **Answers**: Claude (`ANTHROPIC_API_KEY`) or offline extractive mode. Answers can be scoped to selected documents.
- **Deduplication**: re-uploading the same file (even renamed) is detected by SHA-256.
- **Interfaces**: web UI (drag-and-drop, clickable citations, light/dark), REST API with OpenAPI docs, `docqa` CLI.
- **Storage**: a single SQLite file — no vector database to run.

## Quick start

```bash
uv sync
uv run docqa ingest samples          # three fictional company documents (PDF, DOCX, MD)
uv run docqa serve                   # http://127.0.0.1:8000
```

With Docker:

```bash
ANTHROPIC_API_KEY=sk-ant-... docker compose up --build
```

Enable Claude answers and semantic search:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
uv sync --extra embeddings
export DOCQA_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
uv run docqa serve
```

## CLI

```console
$ docqa ask "Garanti süresi ne kadar?"
Tüm donanım ürünleri iki yıl garantilidir. [1]
Kurumsal müşterilere ek ücretle garanti süresi beş yıla kadar uzatılabilir. [1]
...
[1] iade-ve-garanti.docx — Garanti Süresi

$ docqa eval eval/questions.jsonl -k 5
retrieval: lexical  cases: 25
Hit@5: 100.0%   MRR: 0.968
```

Other commands: `docqa ingest <files|folders>`, `docqa docs`, `docqa serve`.

## Retrieval benchmark

25 hand-written questions over the sample documents (`eval/questions.jsonl`), many phrased differently from the source
text or typed without Turkish characters. A hit means the chunk containing the answer was retrieved.

| Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 + Turkish normalisation | 96.0% | 96.0% | 100% | 0.968 |

The one miss at k=1 (*"7 yıllık çalışanın kaç gün izni var?"*) is instructive: *izni* and *izin* are the same word
with a dropped vowel, which prefix stemming cannot join. That is exactly the case the optional embedding model covers.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/documents` | Upload a file (multipart `file`) |
| `GET` | `/api/documents` | List documents |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/ask` | `{"question": "...", "top_k": 5, "document_ids": [1]}` → answer, citations, sources |
| `GET` | `/health` | Answer mode, retrieval mode, document count |

Interactive docs at `/docs`.

## How it works

```
upload ─► loader (PDF/DOCX/MD/TXT) ─► pages ─► sentence-aligned chunks (page + section)
                                                    │
                                   tokens (fold → stopwords → 5-char stem) ─► SQLite ◄─ embeddings (optional)

question ─► BM25 top-30 ─┐
                         ├─► Reciprocal Rank Fusion ─► top-k chunks ─► Claude (cited) / extractive (quoted)
embeddings top-30 ───────┘
```

```
src/docqa/
  text.py        Turkish casing, folding, stemming, sentence splitting
  loaders.py     PDF / DOCX / text extraction
  chunking.py    heading detection and sentence-aligned chunking
  store.py       SQLite repository
  bm25.py        Okapi BM25
  embeddings.py  optional sentence-transformers embedder
  retrieval.py   hybrid search with RRF
  answer.py      Claude answerer, extractive answerer, citation parsing
  service.py     ingest / ask orchestration (used by API and CLI)
  evaluation.py  Hit@k and MRR
  api.py, cli.py, static/index.html
```

## Development

```bash
make check      # ruff, mypy --strict, pytest (37 tests)
make eval       # retrieval benchmark
uv run python scripts/make_samples.py   # rebuild the PDF/DOCX samples from scripts/sample_sources
```

## Limitations

- Scanned PDFs need OCR first; tables are read as plain text.
- Prefix stemming cannot join words whose stem changes (*izin / izni*, *ağız / ağzı*); use embeddings for those.
- Built for document collections of up to a few thousand pages; beyond that, move vectors to pgvector or a dedicated index.

---

## Türkçe özet

Türkçe belgeler (PDF, Word, Markdown) üzerinde soru-cevap sistemi. Her cevap hangi belgenin hangi sayfa ve bölümünden geldiğini gösterir.
Türkçeye özel arama (büyük/küçük İ-ı kuralları, Türkçe karaktersiz yazımı tanıma, ek atma), isteğe bağlı anlamsal arama, Claude ile cevap üretimi
veya API anahtarı olmadan çalışan alıntı modu içerir. Arama başarısı 25 soruluk bir test setiyle ölçülür (Hit@5 %100).
Başlatmak için: `uv sync && uv run docqa ingest samples && uv run docqa serve`.

Örnek belgelerdeki şirket ve bilgiler kurgusaldır.

## License

MIT
