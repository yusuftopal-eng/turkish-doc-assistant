"""HTTP API and the bundled single-page UI."""

from __future__ import annotations

from dataclasses import asdict
from importlib.resources import files
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, get_settings
from .loaders import UnsupportedDocument
from .service import DocQA


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=10)
    document_ids: list[int] | None = None


def get_qa(request: Request) -> DocQA:
    service: DocQA = request.app.state.qa
    return service


QA = Annotated[DocQA, Depends(get_qa)]


def create_app(qa: DocQA | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="Turkish Document Assistant",
        version=__version__,
        description="Upload PDF/DOCX/Markdown documents and ask questions; every answer cites its sources.",
    )
    app.state.qa = qa or DocQA.from_settings(settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return files("docqa").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health(service: QA) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "answer_mode": service.answerer.mode,
            "retrieval": service.retriever.mode,
            "documents": len(service.store.list_documents()),
        }

    @app.get("/api/documents")
    def list_documents(service: QA) -> list[dict[str, Any]]:
        return [asdict(d) for d in service.store.list_documents()]

    @app.post("/api/documents", status_code=status.HTTP_201_CREATED)
    async def upload(service: QA, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"file is larger than {settings.max_upload_mb} MB")
        try:
            result = service.ingest(file.filename or "document.txt", data)
        except UnsupportedDocument as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        return {"document": asdict(result.document), "duplicate": result.duplicate}

    @app.delete("/api/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(document_id: int, service: QA) -> None:
        if not service.store.delete_document(document_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")

    @app.post("/api/ask")
    def ask(body: AskIn, service: QA) -> dict[str, Any]:
        ids = set(body.document_ids) if body.document_ids else None
        return asdict(service.ask(body.question.strip(), top_k=body.top_k, document_ids=ids))

    return app


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn --factory docqa.api:app_factory``."""
    return create_app()
