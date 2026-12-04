"""Command-line interface: ``docqa ingest|ask|docs|eval|serve``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from .config import get_settings
from .evaluation import evaluate, load_cases
from .loaders import SUPPORTED, UnsupportedDocument
from .service import DocQA

app = typer.Typer(help="Ask questions about your Turkish documents, with cited answers.", no_args_is_help=True)


def _qa() -> DocQA:
    return DocQA.from_settings(get_settings())


@app.command()
def ingest(paths: Annotated[list[Path], typer.Argument(help="Files or folders")]) -> None:
    """Index PDF, DOCX, Markdown and text files."""
    missing = [p for p in paths if not p.exists()]
    if missing:
        typer.secho(f"not found: {', '.join(map(str, missing))}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    qa = _qa()
    files = [p for path in paths for p in (sorted(path.rglob("*")) if path.is_dir() else [path])]
    for f in files:
        if not f.is_file():
            continue
        if f.suffix.lower() not in SUPPORTED:
            if f in paths:  # a file named explicitly deserves an explanation; strays inside folders do not
                typer.secho(f"  skip  {f.name}: unsupported type (PDF, DOCX, MD, TXT)", fg=typer.colors.YELLOW)
            continue
        try:
            result = qa.ingest(f.name, f.read_bytes())
        except UnsupportedDocument as exc:
            typer.secho(f"  skip  {f.name}: {exc}", fg=typer.colors.YELLOW)
            continue
        label = "exists" if result.duplicate else "added "
        typer.echo(f"  {label} {f.name} ({result.document.chunks} chunks)")


@app.command()
def docs() -> None:
    """List indexed documents."""
    for d in _qa().store.list_documents():
        pages = f"{d.pages} pages, " if d.pages else ""
        typer.echo(f"{d.id:>4}  {d.name}  ({pages}{d.chunks} chunks)")


@app.command()
def ask(question: str, top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5) -> None:
    """Ask a question and print the answer with its sources."""
    result = _qa().ask(question, top_k=top_k)
    typer.echo(result.answer)
    if result.citations:
        typer.echo("")
        for c in result.citations:
            where = f", s. {c.page}" if c.page else ""
            section = f" — {c.section}" if c.section else ""
            typer.secho(f"[{c.n}] {c.document}{where}{section}", fg=typer.colors.CYAN)
    typer.secho(f"\n({result.mode} answer, {result.retrieval} retrieval)", dim=True)


@app.command("eval")
def eval_cmd(
    cases: Annotated[Path, typer.Argument(help="JSONL with question/document/contains")],
    k: Annotated[int, typer.Option("-k")] = 5,
) -> None:
    """Measure retrieval quality (Hit@k, MRR) on a labelled question set."""
    qa = _qa()
    report = evaluate(qa.retriever, load_cases(cases), k)
    typer.echo(f"retrieval: {qa.retriever.mode}  cases: {report.total}")
    typer.echo(f"Hit@{k}: {report.hit_rate:.1%}   MRR: {report.mrr:.3f}")
    for miss in report.misses:
        typer.secho(f"  miss: {miss}", fg=typer.colors.YELLOW)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the web UI and API."""
    import uvicorn

    uvicorn.run("docqa.api:app_factory", factory=True, host=host, port=port)


if __name__ == "__main__":
    app()
