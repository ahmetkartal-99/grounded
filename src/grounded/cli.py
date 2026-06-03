"""Command-line interface for grounded.

Three verbs cover the whole loop:

    grounded ingest <path>      build the index from a file or directory
    grounded ask "<question>"   ask a one-off question from the terminal
    grounded serve              start the HTTP API + web UI

Designed so a new engineer can go from clone to first answer in under a minute.
"""

from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.panel import Panel

from .answer import Answerer
from .config import get_settings
from .ingest import ingest as run_ingest
from .llm import LLMClient
from .retriever import Retriever
from .store import VectorStore

app = typer.Typer(add_completion=False, help="Retrieval-grounded answers over your docs.")
console = Console()


@app.callback()
def _setup(verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging.")) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(name)s | %(message)s",
    )


@app.command()
def ingest(
    path: str = typer.Argument(..., help="File or directory of .md/.txt documents."),
) -> None:
    """Chunk, embed, and index documents."""

    result = run_ingest(path)
    console.print(
        f"[green]Indexed[/green] {result.chunks} chunks from {result.files} file(s) "
        f"→ {result.index_path}"
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to answer."),
    top_k: int = typer.Option(None, "--top-k", "-k", help="Chunks to retrieve."),
) -> None:
    """Answer a question from the indexed documents."""

    settings = get_settings()
    try:
        store = VectorStore.load(settings.store_path)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    answerer = Answerer(Retriever(store, settings=settings, llm=LLMClient(settings)))
    result = answerer.answer(question, top_k=top_k)

    console.print(Panel(result.text, title="Answer", border_style="cyan"))
    if result.citations:
        console.print("\n[bold]Sources[/bold]")
        for c in result.citations:
            console.print(f"  [cyan][{c.marker}][/cyan] {c.source} — {c.snippet}")
    console.print(
        f"\n[dim]{result.usage.get('total_tokens', 0)} tokens · "
        f"${result.usage.get('total_cost_usd', 0):.5f} · "
        f"{result.usage.get('total_latency_ms', 0):.0f} ms[/dim]"
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Start the HTTP API and web UI."""

    import uvicorn

    console.print(f"[green]Serving[/green] on http://{host}:{port}")
    uvicorn.run("grounded.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
