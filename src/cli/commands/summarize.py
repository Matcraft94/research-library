"""Summarize command for the Research Library CLI.

Generates document summaries using extractive, abstractive, or hybrid strategies.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import typer
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.cli.utils import console, err_console, get_db, summarize_sync


def register_command(app: typer.Typer) -> None:
    """Register the summarize command with the CLI app."""
    app.command()(summarize)


def summarize(
    doc_id: str = typer.Argument(..., help="UUID of the document to summarize."),
    strategy: str = typer.Option(
        "abstractive", "--strategy", "-s",
        help="Summarization strategy: extractive, abstractive, or hybrid.",
    ),
    max_length: int = typer.Option(
        500, "--max-length", "-l",
        help="Target maximum summary length in characters.",
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Summarize[/bold] a document using extractive, abstractive, or hybrid strategy.

    Generates a concise summary of a document stored in the library.
    The summary is displayed in a Rich panel and stored in the database.

    Strategies:

    - [cyan]extractive[/cyan] — Selects key sentences. No LLM needed.
    - [cyan]abstractive[/cyan] — LLM generates a condensed summary (default).
    - [cyan]hybrid[/cyan] — Extracts key sentences, then LLM condenses them.

    Examples::

        rl summarize abc-123-def
        rl summarize abc-123-def --strategy extractive
        rl summarize abc-123-def --strategy hybrid --max-length 300
    """
    valid_strategies = {"extractive", "abstractive", "hybrid"}
    if strategy not in valid_strategies:
        err_console.print(
            f"[red]Invalid strategy:[/red] '{strategy}'. "
            f"Choose from: {', '.join(sorted(valid_strategies))}"
        )
        raise typer.Exit(code=1)

    db = get_db(db_path)

    # Verify document exists
    doc = db.fetchone(
        "SELECT id, title, summary FROM documents WHERE id = ?", (doc_id,)
    )
    if doc is None:
        db.close()
        err_console.print(f"[red]Document not found:[/red] {doc_id}")
        raise typer.Exit(code=1)

    # Fetch document text from chunks
    chunks = db.fetchall(
        "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
        (doc_id,),
    )
    db.close()

    if not chunks:
        err_console.print(
            f"[yellow]No text content found for document:[/yellow] "
            f"{doc['title'] or doc_id[:12]}"
        )
        raise typer.Exit(code=0)

    full_text = "\n\n".join(c["content"] for c in chunks)

    with Progress(
        SpinnerColumn(),
        TextColumn(f"[bold blue]Summarizing[/bold blue] {doc['title'] or doc_id[:12]}..."),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("summarize", total=None)

        summary_text = summarize_sync(
            full_text, doc_id, db,
            strategy=strategy,
            max_length=max_length,
        )

    if not summary_text:
        err_console.print(
            f"[yellow]Summarization returned no results for:[/yellow] "
            f"{doc['title'] or doc_id[:12]}"
        )
        raise typer.Exit(code=0)

    # Store summary in the database
    db = get_db(db_path)
    with db.connection() as conn:
        conn.execute(
            "UPDATE documents SET summary = ?, updated_at = datetime('now') WHERE id = ?",
            (summary_text, doc_id),
        )
        conn.commit()
    db.close()

    # Display the summary
    title_display = doc["title"] or doc_id[:12]
    console.print()
    console.print(
        Panel(
            summary_text,
            title=f"Summary: {title_display}",
            subtitle=f"Strategy: {strategy} | Length: {len(summary_text)} chars",
            border_style="green",
        )
    )
    console.print(
        f"[dim]Summary stored in database for document {doc_id[:12]}...[/dim]"
    )
