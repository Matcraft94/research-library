"""Search command for the Research Library CLI.

Performs hybrid, FTS, vector, or document search with formatted output.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.cli.utils import console, err_console, get_db


def register_command(app: typer.Typer) -> None:
    """Register the search command with the CLI app."""
    app.command()(search)


def search(
    query: str = typer.Argument(..., help="Search query string."),
    mode: str = typer.Option(
        "hybrid",
        "--mode",
        help="Search mode: fts, vector, hybrid, document.",
    ),
    top_k: int = typer.Option(
        10, "--top-k", "-k", help="Maximum number of results."
    ),
    status: Optional[str] = typer.Option(
        None,
        "--status",
        "-s",
        help="Filter by reading status: unread, reading, read.",
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Search[/bold] the library with hybrid, FTS, or vector search.

    Displays results as a formatted table with relevance scores,
    snippets, page numbers, and source document info.

    Use ``--status`` to filter results by reading status (unread, reading, read).

    Examples::

        rl search "attention mechanism"
        rl search "neural networks" --mode fts --top-k 5
        rl search "transformer" --mode vector
        rl search "machine learning" --status reading
    """
    valid_modes = {"fts", "vector", "hybrid", "document"}
    if mode not in valid_modes:
        err_console.print(
            f"[red]Invalid mode:[/red] '{mode}'. "
            f"Choose from: {', '.join(sorted(valid_modes))}"
        )
        raise typer.Exit(code=1)

    if status is not None:
        valid_statuses = {"unread", "reading", "read"}
        if status not in valid_statuses:
            err_console.print(
                f"[red]Invalid status:[/red] '{status}'. "
                f"Choose from: {', '.join(sorted(valid_statuses))}"
            )
            raise typer.Exit(code=1)

    db = get_db(db_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]Searching..."),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("search", total=None)

        from src.search.hybrid_search import HybridSearch

        engine = HybridSearch(db)
        results = engine.search(
            query=query, mode=mode, top_k=top_k, status_filter=status
        )

    db.close()

    if not results:
        console.print(f"[yellow]No results found for:[/yellow] '{query}'")
        raise typer.Exit(code=0)

    # Build results table
    table = Table(
        title=f"Search Results ({mode})",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Score", justify="right", width=7)
    table.add_column("Document", max_width=30)
    table.add_column("Snippet", max_width=60, no_wrap=False)
    table.add_column("Page", justify="right", width=5)
    table.add_column("Section", max_width=20)

    for i, r in enumerate(results, 1):
        # Truncate snippet for display
        snippet = r.content
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."

        doc_title = r.document_title or r.document_id[:8]
        page_str = str(r.page) if r.page else "—"
        section = r.section_title or "—"
        if len(section) > 20:
            section = section[:17] + "..."

        table.add_row(
            str(i),
            f"{r.score:.4f}",
            doc_title,
            snippet,
            page_str,
            section,
        )

    console.print()
    console.print(table)
    console.print(
        f"\n[dim]{len(results)} result(s) for '{query}' (mode={mode}, top_k={top_k})[/dim]"
    )
