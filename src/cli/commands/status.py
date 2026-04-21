"""Status command for the Research Library CLI.

Shows database statistics and health information.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from src.cli.utils import console, get_db


def register_command(app: typer.Typer) -> None:
    """Register the status command with the CLI app."""
    app.command()(status)


def status(
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Show database statistics[/bold] and health information.

    Displays:
    - Total documents, chunks, and quotes
    - Database file size
    - Index coverage (FTS / vector)
    - Recent indexing activity
    """
    db = get_db(db_path)

    table = Table(
        title="Research Library Status",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="cyan")

    # Core counts
    doc_count = db.fetchone("SELECT COUNT(*) AS cnt FROM documents")
    chunk_count = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")
    quote_count = db.fetchone("SELECT COUNT(*) AS cnt FROM quotes")
    collection_count = db.fetchone("SELECT COUNT(*) AS cnt FROM collections")

    table.add_row("Documents", str(doc_count["cnt"] if doc_count else 0))
    table.add_row("Chunks", str(chunk_count["cnt"] if chunk_count else 0))
    table.add_row("Quotes", str(quote_count["cnt"] if quote_count else 0))
    table.add_row("Collections", str(collection_count["cnt"] if collection_count else 0))

    # FTS coverage
    fts_count = db.fetchone("SELECT COUNT(*) AS cnt FROM fts_chunk_map")
    table.add_row("FTS Entries", str(fts_count["cnt"] if fts_count else 0))

    # Vector coverage (may not exist if sqlite-vec unavailable)
    try:
        vec_count = db.fetchone("SELECT COUNT(*) AS cnt FROM vec_chunks")
        table.add_row("Vector Entries", str(vec_count["cnt"] if vec_count else 0))
    except sqlite3.OperationalError:
        table.add_row("Vector Entries", "[dim]N/A[/dim]")

    # DB file size
    db_file = Path(db._db_path)
    if db_file.exists():
        size_mb = db_file.stat().st_size / (1024 * 1024)
        table.add_row("Database Size", f"{size_mb:.1f} MB")
    else:
        table.add_row("Database Size", "—")

    # Reading status breakdown
    reading_stats = db.fetchall(
        "SELECT status, COUNT(*) AS cnt FROM reading_status GROUP BY status"
    )
    if reading_stats:
        status_parts = []
        for row in reading_stats:
            status_parts.append(f"{row['status']}: {row['cnt']}")
        table.add_row("Reading Status", " | ".join(status_parts))

    # Recent documents
    recent = db.fetchall(
        """SELECT title, indexed_at FROM documents
           ORDER BY indexed_at DESC LIMIT 5"""
    )
    table.add_row("─" * 20, "─" * 20)

    if recent:
        for i, row in enumerate(recent, 1):
            title = row["title"] or "Untitled"
            if len(title) > 35:
                title = title[:32] + "..."
            date = row["indexed_at"][:10] if row["indexed_at"] else "?"
            table.add_row(f"  Recent #{i}", f"{title} ({date})")
    else:
        table.add_row("  Recent", "[dim]No documents yet[/dim]")

    db.close()

    console.print()
    console.print(table)
