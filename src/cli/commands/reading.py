"""Reading tracker commands for the Research Library CLI.

Commands for managing reading status, lists, and statistics.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.table import Table

from src.cli.utils import console, err_console, get_db


def register_commands(app: typer.Typer) -> None:
    """Register all reading tracker commands with the CLI app."""
    app.command(name="mark-unread")(mark_unread)
    app.command(name="mark-reading")(mark_reading)
    app.command(name="mark-read")(mark_read)
    app.command(name="reading-list")(reading_list)
    app.command(name="reading-stats")(reading_stats)


def mark_unread(
    document_id: str = typer.Argument(..., help="UUID of the document."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Mark a document as unread[/bold].

    Resets ``started_at`` and ``completed_at`` timestamps.

    Example::

        rl mark-unread abc-123-def
    """
    from src.core.reading_tracker import ReadingTracker

    db = get_db(db_path)
    tracker = ReadingTracker(db)
    tracker.update_status(document_id, "unread")
    db.close()

    console.print(
        f"[green]✓[/green] Marked [cyan]{document_id[:12]}...[/cyan] as [bold]unread[/bold]"
    )


def mark_reading(
    document_id: str = typer.Argument(..., help="UUID of the document."),
    notes: Optional[str] = typer.Option(
        None, "--notes", "-n", help="Optional reading notes."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Mark a document as currently reading[/bold].

    Automatically sets ``started_at`` if transitioning from unread.

    Example::

        rl mark-reading abc-123-def --notes "On chapter 3"
    """
    from src.core.reading_tracker import ReadingTracker

    db = get_db(db_path)
    tracker = ReadingTracker(db)
    tracker.update_status(document_id, "reading", notes=notes)
    db.close()

    status_line = f"[green]✓[/green] Marked [cyan]{document_id[:12]}...[/cyan] as [bold yellow]reading[/bold yellow]"
    if notes:
        status_line += f"\n    Notes: {notes}"
    console.print(status_line)


def mark_read(
    document_id: str = typer.Argument(..., help="UUID of the document."),
    notes: Optional[str] = typer.Option(
        None, "--notes", "-n", help="Optional reading notes."
    ),
    rating: Optional[int] = typer.Option(
        None, "--rating", "-r", help="Rating from 1 to 5.", min=1, max=5,
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Mark a document as read[/bold].

    Automatically sets ``completed_at`` (and ``started_at`` if not set).

    Example::

        rl mark-read abc-123-def --rating 5 --notes "Excellent paper"
    """
    from src.core.reading_tracker import ReadingTracker

    db = get_db(db_path)
    tracker = ReadingTracker(db)
    tracker.update_status(document_id, "read", notes=notes, rating=rating)
    db.close()

    stars = "⭐" * (rating or 0)
    status_line = f"[green]✓[/green] Marked [cyan]{document_id[:12]}...[/cyan] as [bold green]read[/bold green]"
    if rating:
        status_line += f"  {stars} ({rating}/5)"
    if notes:
        status_line += f"\n    Notes: {notes}"
    console.print(status_line)


def reading_list(
    status: Optional[str] = typer.Option(
        None,
        "--status",
        "-s",
        help="Filter by status: unread, reading, read.",
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]List documents by reading status[/bold].

    Displays a table of documents with their reading status, timestamps,
    notes, and ratings. Optionally filter by a specific status.

    Examples::

        rl reading-list
        rl reading-list --status reading
        rl reading-list --status read
    """
    from src.core.reading_tracker import ReadingTracker

    if status is not None:
        valid = {"unread", "reading", "read"}
        if status not in valid:
            err_console.print(
                f"[red]Invalid status:[/red] '{status}'. "
                f"Choose from: {', '.join(sorted(valid))}"
            )
            raise typer.Exit(code=1)

    db = get_db(db_path)
    tracker = ReadingTracker(db)
    entries = tracker.list_by_status(status=status)
    db.close()

    if not entries:
        if status:
            console.print(f"[yellow]No documents with status:[/yellow] {status}")
        else:
            console.print("[yellow]No tracked documents yet.[/yellow]")
        raise typer.Exit(code=0)

    # Build results table
    table = Table(
        title=f"Reading List{f' ({status})' if status else ''}",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Status", width=8)
    table.add_column("Document ID", max_width=14)
    table.add_column("Started", width=12)
    table.add_column("Completed", width=12)
    table.add_column("Rating", justify="center", width=6)
    table.add_column("Notes", max_width=30)

    for i, entry in enumerate(entries, 1):
        status_style = {
            "unread": "[dim]unread[/dim]",
            "reading": "[bold yellow]reading[/bold yellow]",
            "read": "[bold green]read[/bold green]",
        }.get(entry.status, entry.status)

        doc_id_display = entry.document_id[:12] + "..."
        started = (entry.started_at or "—")[:10]
        completed = (entry.completed_at or "—")[:10]
        rating_str = "⭐" * entry.rating if entry.rating else "—"
        notes_display = (entry.notes or "—")[:30]

        table.add_row(
            str(i),
            status_style,
            doc_id_display,
            started,
            completed,
            rating_str,
            notes_display,
        )

    console.print()
    console.print(table)
    console.print(f"\n[dim]{len(entries)} document(s){f' ({status})' if status else ''}[/dim]")


def reading_stats(
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Show reading progress statistics[/bold].

    Displays aggregate counts and completion rate.

    Example::

        rl reading-stats
    """
    from src.core.reading_tracker import ReadingTracker

    db = get_db(db_path)
    tracker = ReadingTracker(db)
    stats = tracker.get_stats()
    db.close()

    table = Table(
        title="Reading Statistics",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Count", justify="right", style="cyan")
    table.add_column("Visual", justify="left")

    total = stats.total
    if total > 0:
        bar_width = 30
        read_width = int(bar_width * stats.read / total)
        reading_width = int(bar_width * stats.reading / total)
        bar = (
            "[bold green]" + "█" * read_width + "[/bold green]"
            + "[bold yellow]" + "█" * reading_width + "[/bold yellow]"
            + "[dim]" + "░" * (bar_width - read_width - reading_width) + "[/dim]"
        )
    else:
        bar = "[dim]" + "░" * 30 + "[/dim]"

    table.add_row("Unread", str(stats.unread), "[dim]○[/dim]" * min(stats.unread, 10))
    table.add_row(
        "Reading",
        str(stats.reading),
        "[bold yellow]◐[/bold yellow]" * min(stats.reading, 10),
    )
    table.add_row("Read", str(stats.read), "[bold green]●[/bold green]" * min(stats.read, 10))
    table.add_row("─" * 15, "─" * 5, "─" * 30)
    table.add_row("Total", str(total), bar)
    table.add_row(
        "Completion Rate",
        f"{stats.completion_rate:.0%}",
        f"{stats.completion_rate:.1%}",
    )

    console.print()
    console.print(table)
