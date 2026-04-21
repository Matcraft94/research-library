"""Obsidian sync command for the Research Library CLI.

Syncs documents to an Obsidian vault as Markdown notes.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.cli.utils import console, get_db


def register_command(app: typer.Typer) -> None:
    """Register the sync-obsidian command with the CLI app."""
    app.command(name="sync-obsidian")(sync_obsidian)


def sync_obsidian(
    force: bool = typer.Option(
        False, "--force", help="Regenerate all notes even if unchanged."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Sync documents[/bold] to an Obsidian vault as Markdown notes.

    Generates one Markdown note per document with YAML frontmatter,
    summary, key concepts as wiki-links, quotes, and collection links.

    Without ``--force``, only documents modified since the last sync
    are regenerated.  A Map-of-Content index page is also created.

    Examples::

        rl sync-obsidian
        rl sync-obsidian --force
    """
    from src.obsidian.sync import sync_to_obsidian

    db = get_db(db_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Syncing to Obsidian vault...", total=None)
        result = sync_to_obsidian(db=db, force=force)

    db.close()

    # Build summary table
    table = Table(
        title="Obsidian Sync",
        show_header=True,
        header_style="bold cyan",
        border_style="green",
        title_style="bold",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Count", justify="right", style="cyan")

    table.add_row("Notes synced", str(result.synced))
    table.add_row("Notes skipped (unchanged)", str(result.skipped))
    table.add_row("Errors", str(result.errors))

    console.print()
    console.print(table)

    if result.errors:
        console.print(
            f"\n[yellow]⚠ {result.errors} error(s) occurred. Check logs for details.[/yellow]"
        )
    elif result.synced == 0 and result.skipped == 0:
        console.print("\n[dim]No documents in database to sync.[/dim]")
    else:
        console.print("\n[green]✓ Sync complete![/green]")
