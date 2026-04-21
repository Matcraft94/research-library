"""Collection sub-app for the Research Library CLI.

Manages virtual shelves (collections) of documents.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.panel import Panel
from rich.table import Table

from src.cli.utils import console, err_console, get_db


collection_app = typer.Typer(
    name="collection",
    help="Manage virtual shelves (collections) of documents.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def register_app(app: typer.Typer) -> None:
    """Register the collection sub-app with the main CLI app."""
    app.add_typer(collection_app, name="collection")


@collection_app.command("create")
def collection_create(
    name: str = typer.Argument(..., help="Name for the new collection."),
    description: Optional[str] = typer.Option(
        None, "--description", "-d", help="Optional description."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Create[/bold] a new collection (virtual shelf)."""
    from src.core.collections import CollectionManager, CollectionDuplicateError

    db = get_db(db_path)
    mgr = CollectionManager(db)

    try:
        col = mgr.create(name, description=description)
    except CollectionDuplicateError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        db.close()
        raise typer.Exit(code=1)

    db.close()

    console.print(
        Panel(
            f"[bold green]✓ Created collection[/bold green]\n\n"
            f"  Name:        [cyan]{col.name}[/cyan]\n"
            f"  ID:          [dim]{col.id}[/dim]\n"
            + (f"  Description: {col.description}\n" if col.description else ""),
            title="Collection",
            border_style="green",
        )
    )


@collection_app.command("list")
def collection_list(
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]List[/bold] all collections."""
    from src.core.collections import CollectionManager

    db = get_db(db_path)
    mgr = CollectionManager(db)
    collections = mgr.list_all()
    db.close()

    if not collections:
        console.print("[dim]No collections found. Create one with:[/dim]")
        console.print("[cyan]  rl collection create <name>[/cyan]")
        return

    table = Table(
        title="Collections",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("Name", style="bold")
    table.add_column("Description", max_width=40)
    table.add_column("Docs", justify="right", width=5)
    table.add_column("ID", style="dim", max_width=36)
    table.add_column("Created", width=10)

    for col in collections:
        date_str = col.created_at[:10] if col.created_at else "—"
        desc = col.description or "—"
        table.add_row(
            col.name,
            desc,
            str(len(col.document_ids)),
            col.id,
            date_str,
        )

    console.print()
    console.print(table)


@collection_app.command("show")
def collection_show(
    collection_id: str = typer.Argument(..., help="Collection UUID."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Show[/bold] details of a specific collection."""
    from src.core.collections import CollectionManager, CollectionNotFoundError

    db = get_db(db_path)
    mgr = CollectionManager(db)

    try:
        col = mgr.get(collection_id)
    except CollectionNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        db.close()
        raise typer.Exit(code=1)

    db.close()

    details = (
        f"  Name:        [bold cyan]{col.name}[/bold cyan]\n"
        f"  ID:          [dim]{col.id}[/dim]\n"
        f"  Description: {col.description or '—'}\n"
        f"  Documents:   {len(col.document_ids)}\n"
        f"  Created:     {col.created_at[:10] if col.created_at else '—'}\n"
        f"  Updated:     {col.updated_at[:10] if col.updated_at else '—'}"
    )

    console.print()
    console.print(Panel(details, title=f"Collection: {col.name}", border_style="blue"))

    if col.document_ids:
        doc_table = Table(
            title=f"Documents in '{col.name}'",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
        )
        doc_table.add_column("#", style="dim", width=3)
        doc_table.add_column("Document ID", style="cyan")

        for i, doc_id in enumerate(col.document_ids, 1):
            doc_table.add_row(str(i), doc_id)

        console.print()
        console.print(doc_table)


@collection_app.command("add")
def collection_add(
    collection_id: str = typer.Argument(..., help="Collection UUID."),
    document_id: str = typer.Argument(..., help="Document UUID to add."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Add[/bold] a document to a collection."""
    from src.core.collections import (
        CollectionManager,
        CollectionNotFoundError,
        DocumentAlreadyInCollectionError,
    )

    db = get_db(db_path)
    mgr = CollectionManager(db)

    try:
        col = mgr.add_document(collection_id, document_id)
    except CollectionNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        db.close()
        raise typer.Exit(code=1)
    except DocumentAlreadyInCollectionError as exc:
        err_console.print(f"[yellow]Warning:[/yellow] {exc}")
        db.close()
        raise typer.Exit(code=1)

    db.close()

    console.print(
        f"[green]✓[/green] Added document [cyan]{document_id[:8]}…[/cyan] "
        f"to collection [bold]{col.name}[/bold] "
        f"({len(col.document_ids)} doc(s) total)"
    )


@collection_app.command("remove")
def collection_remove(
    collection_id: str = typer.Argument(..., help="Collection UUID."),
    document_id: str = typer.Argument(..., help="Document UUID to remove."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Remove[/bold] a document from a collection."""
    from src.core.collections import (
        CollectionManager,
        CollectionNotFoundError,
        DocumentNotInCollectionError,
    )

    db = get_db(db_path)
    mgr = CollectionManager(db)

    try:
        col = mgr.remove_document(collection_id, document_id)
    except CollectionNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        db.close()
        raise typer.Exit(code=1)
    except DocumentNotInCollectionError as exc:
        err_console.print(f"[yellow]Warning:[/yellow] {exc}")
        db.close()
        raise typer.Exit(code=1)

    db.close()

    console.print(
        f"[green]✓[/green] Removed document [cyan]{document_id[:8]}…[/cyan] "
        f"from collection [bold]{col.name}[/bold] "
        f"({len(col.document_ids)} doc(s) remaining)"
    )


@collection_app.command("delete")
def collection_delete(
    collection_id: str = typer.Argument(..., help="Collection UUID to delete."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Delete[/bold] a collection permanently."""
    from src.core.collections import CollectionManager, CollectionNotFoundError

    db = get_db(db_path)
    mgr = CollectionManager(db)

    try:
        mgr.delete(collection_id)
    except CollectionNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        db.close()
        raise typer.Exit(code=1)

    db.close()

    console.print(
        f"[green]✓[/green] Deleted collection [dim]{collection_id}[/dim]"
    )
