"""Export sub-app for the Research Library CLI.

Export the library to external formats.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
)

from src.cli.utils import console, err_console, get_db


export_app = typer.Typer(
    name="export",
    help="Export the library to external formats.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def register_app(app: typer.Typer) -> None:
    """Register the export sub-app with the main CLI app."""
    app.add_typer(export_app, name="export")


@export_app.command("zotero")
def export_zotero(
    format: str = typer.Option(
        "csv", "--format", "-f",
        help="Export format: csv or csl-json.",
    ),
    output: str = typer.Option(
        ..., "--output", "-o",
        help="Output file path (required).",
    ),
    collection: Optional[str] = typer.Option(
        None, "--collection", "-c",
        help="Filter by collection name.",
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file.",
    ),
) -> None:
    """[bold]Export[/bold] the library to Zotero-compatible formats.

    Exports documents from the library to CSV or CSL-JSON format,
    suitable for import into Zotero or other reference managers.

    Use ``--collection`` to export only documents belonging to a
    specific collection by name.

    Examples::

        rl export zotero --output biblioteca.csv
        rl export zotero --format csl-json --output biblioteca.json
        rl export zotero --format csv --output ml.csv --collection "Machine Learning"
    """
    valid_formats = {"csv", "csl-json"}
    if format not in valid_formats:
        err_console.print(
            f"[red]Invalid format:[/red] '{format}'. "
            f"Choose from: {', '.join(sorted(valid_formats))}"
        )
        raise typer.Exit(code=1)

    resolved_db_path = db_path or "./data/library.db"
    db = get_db(db_path)

    # Resolve collection filter
    collection_id: str | None = None
    if collection:
        from src.core.collections import CollectionManager, CollectionNotFoundError

        mgr = CollectionManager(db)
        try:
            # Resolve by name: find the collection with this name
            all_collections = mgr.list_all()
            matches = [c for c in all_collections if c.name == collection]
            if not matches:
                err_console.print(
                    f"[red]Collection not found:[/red] '{collection}'. "
                    f"Use 'rl collection list' to see available collections."
                )
                db.close()
                raise typer.Exit(code=1)
            collection_id = matches[0].id
        except CollectionNotFoundError:
            err_console.print(
                f"[red]Collection not found:[/red] '{collection}'"
            )
            db.close()
            raise typer.Exit(code=1)

    # Perform export
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Exporting library...", total=None)

        try:
            from src.export.zotero_exporter import export_to_csv, export_to_csl_json
        except ImportError:
            db.close()
            err_console.print(
                "[red]Error:[/red] Zotero exporter module not found. "
                "Ensure src.export.zotero_exporter is available."
            )
            raise typer.Exit(code=1)

        if format == "csv":
            count = export_to_csv(resolved_db_path, output, collection_id=collection_id)
        else:
            count = export_to_csl_json(resolved_db_path, output, collection_id=collection_id)

    db.close()

    console.print(
        Panel(
            f"[bold green]Export complete![/bold green]\n\n"
            f"  Format:      [cyan]{format}[/cyan]\n"
            f"  Output:      [cyan]{output}[/cyan]\n"
            f"  Documents:   [green]{count}[/green]"
            + (f"\n  Collection:  [yellow]{collection}[/yellow]" if collection else ""),
            title="Export Summary",
            border_style="green",
        )
    )
