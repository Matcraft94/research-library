"""Watch command for the Research Library CLI.

Monitors directories for new documents and auto-ingests them.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.cli.utils import console, err_console, get_db


def register_command(app: typer.Typer) -> None:
    """Register the watch command with the CLI app."""
    app.command()(watch)


def watch(
    path: Optional[str] = typer.Argument(
        None,
        help="Directory to watch for new PDF files. Falls back to config if omitted.",
    ),
    recursive: bool = typer.Option(
        True, "--recursive/--no-recursive",
        help="Monitor subdirectories recursively (default: True).",
    ),
    debounce: float = typer.Option(
        5.0, "--debounce",
        help="Debounce interval in seconds before processing a new/modified file.",
    ),
    scan_existing: bool = typer.Option(
        False, "--scan-existing",
        help="Scan and process existing PDF files on startup.",
    ),
    workers: int = typer.Option(
        1, "--workers", "-w",
        help="Number of parallel processing workers (default: 1).",
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file.",
    ),
    no_enrich: bool = typer.Option(
        False, "--no-enrich", help="Skip LLM-based metadata enrichment.",
    ),
    ocr: bool = typer.Option(
        False, "--ocr/--no-ocr",
        help=(
            "Enable OCR for scanned PDFs (default: off). OCR is opt-in because it "
            "is significantly slower than regular text extraction."
        ),
    ),
    ocr_languages: Optional[str] = typer.Option(
        None, "--ocr-languages",
        help=(
            "Comma-separated OCR language codes (e.g. 'eng,spa,fra'). "
            "Only used when --ocr is enabled."
        ),
    ),
) -> None:
    """[bold]Watch[/bold] directories for new PDF files and auto-ingest them.

    Starts a long-running file watcher using ``watchdog``.  When a PDF is
    created or modified in a watched directory, it is debounced and then
    fed through the existing scan pipeline (extract → chunk → enrich → index).

    If no ``path`` argument is given, reads default watch directories from
    ``config.toml`` (``[watcher]`` → ``directories``).  Press ``Ctrl+C`` to
    stop gracefully.

    Examples::

        rl watch ./papers/
        rl watch ./papers/ --debounce 10 --scan-existing
        rl watch ./papers/ --no-recursive --workers 2
    """
    from src.core.watcher import FileWatcher

    # Resolve watch directories: CLI arg > config > error
    watch_dirs: list[str] = []
    if path is not None:
        watch_dirs = [path]
    else:
        try:
            from src.core.config import load_config
            cfg = load_config()
            watch_dirs = cfg.watcher.directories
        except (FileNotFoundError, Exception):
            pass

    if not watch_dirs:
        err_console.print(
            "[red]Error:[/red] No watch directory specified. "
            "Provide a path argument or configure [watcher] in config.toml."
        )
        raise typer.Exit(code=1)

    # Validate directories
    for d in watch_dirs:
        p = Path(d)
        if not p.exists():
            err_console.print(f"[red]Error:[/red] Directory not found: {d}")
            raise typer.Exit(code=1)
        if not p.is_dir():
            err_console.print(f"[red]Error:[/red] Not a directory: {d}")
            raise typer.Exit(code=1)

    # Clamp workers
    workers = max(1, min(workers, 16))
    db = get_db(db_path)

    # Resolve OCR configuration for watch
    _watch_ocr_languages: list[str] = ["eng", "spa"]
    if ocr:
        if ocr_languages:
            _watch_ocr_languages = [lang.strip() for lang in ocr_languages.split(",") if lang.strip()]
        else:
            try:
                from src.core.config import load_config
                cfg = load_config()
                _watch_ocr_languages = cfg.ocr.languages
            except (FileNotFoundError, Exception):
                pass

    processed = 0
    errors = 0

    def _on_new_document(doc_path: Path) -> None:
        """Process a single document detected by the watcher."""
        nonlocal processed, errors
        try:
            # Import scan function from scan module
            from src.cli.commands.scan import _scan_single_document_safe
            _scan_single_document_safe(
                doc_path, db,
                no_enrich=no_enrich,
                ocr_enabled=ocr,
                ocr_languages=_watch_ocr_languages,
            )
            processed += 1
            console.print(
                f"[green]✓[/green] Auto-ingested: [cyan]{doc_path.name}[/cyan]"
            )
        except Exception as exc:
            errors += 1
            err_console.print(
                f"[red]✗[/red] Failed to auto-ingest [cyan]{doc_path.name}[/cyan]: {exc}"
            )

    watcher = FileWatcher(
        watch_dirs=[str(Path(d).resolve()) for d in watch_dirs],
        processor_callback=_on_new_document,
        recursive=recursive,
        debounce_interval=debounce,
        scan_existing=scan_existing,
        batch_size=0,
    )

    # Display info panel
    info_lines = [
        f"Directories: {', '.join(watch_dirs)}",
        f"Recursive: {recursive}",
        f"Debounce: {debounce}s",
        f"Workers: {workers}",
        f"OCR: {'enabled' if ocr else 'disabled'}",
    ]
    if ocr:
        info_lines.append(f"OCR Languages: {', '.join(_watch_ocr_languages)}")

    table = Table(
        title="File Watcher",
        show_header=False,
        border_style="blue",
        title_style="bold",
    )
    table.add_column("Setting", style="bold cyan")
    table.add_column("Value", style="white")
    for line in info_lines:
        key, val = line.split(": ", 1)
        table.add_row(key, val)

    console.print()
    console.print(table)
    console.print()
    console.print(
        Panel(
            "[yellow]Press Ctrl+C to stop the watcher.[/yellow]",
            border_style="yellow",
        )
    )

    try:
        watcher.start()
        # Block the main thread until interrupted
        while watcher.is_running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping watcher...[/yellow]")
    finally:
        try:
            watcher.stop()
        except RuntimeError:
            pass  # Not started yet
        db.close()

    console.print(
        f"\n[bold]Watch session ended.[/bold]  "
        f"Processed: [green]{processed}[/green], Errors: [red]{errors}[/red]"
    )
