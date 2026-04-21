"""Research Library CLI — ``rl`` command-line interface.

Commands:

- ``rl scan <path>``  — Ingest a PDF into the library (extract → chunk → enrich → index).
- ``rl summarize <doc_id>`` — Summarize a document using extractive, abstractive, or hybrid strategy.
- ``rl search <query>`` — Search the library with FTS, vector, or hybrid mode.
- ``rl status`` — Show database statistics.
- ``rl export zotero`` — Export the library to Zotero-compatible formats.

All commands use Rich for colourful, formatted terminal output.

Usage::

    rl scan ./papers/my-paper.pdf
    rl scan ./papers/ --summarize
    rl summarize abc-123-def --strategy hybrid
    rl search "transformer attention mechanism" --mode hybrid --top-k 5
    rl status
    rl export zotero --format csv --output biblioteca.csv
"""

from __future__ import annotations

import typer

# Import extracted commands and sub-apps
from src.cli.commands.citations import register_app as _register_citations
from src.cli.commands.collection import register_app as _register_collection
from src.cli.commands.export import register_app as _register_export
from src.cli.commands.graph import register_app as _register_graph
from src.cli.commands.reading import register_commands as _register_reading
from src.cli.commands.scan import register_command as _register_scan
from src.cli.commands.search import register_command as _register_search
from src.cli.commands.status import register_command as _register_status
from src.cli.commands.summarize import register_command as _register_summarize
from src.cli.commands.sync import register_command as _register_sync
from src.cli.commands.watch import register_command as _register_watch
from src.cli.commands.web import register_command as _register_web

# ---------------------------------------------------------------------------
# Typer app
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="rl",
    help="Research Library — personal, local-first knowledge engine.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

# Register extracted commands and sub-apps
_register_citations(app)
_register_collection(app)
_register_export(app)
_register_graph(app)
_register_reading(app)
_register_scan(app)
_register_search(app)
_register_status(app)
_register_summarize(app)
_register_sync(app)
_register_watch(app)
_register_web(app)

# ---------------------------------------------------------------------------
# Entry point (for direct execution / debugging)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
