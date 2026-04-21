"""CLI module — Typer-based command-line interface for Research Library.

Provides three commands:
    rl scan <path>   — Ingest a PDF: extract, chunk, enrich, index.
    rl search <query> — Hybrid search across the library.
    rl status        — Show database statistics.

The ``app`` Typer instance is created in :mod:`src.cli.main` and exposed
via the ``pyproject.toml`` entry point::

    rl = "src.cli.main:app"
"""
