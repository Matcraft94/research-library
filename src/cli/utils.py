"""Shared utilities for the Research Library CLI.

Provides common helpers used across CLI commands:
- Database initialization
- File operations
- Document extraction
- LLM provider creation
- Console output helpers
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import pydantic
import toml

from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
)

# ---------------------------------------------------------------------------
# Console instances
# ---------------------------------------------------------------------------

console = Console()
err_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def get_db(db_path: str | None = None) -> "Database":
    """Initialise and return a Database connection.

    Falls back to ``./data/library.db`` if no path is given.
    """
    from src.core.database import Database

    path = db_path or "./data/library.db"
    db = Database(path)
    db.initialize()
    return db


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------


def file_hash(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def file_size(path: Path) -> int:
    """Return file size in bytes."""
    return path.stat().st_size


# Supported document extensions for the scan command.
SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".epub", ".djvu", ".djv"}


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def extract_document(
    file_path: str | Path,
    *,
    ocr_enabled: bool = False,
    ocr_languages: list[str] | None = None,
) -> "ExtractionResult":
    """Extract text from a document, routing to the correct extractor.

    Selects the appropriate extractor based on the file extension.

    Args:
        file_path: Path to the document file.
        ocr_enabled: Whether OCR is available as a fallback (PDF only).
        ocr_languages: Language codes for OCR (e.g. ['eng', 'spa']).

    Returns:
        ExtractionResult from the best available method.

    Raises:
        ValueError: If the file extension is not supported.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _extract_with_ocr_fallback(
            str(file_path), ocr_enabled=ocr_enabled, ocr_languages=ocr_languages,
        )
    elif ext == ".epub":
        from src.ingestion.extractors.epub_extractor import extract_epub
        return extract_epub(file_path)
    elif ext in (".djvu", ".djv"):
        from src.ingestion.extractors.djvu_extractor import extract_djvu
        return extract_djvu(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def _extract_with_ocr_fallback(
    file_path: str,
    *,
    ocr_enabled: bool = False,
    ocr_languages: list[str] | None = None,
) -> "ExtractionResult":
    """Extract from PDF, falling back to OCR if needed."""
    from src.ingestion.extractors.pdf_extractor import extract_pdf
    from src.ingestion.extractors.ocr_extractor import extract_with_ocr

    result = extract_pdf(file_path)

    # OCR fallback for poor-quality text extraction
    if ocr_enabled and result.extraction_quality < 0.5:
        ocr_result = extract_with_ocr(
            file_path, languages=ocr_languages or ["eng"]
        )
        if ocr_result.extraction_quality > result.extraction_quality:
            return ocr_result

    return result


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def create_llm_provider(cfg: Optional["LLMConfig"] = None):
    """Create an LLM provider from config."""
    from src.core.llm.registry import get_provider
    from src.core.config import load_config

    if cfg is None:
        cfg = load_config().llm

    return get_provider(cfg.model_dump())


# ---------------------------------------------------------------------------
# Progress helpers
# ---------------------------------------------------------------------------


def create_progress() -> Progress:
    """Create a Rich Progress instance with standard columns."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def print_success(message: str) -> None:
    """Print a success message."""
    console.print(f"[green]{message}[/green]")


def print_error(message: str) -> None:
    """Print an error message to stderr."""
    err_console.print(f"[red]Error:[/red] {message}")


def print_warning(message: str) -> None:
    """Print a warning message."""
    console.print(f"[yellow]Warning:[/yellow] {message}")


def print_info(message: str) -> None:
    """Print an info message."""
    console.print(f"[dim]{message}[/dim]")


# ---------------------------------------------------------------------------
# Summarization helper
# ---------------------------------------------------------------------------


def summarize_sync(
    text: str,
    doc_id: str,
    db: "Database",
    *,
    strategy: str = "abstractive",
    max_length: int = 500,
) -> str | None:
    """Generate a document summary synchronously using the Summarizer.

    Uses the LLM provider from config.toml.  Falls back to extractive
    summarization if no LLM provider is available.
    """
    import asyncio

    from src.summarization.summarizer import SummaryStrategy, extractive_summarize

    # Resolve strategy
    try:
        strat = SummaryStrategy(strategy)
    except ValueError:
        strat = SummaryStrategy.ABSTRACTIVE

    # For extractive strategy, no LLM is needed
    if strat == SummaryStrategy.EXTRACTIVE:
        return extractive_summarize(text) or None

    # For abstractive/hybrid, we need an LLM provider
    try:
        from src.core.config import load_config
        cfg = load_config()
    except (FileNotFoundError, toml.TomlDecodeError, pydantic.ValidationError):
        # Fallback to extractive
        return extractive_summarize(text) or None

    async def _do_summarize():
        from src.summarization.summarizer import Summarizer
        from src.core.llm.registry import get_provider

        provider = get_provider(cfg.llm.model_dump())
        summarizer = Summarizer(provider=provider)
        async with summarizer:
            result = await summarizer.summarize_text(
                text, strategy=strat, max_length=max_length
            )
        await provider.close()
        return result

    try:
        return asyncio.run(_do_summarize())
    except (RuntimeError, ConnectionError, TimeoutError) as exc:
        logger.warning("Summarization failed: %s", exc)
        # Fallback to extractive
        return extractive_summarize(text) or None
