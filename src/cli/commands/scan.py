"""Scan command for the Research Library CLI.

Ingest a PDF into the library (extract → chunk → enrich → index).
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pydantic
import toml
import typer
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

from src.cli.utils import (
    console,
    err_console,
    extract_document,
    file_hash,
    file_size,
    get_db,
    SUPPORTED_EXTENSIONS,
)


def register_command(app: typer.Typer) -> None:
    """Register the scan command with the main CLI app."""
    app.command()(scan)


def scan(
    path: str = typer.Argument(..., help="Path to a document file (PDF, EPUB, DJVU) or directory of documents."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
    no_enrich: bool = typer.Option(
        False, "--no-enrich", help="Skip LLM-based metadata enrichment."
    ),
    recursive: bool = typer.Option(
        True, "--recursive/--no-recursive",
        help="Recurse into subdirectories (default: True).",
    ),
    workers: int = typer.Option(
        1, "--workers", "-w",
        help="Number of parallel workers for batch scanning (default: 1, max recommended: 4).",
    ),
    skip_existing: bool = typer.Option(
        True, "--skip-existing/--no-skip-existing",
        help="Skip files already indexed by hash (default: True).",
    ),
    profile: bool = typer.Option(
        False, "--profile", help="Enable performance profiling for the scan."
    ),
    profile_output: Optional[str] = typer.Option(
        None, "--profile-output",
        help="Save profiling metrics to file (JSON or CSV based on extension). Implies --profile."
    ),
    ocr: bool = typer.Option(
        False, "--ocr/--no-ocr",
        help=(
            "Enable OCR for scanned PDFs (default: off). OCR is opt-in because it "
            "is significantly slower than regular text extraction. Use --ocr for "
            "image-based or scanned documents, --no-ocr (the default) for normal text PDFs."
        ),
    ),
    ocr_languages: Optional[str] = typer.Option(
        None, "--ocr-languages",
        help=(
            "Comma-separated OCR language codes (e.g. 'eng,spa,fra'). "
            "Overrides the config.toml [ocr] languages setting. "
            "Only used when --ocr is enabled."
        ),
    ),
    summarize: bool = typer.Option(
        False, "--summarize",
        help=(
            "Generate an automatic summary for each document after indexing. "
            "Uses the LLM provider configured in config.toml."
        ),
    ),
    summarize_strategy: str = typer.Option(
        "abstractive", "--summarize-strategy",
        help=(
            "Summarization strategy to use with --summarize: "
            "extractive, abstractive, or hybrid."
        ),
    ),
) -> None:
    """[bold]Scan and index[/bold] a document file or directory into the library.

    The pipeline runs four stages (plus an optional fifth):

    1. [cyan]Extract[/cyan] — Pull text and metadata from the document.
    2. [cyan]Chunk[/cyan] — Split text into semantic chunks.
    3. [cyan]Enrich[/cyan] — Extract metadata via LLM (optional).
    4. [cyan]Index[/cyan] — Embed chunks and insert into FTS + vector indexes.
    5. [cyan]Summarize[/cyan] — Generate a document summary (optional, ``--summarize``).

    Supported formats: PDF, EPUB, DJVU.

    When scanning a directory, all supported document files are found
    recursively by default.  Use ``--no-recursive`` to limit scanning to the
    top-level directory only.  For large collections, use ``--workers N`` to
    process files in parallel.

    Examples::

        rl scan ./papers/
        rl scan ./papers/ --workers 4
        rl scan ./papers/ --no-recursive
        rl scan ./paper.pdf --no-enrich
        rl scan ./paper.pdf --summarize --summarize-strategy hybrid
        rl scan ./book.epub
        rl scan ./paper.djvu
    """
    from src.core.models import Document

    # Enable profiling if --profile-output is given (implies --profile)
    if profile_output and not profile:
        profile = True

    # Resolve OCR configuration: CLI flags > config.toml > defaults
    _ocr_enabled = ocr
    _ocr_languages: list[str] = ["eng", "spa"]
    if _ocr_enabled:
        if ocr_languages:
            # CLI override: parse comma-separated language codes
            _ocr_languages = [lang.strip() for lang in ocr_languages.split(",") if lang.strip()]
        else:
            # Try to read from config.toml
            try:
                from src.core.config import load_config
                cfg = load_config()
                _ocr_languages = cfg.ocr.languages
            except (FileNotFoundError, Exception):
                pass  # Use defaults

    # Set up the profiler collector if profiling is enabled
    _profiler_collector = None
    if profile:
        from src.core.profiler import MetricsCollector
        _profiler_collector = MetricsCollector()

    target = Path(path)

    # Collect document files
    if target.is_file():
        if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            err_console.print(
                f"[red]Error:[/red] Unsupported file format: {target.suffix} "
                f"(supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))})"
            )
            raise typer.Exit(code=1)
        doc_files = [target]
    elif target.is_dir():
        doc_files: list[Path] = []
        glob_fn = target.rglob if recursive else target.glob
        for ext in sorted(SUPPORTED_EXTENSIONS):
            doc_files.extend(glob_fn(f"*{ext}"))
        doc_files = sorted(set(doc_files))  # deduplicate (e.g. .djvu matches .djv)
        if not doc_files:
            err_console.print(f"[yellow]No document files found in:[/yellow] {target}")
            raise typer.Exit(code=0)
    else:
        err_console.print(f"[red]Error:[/red] Path not found: {target}")
        raise typer.Exit(code=1)

    # Clamp workers to a reasonable range
    workers = max(1, min(workers, 8))

    db = get_db(db_path)

    total = len(doc_files)
    total_indexed = 0
    total_skipped = 0
    total_errors = 0
    total_chunks = 0

    # Progress bar for batch scanning
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        TextColumn("  {task.fields[stats]}"),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Scanning documents",
            total=total,
            stats=f"0/{total} done | 0 skipped | 0 errors",
        )

        if workers <= 1:
            # Single-threaded processing
            for doc_path in doc_files:
                try:
                    n_chunks, doc_id = _scan_single_document(
                        doc_path, db, no_enrich=no_enrich,
                        skip_existing=skip_existing,
                        profiler_collector=_profiler_collector,
                        ocr_enabled=_ocr_enabled,
                        ocr_languages=_ocr_languages,
                        summarize=summarize,
                        summarize_strategy=summarize_strategy,
                    )
                    if n_chunks < 0:
                        total_skipped += 1
                    else:
                        total_chunks += n_chunks
                        total_indexed += 1
                except Exception as exc:
                    total_errors += 1
                    err_console.print(f"[red]Failed:[/red] {doc_path.name}: {exc}")
                progress.update(
                    task,
                    advance=1,
                    stats=(
                        f"{total_indexed + total_skipped + total_errors}/{total} done"
                        f" | {total_skipped} skipped | {total_errors} errors"
                    ),
                )
        else:
            # Multi-threaded processing
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_path = {
                    executor.submit(
                        _scan_single_document_safe,
                        doc_path, db_path, no_enrich=no_enrich,
                        skip_existing=skip_existing,
                        ocr_enabled=_ocr_enabled,
                        ocr_languages=_ocr_languages,
                    ): doc_path
                    for doc_path in doc_files
                }

                for future in as_completed(future_to_path):
                    doc_path = future_to_path[future]
                    try:
                        result = future.result()
                        if result.skipped:
                            total_skipped += 1
                        elif result.error:
                            total_errors += 1
                            err_console.print(
                                f"[red]Failed:[/red] {doc_path.name}: {result.error}"
                            )
                        else:
                            total_chunks += result.chunks
                            total_indexed += 1
                    except Exception as exc:
                        total_errors += 1
                        err_console.print(
                            f"[red]Failed:[/red] {doc_path.name}: {exc}"
                        )
                    progress.update(
                        task,
                        advance=1,
                        stats=(
                            f"{total_indexed + total_skipped + total_errors}/{total} done"
                            f" | {total_skipped} skipped | {total_errors} errors"
                        ),
                    )

    db.close()

    console.print()
    ocr_status = "[green]On[/green] (languages: {})".format(", ".join(_ocr_languages)) if _ocr_enabled else "[dim]Off[/dim]"
    console.print(
        Panel(
            f"[bold green]Scan complete![/bold green]\n\n"
            f"  Files found:   [cyan]{total}[/cyan]\n"
            f"  Indexed:       [green]{total_indexed}[/green]\n"
            f"  Skipped:       [yellow]{total_skipped}[/yellow]\n"
            f"  Errors:        [red]{total_errors}[/red]\n"
            f"  Total chunks:  [cyan]{total_chunks}[/cyan]\n"
            f"  OCR:           {ocr_status}",
            title="Summary",
            border_style="green",
        )
    )

    # Show profiling summary if enabled
    if profile and _profiler_collector is not None:
        console.print()
        console.print(_profiler_collector.summary())

        if profile_output:
            from src.core.profiler import MetricsCollector
            out_path = Path(profile_output)
            if out_path.suffix.lower() == ".csv":
                _profiler_collector.export_csv(out_path)
            else:
                _profiler_collector.export_json(out_path)
            console.print(f"[dim]Profiling metrics saved to:[/dim] {out_path}")


def _extract_with_ocr_fallback(
    file_path: str,
    *,
    ocr_enabled: bool = False,
    ocr_languages: list[str] | None = None,
) -> "ExtractionResult":
    """Extract text from a PDF, optionally using OCR for scanned documents.

    When OCR is enabled and regular extraction yields poor results (low quality
    or empty text), falls back to OCR extraction.

    Args:
        file_path: Path to the PDF file.
        ocr_enabled: Whether OCR is available as a fallback.
        ocr_languages: Language codes for OCR (e.g. ['eng', 'spa']).

    Returns:
        ExtractionResult from the best available method.
    """
    from src.ingestion.extractors.pdf_extractor import extract_pdf

    # Try regular extraction first
    result = extract_pdf(file_path)

    # If OCR is enabled and regular extraction quality is poor, try OCR
    if ocr_enabled and result.extraction_quality < 0.3:
        try:
            from src.ingestion.extractors.ocr_extractor import extract_with_ocr

            ocr_result = extract_with_ocr(
                file_path,
                languages=ocr_languages or ["eng", "spa"],
            )
            # Use OCR result if it's better
            if ocr_result.extraction_quality > result.extraction_quality:
                return ocr_result
        except Exception as exc:
            # OCR failed — log but don't crash, return regular result
            err_console.print(
                f"[yellow]OCR fallback failed[/yellow] ({Path(file_path).name}): {exc}"
            )

    return result


def _scan_single_document(
    doc_path: Path,
    db: "Database",
    *,
    no_enrich: bool = False,
    skip_existing: bool = True,
    profiler_collector: "MetricsCollector | None" = None,
    ocr_enabled: bool = False,
    ocr_languages: list[str] | None = None,
    summarize: bool = False,
    summarize_strategy: str = "abstractive",
) -> tuple[int, str | None]:
    """Process a single document through the full pipeline.

    Supports PDF, EPUB, and DJVU files.  OCR fallback only applies to PDF.

    Returns:
        Tuple of (chunk_count, document_id).
        chunk_count: Positive int if indexed, -1 if skipped.
        document_id: UUID of the document, or None if skipped.
    """
    from src.core.models import Document
    from src.ingestion.chunker import chunk_from_extraction
    from src.search.indexer import Indexer

    filename = doc_path.name

    # Set up per-document profiler if collector is provided
    _doc_profiler = None
    if profiler_collector is not None:
        from src.core.profiler import PipelineProfiler
        _doc_profiler = PipelineProfiler(document_name=filename)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    ) as progress:

        # Stage 1: Extract
        task = progress.add_task(f"[cyan]Extracting[/cyan] {filename}", total=100)
        try:
            if _doc_profiler:
                with _doc_profiler.stage("extraction"):
                    result = extract_document(
                        doc_path, ocr_enabled=ocr_enabled, ocr_languages=ocr_languages,
                    )
            else:
                result = extract_document(
                    doc_path, ocr_enabled=ocr_enabled, ocr_languages=ocr_languages,
                )
        except Exception as exc:
            err_console.print(f"[red]Extraction failed:[/red] {filename}: {exc}")
            if _doc_profiler:
                _doc_profiler.set_error(str(exc))
                _doc_profiler.finish()
                profiler_collector.add(_doc_profiler)
            raise
        progress.update(task, completed=25)

        # Check if already indexed (by file hash)
        _file_hash = file_hash(doc_path)
        existing = db.fetchone(
            "SELECT id FROM documents WHERE file_hash = ?", (_file_hash,)
        )
        if existing:
            progress.update(task, completed=100)
            if skip_existing:
                console.print(f"[dim]Already indexed:[/dim] {filename}")
                return -1, None
            # If skip_existing=False, delete old record and re-index
            console.print(f"[yellow]Re-indexing:[/yellow] {filename}")
            with db.connection() as conn:
                conn.execute("DELETE FROM documents WHERE file_hash = ?", (_file_hash,))
                conn.commit()

        # Create document record
        doc = Document(
            file_path=str(doc_path.resolve()),
            file_hash=_file_hash,
            file_size=file_size(doc_path),
            title=result.metadata.get("title") or doc_path.stem,
            page_count=result.page_count,
            extraction_quality=result.extraction_quality,
        )
        progress.update(task, completed=40)

        # Stage 2: Chunk
        progress.update(task, description=f"[cyan]Chunking[/cyan] {filename}")
        if _doc_profiler:
            with _doc_profiler.stage("chunking"):
                chunks = chunk_from_extraction(
                    document_id=doc.id,
                    extraction_result=result,
                )
        else:
            chunks = chunk_from_extraction(
                document_id=doc.id,
                extraction_result=result,
            )
        progress.update(task, completed=60)

        # Stage 3: Enrich (optional)
        metadata_update = {}
        if not no_enrich:
            progress.update(task, description=f"[cyan]Enriching[/cyan] {filename}")
            try:
                if _doc_profiler:
                    with _doc_profiler.stage("enrichment"):
                        metadata_update = _enrich_sync(result.full_text, doc)
                else:
                    metadata_update = _enrich_sync(result.full_text, doc)
            except Exception as exc:
                err_console.print(
                    f"[yellow]Enrichment skipped[/yellow] ({filename}): {exc}"
                )
        progress.update(task, completed=75)

        # Insert document into DB
        _insert_document(db, doc, metadata_update)
        progress.update(task, completed=85)

        # Stage 4: Index
        progress.update(task, description=f"[cyan]Indexing[/cyan] {filename}")
        if _doc_profiler:
            with _doc_profiler.stage("indexing"):
                indexer = Indexer(db)
                indexed = indexer.index_chunks(chunks)
        else:
            indexer = Indexer(db)
            indexed = indexer.index_chunks(chunks)

        # Stage 5: Summarize (optional)
        summary_text: str | None = None
        if summarize:
            progress.update(task, description=f"[cyan]Summarizing[/cyan] {filename}")
            try:
                from src.cli.utils import summarize_sync
                summary_text = summarize_sync(
                    result.full_text, doc.id, db,
                    strategy=summarize_strategy,
                )
                if summary_text:
                    # Store summary in the documents table
                    with db.connection() as conn:
                        conn.execute(
                            "UPDATE documents SET summary = ?, updated_at = datetime('now') WHERE id = ?",
                            (summary_text, doc.id),
                        )
                        conn.commit()
            except Exception as exc:
                err_console.print(
                    f"[yellow]Summarization skipped[/yellow] ({filename}): {exc}"
                )
        progress.update(task, completed=100)

    # Finish profiling for this document
    if _doc_profiler:
        _doc_profiler.finish()
        profiler_collector.add(_doc_profiler)

    status_line = (
        f"[green]✓[/green] {filename}: "
        f"{result.page_count} pages, {len(chunks)} chunks, "
        f"{indexed} indexed"
    )
    if summary_text:
        status_line += ", [cyan]summarized[/cyan]"
    console.print(status_line)
    return len(chunks), doc.id


class ScanResult:
    """Result holder for a single file scan — used by parallel workers."""

    __slots__ = ("chunks", "skipped", "error")

    def __init__(
        self,
        *,
        chunks: int = 0,
        skipped: bool = False,
        error: str | None = None,
    ) -> None:
        self.chunks = chunks
        self.skipped = skipped
        self.error = error


def _scan_single_document_safe(
    doc_path: Path,
    db_path: str | None,
    *,
    no_enrich: bool = False,
    skip_existing: bool = True,
    ocr_enabled: bool = False,
    ocr_languages: list[str] | None = None,
) -> ScanResult:
    """Thread-safe wrapper around ``_scan_single_document``.

    Each worker opens its own database connection to avoid SQLite thread
    contention.
    """
    try:
        db = get_db(db_path)
        try:
            n, _doc_id = _scan_single_document(
                doc_path, db, no_enrich=no_enrich, skip_existing=skip_existing,
                ocr_enabled=ocr_enabled, ocr_languages=ocr_languages,
            )
            if n < 0:
                return ScanResult(skipped=True)
            return ScanResult(chunks=n)
        finally:
            db.close()
    except Exception as exc:
        return ScanResult(error=str(exc))


def _collect_document_files(
    directory: Path,
    recursive: bool = True,
) -> list[Path]:
    """Collect all supported document files from a directory.

    Args:
        directory: Directory to scan.
        recursive: If True, recurse into subdirectories.

    Returns:
        Sorted list of document file paths.
    """
    files: list[Path] = []
    glob_fn = directory.rglob if recursive else directory.glob
    for ext in sorted(SUPPORTED_EXTENSIONS):
        files.extend(glob_fn(f"*{ext}"))
    return sorted(set(files))


def _enrich_sync(text: str, doc: "Document") -> dict:
    """Attempt synchronous LLM enrichment. Returns metadata dict or empty."""

    try:
        from src.core.config import load_config
    except FileNotFoundError:
        return {}

    try:
        cfg = load_config()
    except (FileNotFoundError, toml.TomlDecodeError, pydantic.ValidationError):
        return {}

    if not cfg.enrichment.enabled:
        return {}

    async def _do_enrich():
        from src.core.llm.base import LLMConfig
        from src.ingestion.enricher import enrich_document

        llm_cfg = LLMConfig(
            provider=cfg.llm.provider,
            model=cfg.llm.model,
            base_url=cfg.llm.base_url,
            api_key=cfg.llm.api_key,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
            request_timeout=cfg.llm.request_timeout,
        )

        # Dynamically create the provider based on config
        provider = _create_llm_provider(llm_cfg)
        if provider is None:
            return {}

        try:
            return await enrich_document(
                text=text,
                provider=provider,
            )
        finally:
            await provider.close()

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # We're already in an async context — can't easily run async code
            return {}
        return loop.run_until_complete(_do_enrich())
    except RuntimeError:
        try:
            return asyncio.run(_do_enrich())
        except (RuntimeError, ConnectionError, TimeoutError):
            return {}
    except (ConnectionError, TimeoutError):
        return {}


def _create_llm_provider(cfg: "LLMConfig"):
    """Create an LLM provider from config using the registry.

    Supports all registered providers (ollama, flm, openai, etc.)
    via the centralized registry in src.core.llm.
    """
    try:
        from src.core.llm.registry import get_provider_by_name

        return get_provider_by_name(
            name=cfg.provider,
            model=cfg.model,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            request_timeout=cfg.request_timeout,
        )
    except (ValueError, ImportError, ConnectionError):
        return None


def _insert_document(
    db: "Database",
    doc: "Document",
    enrichment: dict,
) -> None:
    """Insert a Document record into the database.

    Uses Pydantic's field serializers to convert list fields to JSON strings
    for SQLite storage.
    """

    # Merge enrichment metadata into the document
    updates = {}
    for field_name in ("title", "authors", "year", "summary", "tags", "topics", "language"):
        if enrichment.get(field_name):
            updates[field_name] = enrichment[field_name]

    if enrichment.get("difficulty"):
        from src.core.models import Difficulty

        try:
            updates["difficulty"] = Difficulty(enrichment["difficulty"])
        except ValueError:
            pass

    if updates:
        doc = doc.model_copy(update=updates)

    # Serialize list fields via Pydantic's @field_serializer (returns JSON strings)
    with db.connection() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO documents
               (id, file_path, file_hash, file_size, mime_type,
                title, authors, year, summary, tags, topics,
                difficulty, language, page_count,
                extraction_quality, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                doc.id,
                doc.file_path,
                doc.file_hash,
                doc.file_size,
                doc.mime_type,
                doc.title,
                json.dumps(doc.authors, ensure_ascii=False),
                doc.year,
                doc.summary,
                json.dumps(doc.tags, ensure_ascii=False),
                json.dumps(doc.topics, ensure_ascii=False),
                doc.difficulty.value if doc.difficulty else None,
                doc.language,
                doc.page_count,
                doc.extraction_quality,
                doc.indexed_at,
                doc.updated_at,
            ),
        )
        conn.commit()
