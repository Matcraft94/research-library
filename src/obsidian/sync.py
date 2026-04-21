"""Obsidian vault synchronisation engine.

Generates one Markdown note per :class:`~src.core.models.Document` in the
research library database and writes it into a configured Obsidian vault
folder.  Each note includes:

- **YAML frontmatter** with id, title, authors, year, tags, topics,
  difficulty, file_path, and reading status.
- **Summary** section (if the document has a generated summary).
- **Key Concepts** section rendered as ``[[wiki-links]]`` from tags and topics.
- **Quotes** section listing highlighted passages with page references.
- **Collections** section linking to collection MOC pages.

Incremental sync
----------------
Without ``--force``, only documents modified after the most recent note's
modification time are regenerated.  With ``--force``, every note is
regenerated from scratch.

Files are named using a sanitised version of the document title:

    ``<vault_path>/<note_folder>/<sanitised-title>.md``

A Map-of-Content (MOC) index page is also generated at:

    ``<vault_path>/<note_folder>/_Index.md``
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.core.config import Config, ObsidianConfig, load_config
from src.core.database import Database

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SyncResult:
    """Result of an Obsidian sync run."""

    synced: int = 0
    skipped: int = 0
    errors: int = 0
    notes_created: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _slugify(title: str) -> str:
    """Convert a title to a filesystem-safe slug.

    Replaces non-alphanumeric characters with hyphens, collapses
    consecutive hyphens, and strips leading/trailing hyphens.

    Parameters
    ----------
    title:
        The document title to slugify.

    Returns
    -------
    str
        A lowercase, hyphenated slug.
    """
    slug = re.sub(r"[^\w\s\-]", "", title.lower())
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug)
    slug = slug.strip("-")
    return slug or "untitled"


def _yaml_quote(value: Any) -> str:
    """Wrap a string in YAML double-quotes if it contains special characters.

    Parameters
    ----------
    value:
        The value to potentially quote.

    Returns
    -------
    str
        The value, possibly wrapped in double-quotes with internal
        double-quotes escaped.
    """
    s = str(value) if value is not None else ""
    if any(c in s for c in (":", "#", "{", "}", "[", "]", ",", "&", "*", "?", "|", "-", "<", ">", "=", "!", "%", "@", "`", '"')):
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def _build_frontmatter(
    doc_row: sqlite3.Row,
    reading_status: Optional[sqlite3.Row] = None,
) -> str:
    """Build YAML frontmatter block from a document row.

    Parameters
    ----------
    doc_row:
        A database row from the ``documents`` table.
    reading_status:
        An optional row from ``reading_status`` for this document.

    Returns
    -------
    str
        YAML frontmatter string enclosed in ``---`` delimiters.
    """
    def _parse_json_list(val: Any) -> list[str]:
        if val is None:
            return []
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, list):
                    return parsed
            except (json.JSONDecodeError, TypeError):
                pass
            return []
        if isinstance(val, list):
            return val
        return []

    doc_id = doc_row["id"] or ""
    title = doc_row["title"] or "Untitled"
    authors = _parse_json_list(doc_row["authors"])
    year = doc_row["year"]
    tags = _parse_json_list(doc_row["tags"])
    topics = _parse_json_list(doc_row["topics"])
    difficulty = doc_row["difficulty"]
    file_path = doc_row["file_path"] or ""
    status = "unread"
    if reading_status:
        status = reading_status["status"] or "unread"

    lines = ["---"]
    lines.append(f"id: {doc_id}")
    lines.append(f"title: {_yaml_quote(title)}")

    if authors:
        lines.append("authors:")
        for author in authors:
            lines.append(f"  - {_yaml_quote(author)}")
    else:
        lines.append("authors: []")

    if year is not None:
        lines.append(f"year: {year}")

    if tags:
        lines.append("tags:")
        for tag in tags:
            lines.append(f"  - {_yaml_quote(tag)}")
    else:
        lines.append("tags: []")

    if topics:
        lines.append("topics:")
        for topic in topics:
            lines.append(f"  - {_yaml_quote(topic)}")
    else:
        lines.append("topics: []")

    if difficulty:
        lines.append(f"difficulty: {difficulty}")

    lines.append(f"file_path: {_yaml_quote(file_path)}")
    lines.append(f"status: {status}")
    lines.append("---")

    return "\n".join(lines)


def _build_concepts_section(tags: list[str], topics: list[str]) -> str:
    """Build the Key Concepts section with ``[[wiki-links]]``.

    Parameters
    ----------
    tags:
        Document tags from the database.
    topics:
        Document topics from the database.

    Returns
    -------
    str
        Markdown section with wiki-linked concepts.
    """
    concepts = []
    seen: set[str] = set()

    for item in topics + tags:
        normalised = item.strip()
        if normalised and normalised.lower() not in seen:
            seen.add(normalised.lower())
            concepts.append(normalised)

    if not concepts:
        return ""

    lines = ["## Key Concepts", ""]
    links = " ".join(f"[[{c}]]" for c in concepts)
    lines.append(links)
    lines.append("")
    return "\n".join(lines)


def _build_quotes_section(quotes: list[sqlite3.Row]) -> str:
    """Build the Quotes section from highlighted passages.

    Parameters
    ----------
    quotes:
        List of quote rows from the ``quotes`` table.

    Returns
    -------
    str
        Markdown section with formatted blockquotes.
    """
    if not quotes:
        return ""

    lines = ["## Quotes", ""]

    for q in quotes:
        content = q["content"] or ""
        page = q["page"]
        note = q["note"]
        quote_type = q["quote_type"] or "paragraph"

        # Blockquote for the content
        quoted_lines = content.split("\n")
        for ql in quoted_lines:
            lines.append(f"> {ql}")
        lines.append("")

        # Attribution line
        parts: list[str] = []
        if page is not None:
            parts.append(f"p. {page}")
        if quote_type and quote_type != "paragraph":
            parts.append(f"type: {quote_type}")
        if parts:
            lines.append(f"> *{', '.join(parts)}*")
            lines.append("")

        # User annotation
        if note:
            lines.append(f"> **Note:** {note}")
            lines.append("")

    return "\n".join(lines)


def _build_collections_section(
    collections: list[sqlite3.Row],
) -> str:
    """Build the Collections section linking to collection pages.

    Parameters
    ----------
    collections:
        List of collection rows that contain this document.

    Returns
    -------
    str
        Markdown section with collection links.
    """
    if not collections:
        return ""

    lines = ["## Collections", ""]

    for coll in collections:
        name = coll["name"] or "Unnamed"
        description = coll["description"]
        link = f"[[{_slugify(name)}|{name}]]"
        if description:
            lines.append(f"- {link} — {description}")
        else:
            lines.append(f"- {link}")

    lines.append("")
    return "\n".join(lines)


def _build_note_content(
    doc_row: sqlite3.Row,
    quotes: list[sqlite3.Row],
    collections: list[sqlite3.Row],
    reading_status: Optional[sqlite3.Row] = None,
) -> str:
    """Assemble the full Markdown note for a document.

    Parameters
    ----------
    doc_row:
        Database row from the ``documents`` table.
    quotes:
        List of quote rows associated with this document.
    collections:
        List of collection rows containing this document.
    reading_status:
        Optional reading status row for this document.

    Returns
    -------
    str
        Complete Markdown note with frontmatter and content sections.
    """
    parts: list[str] = []

    # Frontmatter
    parts.append(_build_frontmatter(doc_row, reading_status))
    parts.append("")

    # Title heading
    title = doc_row["title"] or "Untitled"
    parts.append(f"# {title}")
    parts.append("")

    # Summary
    summary = doc_row["summary"]
    if summary:
        parts.append("## Summary")
        parts.append("")
        parts.append(summary.strip())
        parts.append("")

    # Key Concepts
    def _parse(val: Any) -> list[str]:
        if isinstance(val, str):
            try:
                p = json.loads(val)
                return p if isinstance(p, list) else []
            except (json.JSONDecodeError, TypeError):
                return []
        if isinstance(val, list):
            return val
        return []

    tags = _parse(doc_row["tags"])
    topics = _parse(doc_row["topics"])
    concepts_section = _build_concepts_section(tags, topics)
    if concepts_section:
        parts.append(concepts_section)

    # Quotes
    quotes_section = _build_quotes_section(quotes)
    if quotes_section:
        parts.append(quotes_section)

    # Collections
    collections_section = _build_collections_section(collections)
    if collections_section:
        parts.append(collections_section)

    # Footer
    parts.append("---")
    parts.append("")
    parts.append("*Auto-generated by Research Library Obsidian Sync*")
    parts.append("")

    return "\n".join(parts)


def _build_moc_index(
    notes: list[dict[str, Any]],
) -> str:
    """Build a Map-of-Content (MOC) index page.

    Parameters
    ----------
    notes:
        List of dicts with ``title`` and ``slug`` keys for each note.

    Returns
    -------
    str
        Markdown content for the ``_Index.md`` MOC page.
    """
    lines = [
        "---",
        "title: Library Index",
        "type: moc",
        "---",
        "",
        "# 📚 Library Index",
        "",
    ]

    if not notes:
        lines.append("*No documents synced yet.*")
        lines.append("")
    else:
        lines.append(f"*{len(notes)} documents in your library.*")
        lines.append("")

        # Group by first letter for organisation
        current_letter: str = ""
        sorted_notes = sorted(notes, key=lambda n: n["title"].lower())

        for note in sorted_notes:
            title = note["title"]
            first = title[0].upper() if title else "#"
            if first != current_letter:
                current_letter = first
                lines.append(f"## {current_letter}")
                lines.append("")

            lines.append(f"- [[{note['slug']}|{title}]]")

        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*Auto-generated by Research Library Obsidian Sync*")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core sync logic
# ---------------------------------------------------------------------------


def _get_note_path(vault_dir: Path, title: str) -> Path:
    """Compute the output path for a note.

    Parameters
    ----------
    vault_dir:
        The full path to ``<vault_path>/<note_folder>``.
    title:
        The document title used to derive the filename slug.

    Returns
    -------
    Path
        Absolute path where the note should be written.
    """
    slug = _slugify(title)
    return vault_dir / f"{slug}.md"


def _get_collections_for_document(
    db: Database, document_id: str
) -> list[sqlite3.Row]:
    """Find all collections containing a given document.

    Parameters
    ----------
    db:
        Active database connection.
    document_id:
        UUID of the target document.

    Returns
    -------
    list[sqlite3.Row]
        Collection rows that include this document.
    """
    rows = db.fetchall("SELECT id, name, description, document_ids FROM collections")
    result: list[sqlite3.Row] = []
    for row in rows:
        doc_ids_json = row["document_ids"]
        if doc_ids_json:
            try:
                doc_ids = json.loads(doc_ids_json)
                if isinstance(doc_ids, list) and document_id in doc_ids:
                    result.append(row)
            except (json.JSONDecodeError, TypeError):
                pass
    return result


def sync_to_obsidian(
    db: Optional[Database] = None,
    config: Optional[Config] = None,
    force: bool = False,
) -> SyncResult:
    """Synchronise documents from the research library to an Obsidian vault.

    For each document in the database, generates a Markdown note with YAML
    frontmatter and content sections.  Only notes for documents modified
    after the last sync are regenerated unless ``force=True``.

    Parameters
    ----------
    db:
        Active database connection.  If ``None``, one is created from config.
    config:
        Application configuration.  If ``None``, loaded from ``config.toml``.
    force:
        If ``True``, regenerate all notes regardless of modification time.

    Returns
    -------
    SyncResult
        Statistics about the sync run (synced, skipped, errors).

    Examples
    --------
    ::

        result = sync_to_obsidian(force=False)
        print(f"Synced {result.synced}, skipped {result.skipped}")
    """
    own_db = False

    if config is None:
        try:
            config = load_config()
        except FileNotFoundError:
            logger.warning("config.toml not found; using defaults.")
            config = Config()

    if db is None:
        db = Database(config.database.path)
        db.initialize()
        own_db = True

    result = SyncResult()

    try:
        vault_dir = config.vault_path / config.obsidian.note_folder
        vault_dir.mkdir(parents=True, exist_ok=True)

        # Read all documents
        documents = db.fetchall(
            "SELECT id, file_path, file_hash, file_size, mime_type, "
            "title, authors, year, summary, tags, topics, difficulty, "
            "language, page_count, extraction_quality, indexed_at, updated_at "
            "FROM documents ORDER BY title"
        )

        if not documents:
            logger.info("No documents found in database.")
            return result

        notes_for_moc: list[dict[str, Any]] = []

        for doc in documents:
            doc_id = doc["id"]
            title = doc["title"] or "Untitled"
            note_path = _get_note_path(vault_dir, title)

            try:
                # Incremental: skip if note exists and is newer than doc update
                if not force and note_path.exists():
                    note_mtime = datetime.fromtimestamp(
                        note_path.stat().st_mtime, tz=timezone.utc
                    )
                    doc_updated = doc["updated_at"]
                    if doc_updated:
                        try:
                            doc_updated_dt = datetime.fromisoformat(doc_updated)
                            if doc_updated_dt.tzinfo is None:
                                doc_updated_dt = doc_updated_dt.replace(
                                    tzinfo=timezone.utc
                                )
                            if note_mtime >= doc_updated_dt:
                                result.skipped += 1
                                notes_for_moc.append(
                                    {"title": title, "slug": _slugify(title)}
                                )
                                continue
                        except (ValueError, TypeError):
                            pass  # Fall through to regenerate

                # Fetch related data
                quotes = db.fetchall(
                    "SELECT id, content, page, quote_type, note "
                    "FROM quotes WHERE document_id = ? ORDER BY page, created_at",
                    (doc_id,),
                )
                collections = _get_collections_for_document(db, doc_id)
                reading_status = db.fetchone(
                    "SELECT status, progress_percent, last_page, updated_at "
                    "FROM reading_status WHERE document_id = ?",
                    (doc_id,),
                )

                # Generate note content
                content = _build_note_content(
                    doc_row=doc,
                    quotes=quotes,
                    collections=collections,
                    reading_status=reading_status,
                )

                # Write note
                note_path.write_text(content, encoding="utf-8")
                result.synced += 1
                result.notes_created.append(str(note_path))
                notes_for_moc.append({"title": title, "slug": _slugify(title)})

                logger.debug("Synced note: %s", note_path.name)

            except Exception as exc:
                result.errors += 1
                logger.error("Error syncing '%s': %s", title, exc)

        # Generate MOC index
        try:
            moc_path = vault_dir / "_Index.md"
            moc_content = _build_moc_index(notes_for_moc)
            moc_path.write_text(moc_content, encoding="utf-8")
            logger.info("Generated MOC index: %s", moc_path)
        except Exception as exc:
            result.errors += 1
            logger.error("Error generating MOC index: %s", exc)

        logger.info(
            "Sync complete: %d synced, %d skipped, %d errors",
            result.synced,
            result.skipped,
            result.errors,
        )

    finally:
        if own_db:
            db.close()

    return result
