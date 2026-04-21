"""Zotero-compatible export for the Research Library application.

Exports documents from the SQLite database into formats that can be
imported directly into Zotero:

- **CSV**: Zotero's "Import from CSV" expects specific column names.
  The output is UTF-8 with BOM for Excel compatibility.

- **CSL-JSON**: The Citation Style Language JSON schema is the native
  interchange format for Zotero and other reference managers.

Usage::

    from src.export.zotero_exporter import export_to_csv, export_to_csl_json

    export_to_csv("./data/library.db", "export.csv")
    export_to_csl_json("./data/library.db", "export.json")

    # Filter by collection
    export_to_csv("./data/library.db", "export.csv", collection_id="col-123")

Database schema
---------------
The ``documents`` table has the following relevant columns:

- ``id``, ``title``, ``authors`` (JSON list of strings),
  ``tags`` (JSON list of strings), ``file_path``, ``file_hash``,
  ``page_count``, ``language``, ``summary``, ``year``, ``indexed_at``
"""

from __future__ import annotations

import csv
import json
import logging
import pathlib
from typing import Any, Optional, Sequence

from src.core.database import Database

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Zotero CSV column mapping
# ---------------------------------------------------------------------------
# Zotero's CSV import recognises a fixed set of headers.  We map our
# document fields to the subset we can populate.

ZOTERO_CSV_HEADERS: list[str] = [
    "Item Type",
    "Title",
    "Author",
    "Abstract Note",
    "Date Added",
    "Language",
    "Num Pages",
    "Tags",
    "File Attachments",
    "Url",
    "DOI",
]


# ---------------------------------------------------------------------------
# CSL-JSON type mapping
# ---------------------------------------------------------------------------

def _csl_type(doc: dict[str, Any]) -> str:
    """Infer the CSL item type from document metadata.

    Returns ``"article"`` by default, which is the safest fallback for
    academic papers.
    """
    mime = doc.get("mime_type", "") or ""
    if "pdf" in mime.lower():
        return "article"
    return "article"


def _parse_authors(authors_json: str) -> list[dict[str, str]]:
    """Parse the ``authors`` JSON string into CSL creator objects.

    The database stores authors as a JSON list of strings, e.g.
    ``["Smith, John", "Doe, Jane"]`` or ``["John Smith", "Jane Doe"]``.

    Returns a list of CSL creator dicts with ``family`` and ``given``
    keys.
    """
    try:
        raw_authors: list[str] = json.loads(authors_json)
    except (json.JSONDecodeError, TypeError):
        return []

    creators: list[dict[str, str]] = []
    for author in raw_authors:
        author = author.strip()
        if not author:
            continue
        if "," in author:
            parts = author.split(",", 1)
            creators.append({"family": parts[0].strip(), "given": parts[1].strip()})
        else:
            parts = author.rsplit(None, 1)
            if len(parts) == 2:
                creators.append({"family": parts[-1], "given": parts[0]})
            else:
                creators.append({"family": author, "given": ""})
    return creators


def _authors_to_csv(authors_json: str) -> str:
    """Format authors as ``"Last, First; Last, First"`` for Zotero CSV."""
    try:
        raw_authors: list[str] = json.loads(authors_json)
    except (json.JSONDecodeError, TypeError):
        return ""

    formatted: list[str] = []
    for author in raw_authors:
        author = author.strip()
        if not author:
            continue
        if "," not in author:
            parts = author.rsplit(None, 1)
            if len(parts) == 2:
                author = f"{parts[-1]}, {parts[0]}"
        formatted.append(author)
    return "; ".join(formatted)


def _tags_to_csv(tags_json: str) -> str:
    """Format tags as ``"tag1; tag2; tag3"`` for Zotero CSV."""
    try:
        tags: list[str] = json.loads(tags_json)
    except (json.JSONDecodeError, TypeError):
        return ""
    return "; ".join(t.strip() for t in tags if t and t.strip())


# ---------------------------------------------------------------------------
# Database query
# ---------------------------------------------------------------------------


def get_exportable_documents(
    db: Database,
    collection_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Fetch documents from the database, optionally filtered by collection.

    Parameters
    ----------
    db:
        An initialised :class:`~src.core.database.Database` instance.
    collection_id:
        If provided, only return documents belonging to this collection.
        The function looks up the collection's ``document_ids`` list and
        filters accordingly.

    Returns
    -------
    list[dict[str, Any]]
        A list of row dicts (via ``sqlite3.Row`` conversion) representing
        matching documents.
    """
    if collection_id is not None:
        # Look up the collection to get its document_ids list
        row = db.fetchone(
            "SELECT document_ids FROM collections WHERE id = ?",
            (collection_id,),
        )
        if row is None:
            logger.warning("Collection %s not found; returning empty.", collection_id)
            return []
        try:
            doc_ids: list[str] = json.loads(row["document_ids"])
        except (json.JSONDecodeError, TypeError):
            return []
        if not doc_ids:
            return []
        rows = db.batch_select_in(
            "SELECT * FROM documents WHERE id IN ({})",
            doc_ids,
        )
        return [dict(r) for r in rows]

    # No collection filter — export everything
    rows = db.fetchall("SELECT * FROM documents ORDER BY title")
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------


def export_to_csv(
    db_path: str | pathlib.Path,
    output_path: str | pathlib.Path,
    collection_id: Optional[str] = None,
) -> int:
    """Export documents to a Zotero-compatible CSV file.

    The output is encoded as **UTF-8 with BOM** so that Microsoft Excel
    displays Unicode characters correctly.

    Parameters
    ----------
    db_path:
        Path to the SQLite database.
    output_path:
        Destination path for the CSV file.
    collection_id:
        Optional collection ID to filter documents.

    Returns
    -------
    int
        Number of documents exported.
    """
    db_path = pathlib.Path(db_path)
    output_path = pathlib.Path(output_path)

    db = Database(db_path)
    try:
        documents = get_exportable_documents(db, collection_id=collection_id)
    finally:
        db.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # UTF-8 with BOM for Excel
    with open(output_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=ZOTERO_CSV_HEADERS, extrasaction="ignore")
        writer.writeheader()

        for doc in documents:
            row = {
                "Item Type": "journalArticle",
                "Title": doc.get("title", ""),
                "Author": _authors_to_csv(doc.get("authors", "[]")),
                "Abstract Note": doc.get("summary", "") or "",
                "Date Added": doc.get("indexed_at", ""),
                "Language": doc.get("language", "") or "",
                "Num Pages": str(doc.get("page_count", "") or ""),
                "Tags": _tags_to_csv(doc.get("tags", "[]")),
                "File Attachments": doc.get("file_path", ""),
                "Url": "",
                "DOI": "",
            }
            writer.writerow(row)

    logger.info("Exported %d documents to %s", len(documents), output_path)
    return len(documents)


# ---------------------------------------------------------------------------
# CSL-JSON export
# ---------------------------------------------------------------------------


def _doc_to_csl_item(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert a single document row to a CSL-JSON item.

    Follows the CSL-JSON schema (``https://github.com/citation-style-language/schema``).
    """
    authors_json = doc.get("authors", "[]")
    creators = _parse_authors(authors_json)

    csl_creator = [
        {"creatorType": "author", **c} for c in creators
    ]

    year = doc.get("year")
    issued: dict[str, Any] = {}
    if year is not None:
        issued = {
            "date-parts": [[int(year)]],
        }

    # Parse tags
    try:
        tags_list: list[str] = json.loads(doc.get("tags", "[]"))
    except (json.JSONDecodeError, TypeError):
        tags_list = []

    item: dict[str, Any] = {
        "type": _csl_type(doc),
        "id": doc.get("id", ""),
        "title": doc.get("title", ""),
        "author": csl_creator,
        "abstract": doc.get("summary", "") or "",
        "language": doc.get("language", "") or "",
        "number-of-pages": str(doc.get("page_count", "")) if doc.get("page_count") else None,
        "keyword": "; ".join(tags_list),
        "note": "",
        "PDF-attachment": doc.get("file_path", ""),
    }

    if issued:
        item["issued"] = issued

    if doc.get("indexed_at"):
        item["date-accessed"] = doc["indexed_at"]

    # Remove keys with empty / None values
    item = {k: v for k, v in item.items() if v is not None and v != ""}

    return item


def export_to_csl_json(
    db_path: str | pathlib.Path,
    output_path: str | pathlib.Path,
    collection_id: Optional[str] = None,
) -> int:
    """Export documents to CSL-JSON format.

    Produces a JSON array of CSL-JSON items compatible with Zotero's
    "Import from CSL JSON" feature.

    Parameters
    ----------
    db_path:
        Path to the SQLite database.
    output_path:
        Destination path for the JSON file.
    collection_id:
        Optional collection ID to filter documents.

    Returns
    -------
    int
        Number of documents exported.
    """
    db_path = pathlib.Path(db_path)
    output_path = pathlib.Path(output_path)

    db = Database(db_path)
    try:
        documents = get_exportable_documents(db, collection_id=collection_id)
    finally:
        db.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    csl_items: list[dict[str, Any]] = [_doc_to_csl_item(doc) for doc in documents]

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(csl_items, fh, indent=2, ensure_ascii=False)

    logger.info("Exported %d documents to %s", len(documents), output_path)
    return len(documents)
