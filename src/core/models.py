"""
Domain models for the Research Library application.

All models use Pydantic v2 with strict type checking, UUID primary keys,
and ISO-8601 datetime serialisation. JSON fields (``tags``, ``authors``,
``topics``, ``document_ids``) are stored as JSON strings in SQLite and
deserialised transparently via Pydantic validators.

Models defined here
-------------------
- :class:`Document`      – a single indexed file (PDF, EPUB, etc.)
- :class:`Chunk`         – a semantic text segment extracted from a document
- :class:`Quote`         – a highlighted or bookmarked passage
- :class:`Collection`    – a named group of documents (virtual shelf)
- :class:`ReadingStatus` – per-document reading progress
- :class:`SearchResult`  – a single search hit (used by hybrid search)
- :class:`ChatMessage`   – a message in a RAG conversation
- :class:`ConceptNode`   – a node in the concept graph
- :class:`ConceptEdge`   – an edge in the concept graph
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_uuid() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


def _utcnow() -> str:
    """Current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _parse_json_list(v: Any) -> list[str]:
    """Deserialise a JSON-encoded list or pass through a native list."""
    if isinstance(v, str):
        try:
            parsed = json.loads(v)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        return []
    if isinstance(v, list):
        return v
    return []


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Difficulty(str, Enum):
    """Assumed prerequisite knowledge level of a document."""

    INTRODUCTORY = "introductory"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class ReadingState(str, Enum):
    """Reading progress status for a document."""

    UNREAD = "unread"
    READING = "reading"
    READ = "read"


class QuoteType(str, Enum):
    """Type of a quoted passage."""

    PARAGRAPH = "paragraph"
    FIGURE = "figure"
    CODE = "code"
    THEOREM = "theorem"
    DEFINITION = "definition"


# ---------------------------------------------------------------------------
# Core domain models
# ---------------------------------------------------------------------------


class Document(BaseModel):
    """
    Represents a single indexed document in the research library.

    The ``id`` is a UUID4 string generated at indexing time. The ``file_hash``
    is a SHA-256 digest of the original file used for duplicate detection.
    """

    id: str = Field(default_factory=_new_uuid, description="Unique document identifier (UUID4).")
    file_path: str = Field(..., description="Absolute path to the original file on disk.")
    file_hash: str = Field(..., description="SHA-256 hash of the file content.")
    file_size: int = Field(default=0, ge=0, description="File size in bytes.")
    mime_type: str = Field(default="application/pdf", description="Inferred MIME type.")
    title: Optional[str] = Field(default=None, description="Extracted or fallback title.")
    authors: list[str] = Field(default_factory=list, description="List of author names.")
    year: Optional[int] = Field(default=None, description="Publication year, if detected.")
    summary: Optional[str] = Field(default=None, description="LLM-generated summary.")
    tags: list[str] = Field(default_factory=list, description="Keywords extracted by LLM.")
    topics: list[str] = Field(default_factory=list, description="Broad academic subjects.")
    difficulty: Optional[Difficulty] = Field(
        default=None, description="Assumed knowledge level."
    )
    language: str = Field(default="en", description="ISO 639-1 language code.")
    page_count: Optional[int] = Field(default=None, ge=0, description="Number of pages.")
    extraction_quality: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Quality score of text extraction [0..1]."
    )
    extraction_error: Optional[str] = Field(
        default=None, description="Error message if extraction failed."
    )
    indexed_at: str = Field(default_factory=_utcnow, description="ISO-8601 timestamp of first indexing.")
    updated_at: str = Field(default_factory=_utcnow, description="ISO-8601 timestamp of last update.")

    # --- JSON field handling for SQLite storage ---

    @field_validator("authors", "tags", "topics", mode="before")
    @classmethod
    def _ensure_list(cls, v: Any) -> list[str]:
        return _parse_json_list(v)

    @field_serializer("authors", "tags", "topics")
    @classmethod
    def _serialize_to_json(cls, v: list[str]) -> str:
        """Serialise list fields to JSON strings for SQLite storage."""
        return json.dumps(v, ensure_ascii=False)


class Chunk(BaseModel):
    """
    A semantic text segment extracted from a :class:`Document`.

    Chunks are the unit of retrieval for hybrid search (FTS + vector).
    """

    id: str = Field(default_factory=_new_uuid, description="Unique chunk identifier (UUID4).")
    document_id: str = Field(..., description="Parent document UUID.")
    content: str = Field(..., min_length=1, description="Chunk text content.")
    chunk_index: int = Field(..., ge=0, description="Position of this chunk within the document (0-based).")
    page_start: Optional[int] = Field(default=None, ge=0, description="Starting page number.")
    page_end: Optional[int] = Field(default=None, ge=0, description="Ending page number.")
    section_title: Optional[str] = Field(default=None, description="Detected section heading.")


class Quote(BaseModel):
    """
    A highlighted or bookmarked passage from a :class:`Document`.

    Quotes can be paragraphs, figures, code snippets, theorems, or definitions.
    """

    id: str = Field(default_factory=_new_uuid, description="Unique quote identifier (UUID4).")
    document_id: str = Field(..., description="Source document UUID.")
    content: str = Field(..., min_length=1, description="The quoted text.")
    page: Optional[int] = Field(default=None, ge=0, description="Page number of the quote.")
    quote_type: QuoteType = Field(
        default=QuoteType.PARAGRAPH, description="Type of the quoted content."
    )
    note: Optional[str] = Field(default=None, description="User annotation attached to the quote.")
    created_at: str = Field(default_factory=_utcnow, description="ISO-8601 creation timestamp.")


class Collection(BaseModel):
    """
    A named group of documents — a virtual shelf.

    Documents can belong to multiple collections.
    """

    id: str = Field(default_factory=_new_uuid, description="Unique collection identifier (UUID4).")
    name: str = Field(..., min_length=1, description="Human-readable collection name.")
    description: Optional[str] = Field(default=None, description="Collection description.")
    document_ids: list[str] = Field(
        default_factory=list, description="UUIDs of documents in this collection."
    )
    created_at: str = Field(default_factory=_utcnow, description="ISO-8601 creation timestamp.")
    updated_at: str = Field(default_factory=_utcnow, description="ISO-8601 last update timestamp.")

    @field_validator("document_ids", mode="before")
    @classmethod
    def _ensure_list(cls, v: Any) -> list[str]:
        return _parse_json_list(v)

    @field_serializer("document_ids")
    @classmethod
    def _serialize_to_json(cls, v: list[str]) -> str:
        return json.dumps(v, ensure_ascii=False)


class ReadingStatus(BaseModel):
    """
    Per-document reading progress tracker.
    """

    document_id: str = Field(..., description="UUID of the tracked document.")
    status: ReadingState = Field(
        default=ReadingState.UNREAD, description="Current reading state."
    )
    progress_percent: Optional[float] = Field(
        default=None, ge=0.0, le=100.0, description="Reading progress as percentage."
    )
    last_page: Optional[int] = Field(
        default=None, ge=0, description="Last page the user read."
    )
    updated_at: str = Field(default_factory=_utcnow, description="ISO-8601 last update timestamp.")


# ---------------------------------------------------------------------------
# Search / RAG models
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """
    A single search hit returned by hybrid search.

    Aggregates relevance information from FTS, vector search, or both.
    """

    chunk_id: str = Field(..., description="UUID of the matched chunk.")
    document_id: str = Field(..., description="UUID of the parent document.")
    content: str = Field(..., description="Matched text content / snippet.")
    score: float = Field(..., description="Combined relevance score (higher is better).")
    page: Optional[int] = Field(default=None, description="Page number of the match.")
    section_title: Optional[str] = Field(default=None, description="Section the match belongs to.")
    document_title: Optional[str] = Field(
        default=None, description="Title of the source document (joined at query time)."
    )
    file_path: Optional[str] = Field(
        default=None, description="Path to the source file (joined at query time)."
    )


class ChatMessage(BaseModel):
    """
    A message in a RAG conversation.

    Used for both user messages and assistant responses.
    """

    role: str = Field(..., pattern=r"^(user|assistant|system)$", description="Message role.")
    content: str = Field(..., min_length=1, description="Message text.")
    sources: Optional[list[str]] = Field(
        default=None,
        description="List of citation strings (e.g. 'Source: file.pdf, Page: 12').",
    )
    timestamp: str = Field(default_factory=_utcnow, description="ISO-8601 message timestamp.")


# ---------------------------------------------------------------------------
# Concept graph models
# ---------------------------------------------------------------------------


class ConceptNode(BaseModel):
    """
    A concept node in the knowledge graph.

    Concepts are extracted from documents via LLM or embedding clustering.
    """

    id: str = Field(default_factory=_new_uuid, description="Unique concept identifier.")
    name: str = Field(..., min_length=1, description="Concept name / label.")
    definition: Optional[str] = Field(default=None, description="One-sentence definition.")
    document_ids: list[str] = Field(
        default_factory=list, description="Documents where this concept appears."
    )
    frequency: int = Field(default=0, ge=0, description="Number of documents mentioning this concept.")


class ConceptEdge(BaseModel):
    """
    A relationship edge between two concepts or between a concept and a document.

    Edges are created when concepts co-occur in the same document.
    """

    source_id: str = Field(..., description="UUID of the source node.")
    target_id: str = Field(..., description="UUID of the target node.")
    weight: float = Field(
        default=1.0, ge=0.0, description="Edge weight (co-occurrence frequency or similarity)."
    )
    edge_type: str = Field(
        default="co_occurrence",
        description="Type of relationship: 'co_occurrence', 'related', etc.",
    )
