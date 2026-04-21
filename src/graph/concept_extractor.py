"""Concept extraction via LLM for the knowledge graph.

Extracts key concepts and their relationships from documents using
an LLM provider, then persists them to the database as concept nodes
and edges.

Usage::

    from src.graph.concept_extractor import ConceptExtractor
    from src.core.llm.registry import get_provider

    extractor = ConceptExtractor(db=database, llm_provider=provider)
    concepts = await extractor.extract_from_document("doc-uuid")
    related = extractor.find_related_concepts("Neural Networks")
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from src.core.database import Database
from src.core.llm.base import BaseLLMProvider, LLMError
from src.core.models import ConceptEdge, ConceptNode
from src.core.prompts import CONCEPT_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema DDL for concept tables
# ---------------------------------------------------------------------------

_CONCEPT_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS concepts (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    definition  TEXT,
    frequency   INTEGER DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS concept_document_map (
    concept_id  TEXT NOT NULL,
    document_id TEXT NOT NULL,
    PRIMARY KEY (concept_id, document_id),
    FOREIGN KEY (concept_id) REFERENCES concepts(id) ON DELETE CASCADE,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS concept_edges (
    source_id   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    weight      REAL DEFAULT 1.0,
    edge_type   TEXT DEFAULT 'co_occurrence',
    PRIMARY KEY (source_id, target_id),
    FOREIGN KEY (source_id) REFERENCES concepts(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES concepts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts(name);
CREATE INDEX IF NOT EXISTS idx_cdm_document ON concept_document_map(document_id);
CREATE INDEX IF NOT EXISTS idx_cdm_concept ON concept_document_map(concept_id);
CREATE INDEX IF NOT EXISTS idx_edges_source ON concept_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON concept_edges(target_id);
"""


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# Use centralized prompt from src.core.prompts
_CONCEPT_EXTRACTION_SYSTEM_PROMPT = CONCEPT_EXTRACTION_PROMPT


# ---------------------------------------------------------------------------
# Response parsing helpers
# ---------------------------------------------------------------------------


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences around JSON if present."""
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_concept_response(raw: str) -> list[dict[str, str]]:
    """Parse the LLM response into a list of concept dicts.

    Handles:
    - Markdown code fences
    - Missing 'concepts' key
    - Entries without 'name' field
    - Empty names

    Returns:
        List of dicts with 'name' and optionally 'definition' keys.
    """
    cleaned = _strip_json_fences(raw)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Failed to parse concept extraction JSON: %s", raw[:300])
        return []

    if not isinstance(data, dict) or "concepts" not in data:
        logger.warning("Concept response missing 'concepts' key")
        return []

    raw_concepts = data["concepts"]
    if not isinstance(raw_concepts, list):
        return []

    result: list[dict[str, str]] = []
    for entry in raw_concepts:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        definition = entry.get("definition")
        result.append({
            "name": name,
            "definition": str(definition).strip() if definition else None,
        })

    return result


def _normalize_concept_name(name: str) -> str:
    """Normalize a concept name for deduplication.

    - Lowercase
    - Remove trailing punctuation
    - Normalize whitespace
    """
    name = name.lower().strip()
    # Remove trailing punctuation
    name = name.rstrip(".,;:!?")
    # Normalize whitespace
    name = " ".join(name.split())
    return name


def _deduplicate_concepts(
    concepts: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Deduplicate concepts by normalized name.

    Keeps the first occurrence (usually the best-formatted one from the LLM)
    and skips subsequent duplicates.

    Parameters
    ----------
    concepts:
        List of concept dicts with 'name' and 'definition' keys.

    Returns
    -------
    list[dict[str, str]]
        Deduplicated concepts.
    """
    seen: set[str] = set()
    result: list[dict[str, str]] = []

    for concept in concepts:
        name = concept.get("name", "").strip()
        if not name:
            continue

        normalized = _normalize_concept_name(name)
        if normalized in seen:
            logger.debug("Deduplicated concept: %r (normalized: %r)", name, normalized)
            continue

        seen.add(normalized)
        result.append(concept)

    return result


# ---------------------------------------------------------------------------
# ConceptExtractor
# ---------------------------------------------------------------------------


class ConceptExtractor:
    """Extracts key concepts from documents using an LLM and persists to DB.

    Parameters
    ----------
    db:
        Database instance (must be initialized).
    llm_provider:
        LLM provider for text generation.
    default_max_concepts:
        Default number of concepts to extract per text.
    ensure_schema:
        If True, create concept tables on initialization.
    """

    def __init__(
        self,
        db: Database,
        llm_provider: BaseLLMProvider,
        default_max_concepts: int = 10,
        ensure_schema: bool = True,
    ) -> None:
        self._db = db
        self._llm = llm_provider
        self._default_max_concepts = default_max_concepts

        if ensure_schema:
            self._ensure_schema()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _ensure_schema(self) -> None:
        """Create concept tables if they don't exist."""
        conn = self._db.connect()
        conn.executescript(_CONCEPT_SCHEMA_DDL)
        conn.commit()
        logger.debug("Concept schema ensured.")

    # ------------------------------------------------------------------
    # Core extraction
    # ------------------------------------------------------------------

    async def extract_from_text(
        self,
        text: str,
        *,
        max_concepts: int | None = None,
    ) -> list[ConceptNode]:
        """Extract key concepts from raw text using the LLM.

        Args:
            text: The text to analyze.
            max_concepts: Maximum number of concepts to extract.

        Returns:
            List of ConceptNode instances (not yet persisted).
        """
        if not text or not text.strip():
            return []

        count = max_concepts or self._default_max_concepts
        prompt = _CONCEPT_EXTRACTION_SYSTEM_PROMPT.format(
            count=count,
            text=text[:12000],  # Truncate for token limits
        )

        try:
            raw_response = await self._llm.generate(
                prompt=prompt,
                system=None,
                temperature=0.1,
            )
        except LLMError as exc:
            logger.error("LLM concept extraction failed: %s", exc)
            return []

        raw_concepts = _parse_concept_response(raw_response)

        # Deduplicate by normalized name
        raw_concepts = _deduplicate_concepts(raw_concepts)

        # Truncate to max_concepts
        raw_concepts = raw_concepts[:count]

        return [
            ConceptNode(
                name=c["name"],
                definition=c.get("definition"),
            )
            for c in raw_concepts
        ]

    async def extract_from_document(
        self,
        document_id: str,
        *,
        max_concepts: int | None = None,
    ) -> list[ConceptNode]:
        """Extract concepts from a document stored in the database.

        Gathers text from chunks (or summary if no chunks), extracts
        concepts via LLM, and persists them to the database.

        Args:
            document_id: UUID of the document.
            max_concepts: Maximum number of concepts to extract.

        Returns:
            List of persisted ConceptNode instances.
        """
        # 1. Fetch document
        doc_row = self._db.fetchone(
            "SELECT id, title, summary FROM documents WHERE id = ?",
            (document_id,),
        )
        if doc_row is None:
            logger.warning("Document not found: %s", document_id)
            return []

        # 2. Gather text: prefer chunks, fallback to summary
        text = self._gather_document_text(document_id, doc_row["summary"])
        if not text.strip():
            logger.warning("No text available for document: %s", document_id)
            return []

        # 3. Extract via LLM
        concepts = await self.extract_from_text(text, max_concepts=max_concepts)
        if not concepts:
            return []

        # 4. Persist to database
        persisted = self._persist_concepts(concepts, document_id)

        # 5. Create co-occurrence edges
        if len(persisted) > 1:
            self._create_co_occurrence_edges(persisted)

        return persisted

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_concepts_for_document(self, document_id: str) -> list[ConceptNode]:
        """Retrieve all concepts associated with a document.

        Args:
            document_id: UUID of the document.

        Returns:
            List of ConceptNode instances linked to the document.
        """
        rows = self._db.fetchall(
            """SELECT c.id, c.name, c.definition, c.frequency
               FROM concepts c
               INNER JOIN concept_document_map cdm ON c.id = cdm.concept_id
               WHERE cdm.document_id = ?
               ORDER BY c.name""",
            (document_id,),
        )

        return [
            ConceptNode(
                id=row["id"],
                name=row["name"],
                definition=row["definition"],
                frequency=row["frequency"],
            )
            for row in rows
        ]

    def find_related_concepts(self, concept_name: str) -> list[ConceptNode]:
        """Find concepts related to a given concept via edges.

        Looks up the concept by name, then traverses all edges
        (both directions) to find connected concepts, ordered
        by edge weight (descending).

        Args:
            concept_name: Name of the concept to search from.

        Returns:
            List of related ConceptNode instances, ordered by relevance.
        """
        # Find the concept by name
        concept = self._db.fetchone(
            "SELECT id FROM concepts WHERE name = ?",
            (concept_name,),
        )
        if concept is None:
            return []

        concept_id = concept["id"]

        # Find all related concepts via edges (both directions)
        rows = self._db.fetchall(
            """SELECT c.id, c.name, c.definition, c.frequency,
                      MAX(e.weight) as max_weight
               FROM concepts c
               INNER JOIN concept_edges e ON (
                   (e.source_id = ? AND e.target_id = c.id)
                   OR
                   (e.target_id = ? AND e.source_id = c.id)
               )
               WHERE c.id != ?
               GROUP BY c.id
               ORDER BY max_weight DESC""",
            (concept_id, concept_id, concept_id),
        )

        return [
            ConceptNode(
                id=row["id"],
                name=row["name"],
                definition=row["definition"],
                frequency=row["frequency"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _gather_document_text(
        self, document_id: str, summary: str | None
    ) -> str:
        """Gather text from document chunks, falling back to summary."""
        chunks = self._db.fetchall(
            "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,),
        )

        if chunks:
            return "\n\n".join(row["content"] for row in chunks)

        # Fallback to summary
        if summary:
            return summary

        return ""

    def _persist_concepts(
        self, concepts: list[ConceptNode], document_id: str
    ) -> list[ConceptNode]:
        """Persist extracted concepts to the database.

        Handles:
        - Deduplication by normalized name (case-insensitive)
        - Frequency increment for existing concepts
        - Concept-document mapping

        Returns:
            List of persisted ConceptNode instances with IDs.
        """
        persisted: list[ConceptNode] = []

        with self._db.connection() as conn:
            for concept in concepts:
                # Check if concept already exists by normalized name
                normalized = _normalize_concept_name(concept.name)
                existing = conn.execute(
                    "SELECT id, name, frequency FROM concepts WHERE LOWER(name) = ?",
                    (normalized,),
                ).fetchone()

                if existing:
                    # Update existing concept
                    concept_id = existing["id"]
                    new_freq = existing["frequency"] + 1

                    # Update definition if provided and current is empty
                    if concept.definition:
                        conn.execute(
                            "UPDATE concepts SET frequency = ?, definition = COALESCE(definition, ?) WHERE id = ?",
                            (new_freq, concept.definition, concept_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE concepts SET frequency = ? WHERE id = ?",
                            (new_freq, concept_id),
                        )

                    persisted.append(ConceptNode(
                        id=concept_id,
                        name=concept.name,
                        definition=concept.definition,
                        frequency=new_freq,
                    ))
                else:
                    # Insert new concept
                    concept_id = concept.id or str(uuid.uuid4())
                    conn.execute(
                        "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
                        (concept_id, concept.name, concept.definition, 1),
                    )

                    persisted.append(ConceptNode(
                        id=concept_id,
                        name=concept.name,
                        definition=concept.definition,
                        frequency=1,
                    ))

                # Create concept-document mapping (ignore if exists)
                conn.execute(
                    "INSERT OR IGNORE INTO concept_document_map (concept_id, document_id) VALUES (?, ?)",
                    (concept_id, document_id),
                )

            conn.commit()

        return persisted

    def _create_co_occurrence_edges(
        self, concepts: list[ConceptNode]
    ) -> None:
        """Create co-occurrence edges between all concept pairs.

        For N concepts, creates C(N,2) edges. If an edge already
        exists, increments its weight.
        """
        with self._db.connection() as conn:
            for i in range(len(concepts)):
                for j in range(i + 1, len(concepts)):
                    source_id = concepts[i].id
                    target_id = concepts[j].id

                    # Ensure consistent ordering (alphabetical by ID)
                    if source_id > target_id:
                        source_id, target_id = target_id, source_id

                    # Upsert edge
                    conn.execute(
                        """INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                           VALUES (?, ?, 1.0, 'co_occurrence')
                           ON CONFLICT(source_id, target_id) DO UPDATE SET
                               weight = weight + 1.0""",
                        (source_id, target_id),
                    )

            conn.commit()

        logger.debug(
            "Created/updated %d co-occurrence edges.",
            len(concepts) * (len(concepts) - 1) // 2,
        )
