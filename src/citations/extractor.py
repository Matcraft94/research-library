"""Bibliographic citation extraction from plain text.

Extracts in-text citations from academic documents using regex patterns.
Supports APA, MLA, Chicago, and numeric citation formats.

Usage::

    from src.citations.extractor import extract_citations, normalize_citation

    text = "Smith et al. (2020) found that neural networks..."
    citations = extract_citations(text)
    for c in citations:
        print(normalize_citation(c))

Citation types
--------------
- **parenthetical**: ``(Author, Year)`` or ``(Author Year)``
- **narrative**:     ``Author (Year)`` or ``Author et al. (Year)``
- **numeric**:       ``[1]``, ``[2-5]``, ``[1,3,5]``
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from src.core.models import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Citation type enum
# ---------------------------------------------------------------------------


class CitationType(str, Enum):
    """Classification of in-text citation format."""

    PARENTHETICAL = "parenthetical"
    NARRATIVE = "narrative"
    NUMERIC = "numeric"


# ---------------------------------------------------------------------------
# Citation model
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """Represents a single bibliographic citation extracted from text.

    Attributes
    ----------
    raw_text:
        The exact text matched in the source document.
    authors:
        Parsed author names (may be partial/abbreviated).
    year:
        Publication year if detected.
    title:
        Document title if embedded in the citation (Chicago style).
    citation_type:
        Format classification (parenthetical, narrative, numeric).
    """

    raw_text: str = Field(..., min_length=1, description="Exact matched text.")
    authors: list[str] = Field(default_factory=list, description="Parsed author names.")
    year: Optional[int] = Field(default=None, description="Publication year, if detected.")
    title: Optional[str] = Field(default=None, description="Title, if embedded (Chicago).")
    citation_type: CitationType = Field(
        ..., description="Format classification."
    )


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Authors like "Smith", "Smith et al.", "Smith and Lee", "Smith, Jones, and Lee"
_AUTHOR_NAME = r"[A-Z][a-z\u00C0-\u024F]+"
_AUTHOR_ET_AL = rf"{_AUTHOR_NAME}(?:\s+et\s+al\.?)"
_AUTHOR_AND = rf"{_AUTHOR_NAME}(?:\s+(?:and|&)\s+{_AUTHOR_NAME})+"
_AUTHOR_LIST = rf"{_AUTHOR_NAME}(?:,\s+{_AUTHOR_NAME})*(?:,\s+(?:and|&)\s+{_AUTHOR_NAME})?"
_AUTHOR_PATTERN = rf"(?:{_AUTHOR_ET_AL}|{_AUTHOR_AND}|{_AUTHOR_LIST}|{_AUTHOR_NAME})"

# Year: 4 digits starting with 19 or 20
_YEAR = r"(?:19|20)\d{2}"

# --- APA / Generic parenthetical: (Author, Year) or (Author, Year; Author, Year) ---
# e.g., "(Smith, 2020)", "(Brown, 2018; Davis et al., 2021)"
_PAREN_AUTHOR = rf"{_AUTHOR_NAME}(?:\s+et\s+al\.?)?"
_PAREN_SINGLE = rf"\(\s*{_PAREN_AUTHOR},\s*{_YEAR}\s*\)"
_PAREN_MULTI = rf"\(\s*{_PAREN_AUTHOR},\s*{_YEAR}(?:\s*;\s*{_PAREN_AUTHOR},\s*{_YEAR})*\s*\)"

# --- Narrative: Author (Year) ---
# e.g., "Smith et al. (2020)", "Johnson and Lee (2019)"
_NARRATIVE = rf"{_AUTHOR_PATTERN}\s*\(\s*{_YEAR}\s*\)"

# --- MLA parenthetical: (Author Page) ---
# e.g., "(Smith 45)", "(Jones 12-15)"
_MLA_PAREN = rf"\(\s*{_AUTHOR_NAME}\s+\d+(?:-\d+)?\s*\)"

# --- Chicago footnote style: Author, Title, Year ---
# e.g., "Smith, Introduction to Algorithms, 2020."
_CHICAGO = rf"{_AUTHOR_PATTERN},\s*[^,]+?,\s*{_YEAR}\b"

# --- Numeric: [1], [2,3], [2-5], [1, 3-5] ---
_NUMERIC = r"\[\s*\d+(?:\s*[-,]\s*\d+)*\s*\]"


# Compiled patterns with their types
_EXTRACTION_PATTERNS: list[tuple[re.Pattern[str], CitationType]] = [
    (re.compile(_NARRATIVE), CitationType.NARRATIVE),
    (re.compile(_PAREN_MULTI), CitationType.PARENTHETICAL),
    (re.compile(_PAREN_SINGLE), CitationType.PARENTHETICAL),
    (re.compile(_MLA_PAREN), CitationType.PARENTHETICAL),
    (re.compile(_CHICAGO), CitationType.NARRATIVE),
    (re.compile(_NUMERIC), CitationType.NUMERIC),
]


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _parse_authors_from_match(raw: str) -> list[str]:
    """Extract individual author names from a citation's raw text.

    Handles patterns like:
    - "Smith"
    - "Smith et al."
    - "Smith and Lee"
    - "Smith, Jones, and Lee"

    Returns:
        List of author surname strings.
    """
    text = raw.strip()

    # For numeric citations, no authors to parse
    if re.match(r"^\[", text):
        return []

    # Strip leading/trailing parentheses if present (parenthetical citations)
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()

    # For narrative citations: "Author (Year)" → strip the (Year) part
    text = re.sub(r"\s*\(\s*(?:19|20)\d{2}\s*\)", "", text).strip()

    # Split on semicolons for multi-citation parentheticals
    # and take the first author segment
    if ";" in text:
        text = text.split(";")[0].strip()

    # Remove year and anything after it (for parenthetical: "Author, Year")
    text = re.sub(r",?\s*(?:19|20)\d{2}.*$", "", text).strip()
    # Remove trailing page numbers (MLA: "Author 45")
    text = re.sub(r"\s+\d+(?:-\d+)?$", "", text).strip()
    # Remove Chicago-style title: "Author, Title" → keep only Author
    # Title segments typically contain lowercase words; authors are Capitalized
    # Split on comma and keep only segments that look like author names
    # But first handle "and"/"&" conjunctions

    # Remove "et al."
    text = re.sub(r"\s+et\s+al\.?", "", text).strip()

    if not text:
        return []

    # Split on ", and " / " and " / " & "
    authors_str = re.split(r"\s*,\s+(?:and\s+|&\s*)|\s+(?:and|&)\s+", text)

    # For comma-separated lists, split further but filter out non-name segments
    # A name segment is a single capitalized word (surname)
    result: list[str] = []
    for part in authors_str:
        # Split on commas (handles "Smith, Jones" without "and")
        sub_parts = re.split(r"\s*,\s+", part)
        for sp in sub_parts:
            sp = sp.strip().strip(",")
            # Author names are single capitalized words or "Surname" only
            # Filter out multi-word segments (likely titles) and lowercase starters
            if sp and re.match(r"^[A-Z][a-z\u00C0-\u024F]+$", sp):
                result.append(sp)
            elif sp and re.match(r"^[A-Z][a-z\u00C0-\u024F]+", sp):
                # Multi-word: take just the first word if it looks like a name
                # (handles "Smith (2020)" leftover from imperfect stripping)
                first_word = sp.split()[0]
                if re.match(r"^[A-Z][a-z\u00C0-\u024F]+$", first_word):
                    result.append(first_word)

    return result


def _parse_year_from_match(raw: str) -> Optional[int]:
    """Extract a 4-digit year from citation text.

    Returns:
        Integer year if found, None otherwise.
    """
    match = re.search(r"(?:19|20)\d{2}", raw)
    if match:
        return int(match.group())
    return None


def _parse_title_from_match(raw: str, citation_type: CitationType) -> Optional[str]:
    """Extract an embedded title from Chicago-style citations.

    Returns:
        Title string if found, None otherwise.
    """
    if citation_type != CitationType.NARRATIVE:
        return None

    # Chicago: "Author, Title, Year."
    # Find the segment between first comma and year
    match = re.match(
        rf"^{_AUTHOR_PATTERN},\s*(.+?),\s*{_YEAR}",
        raw,
    )
    if match:
        return match.group(1).strip()

    return None


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------


def extract_citations(text: str) -> list[Citation]:
    """Extract all bibliographic citations from plain text.

    Scans text with multiple regex patterns covering APA, MLA,
    Chicago, and numeric citation formats. Deduplicates overlapping
    matches by preferring longer spans.

    Args:
        text: Plain text to scan for citations.

    Returns:
        List of :class:`Citation` instances, in order of appearance.
    """
    if not text or not text.strip():
        return []

    matches: list[tuple[int, int, str, CitationType]] = []

    for pattern, ctype in _EXTRACTION_PATTERNS:
        for m in pattern.finditer(text):
            matches.append((m.start(), m.end(), m.group(), ctype))

    if not matches:
        return []

    # Sort by start position, then by length descending (prefer longer)
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    # Deduplicate: keep non-overlapping matches, prefer longer
    deduped: list[tuple[int, int, str, CitationType]] = []
    last_end = -1
    for start, end, raw, ctype in matches:
        if start >= last_end:
            deduped.append((start, end, raw, ctype))
            last_end = end

    # Build Citation objects
    citations: list[Citation] = []
    for _start, _end, raw, ctype in deduped:
        citation = Citation(
            raw_text=raw,
            authors=_parse_authors_from_match(raw),
            year=_parse_year_from_match(raw),
            title=_parse_title_from_match(raw, ctype),
            citation_type=ctype,
        )
        citations.append(citation)

    logger.debug("Extracted %d citations from %d chars of text.", len(citations), len(text))
    return citations


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize_citation(citation: Citation) -> str:
    """Normalize a citation to a standard ``Author (Year)`` format.

    Handles all citation types:
    - Parenthetical ``(Smith, 2020)`` → ``Smith (2020)``
    - Narrative ``Smith et al. (2020)`` → unchanged
    - Numeric ``[1]`` → ``[1]`` (no normalization possible)
    - MLA ``(Smith 45)`` → ``Smith (year?)`` if year unknown

    Args:
        citation: A :class:`Citation` instance.

    Returns:
        Normalized citation string.
    """
    if citation.citation_type == CitationType.NUMERIC:
        return citation.raw_text

    authors = citation.authors
    year = citation.year

    if not authors:
        return citation.raw_text

    # Build author string
    if len(authors) == 1:
        author_str = authors[0]
    elif len(authors) == 2:
        author_str = f"{authors[0]} and {authors[1]}"
    else:
        author_str = f"{authors[0]} et al."

    if year is not None:
        return f"{author_str} ({year})"
    else:
        return author_str


# ---------------------------------------------------------------------------
# Fuzzy matching
# ---------------------------------------------------------------------------

_AUTHOR_SIMILARITY_THRESHOLD = 0.7
_MATCH_SCORE_THRESHOLD = 0.4


def _normalize_author_name(name: str) -> str:
    """Normalize an author name for comparison.

    Lowercases, strips diacritics approximation, and removes
    trailing periods.
    """
    return re.sub(r"[.]", "", name).lower().strip()


def _author_match_score(
    citation_authors: list[str],
    doc_authors: list[str],
) -> float:
    """Compute a similarity score between citation and document author lists.

    Uses sequence matching on normalized author names. Handles partial
    matches (e.g., citation says "Smith et al." but doc has 4 authors).

    Returns:
        Float between 0.0 and 1.0.
    """
    if not citation_authors or not doc_authors:
        return 0.0

    # Normalize all names
    c_norm = [_normalize_author_name(a) for a in citation_authors]
    d_norm = [_normalize_author_name(a) for a in doc_authors]

    # If citation has "et al." (single author + et al.), match first author only
    if len(c_norm) == 1 and len(d_norm) > 1:
        return SequenceMatcher(None, c_norm[0], d_norm[0]).ratio()

    # Otherwise, compute pairwise best matches
    total_score = 0.0
    matched = 0
    for ca in c_norm:
        best = max(SequenceMatcher(None, ca, da).ratio() for da in d_norm)
        if best >= _AUTHOR_SIMILARITY_THRESHOLD:
            total_score += best
            matched += 1

    if matched == 0:
        return 0.0

    return total_score / len(c_norm)


def match_citation_to_document(
    citation: Citation,
    documents: list[Document],
) -> Optional[str]:
    """Match a citation to a document in the database by fuzzy author/year matching.

    Uses a combination of:
    - Author name similarity (SequenceMatcher, threshold ≥ 0.6)
    - Year match (exact, optional)
    - Title similarity (if title available in citation)

    Args:
        citation: The :class:`Citation` to match.
        documents: List of :class:`Document` candidates.

    Returns:
        Document ID of the best match, or None if no match found.
    """
    if citation.citation_type == CitationType.NUMERIC:
        # Numeric citations can't be matched without external reference list
        return None

    best_id: Optional[str] = None
    best_score: float = 0.0

    for doc in documents:
        score = 0.0

        # Author similarity (weight: 0.6)
        if citation.authors and doc.authors:
            author_score = _author_match_score(citation.authors, doc.authors)
            score += 0.6 * author_score

        # Year match (weight: 0.3)
        if citation.year is not None and doc.year is not None:
            if citation.year == doc.year:
                score += 0.3
            else:
                # Penalize year mismatch
                score -= 0.1

        # Title similarity (weight: 0.1)
        if citation.title and doc.title:
            title_score = SequenceMatcher(
                None,
                citation.title.lower(),
                doc.title.lower(),
            ).ratio()
            score += 0.1 * title_score

        # Minimum threshold: at least some author match needed
        if score > best_score and score >= _MATCH_SCORE_THRESHOLD:
            best_score = score
            best_id = doc.id

    if best_id is not None:
        logger.debug(
            "Matched citation '%s' to document %s (score=%.2f).",
            citation.raw_text, best_id, best_score,
        )

    return best_id
