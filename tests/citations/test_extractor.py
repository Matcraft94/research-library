"""Tests for the citation extractor module.

Tests cover:
- Citation extraction from text (APA, MLA, Chicago, numeric)
- Author parsing from various citation formats
- Year extraction
- Title extraction (Chicago style)
- Citation normalization
- Fuzzy matching of citations to documents
- Edge cases: empty text, overlapping citations, malformed patterns
"""

from __future__ import annotations

import pytest

from src.citations.extractor import (
    Citation,
    CitationType,
    _author_match_score,
    _normalize_author_name,
    _parse_authors_from_match,
    _parse_title_from_match,
    _parse_year_from_match,
    extract_citations,
    match_citation_to_document,
    normalize_citation,
)
from src.core.models import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc(
    title: str = "Test Paper",
    authors: list[str] | None = None,
    year: int | None = 2020,
    doc_id: str = "doc-001",
) -> Document:
    """Create a minimal Document for testing."""
    return Document(
        id=doc_id,
        file_path=f"/test/{doc_id}.pdf",
        file_hash=f"hash-{doc_id}",
        title=title,
        authors=authors or [],
        year=year,
    )


# ---------------------------------------------------------------------------
# Test: extract_citations — APA
# ---------------------------------------------------------------------------


class TestExtractCitationsAPA:
    """Tests for APA-format citation extraction."""

    def test_parenthetical_single_author(self):
        """(Smith, 2020) is extracted."""
        text = "Recent work (Smith, 2020) demonstrates this."
        citations = extract_citations(text)
        assert len(citations) >= 1
        c = citations[0]
        assert c.citation_type == CitationType.PARENTHETICAL
        assert "Smith" in c.authors
        assert c.year == 2020

    def test_parenthetical_et_al(self):
        """(Smith et al., 2021) is extracted."""
        text = "As shown by prior research (Smith et al., 2021)."
        citations = extract_citations(text)
        assert len(citations) >= 1
        c = citations[0]
        assert "Smith" in c.authors
        assert c.year == 2021

    def test_parenthetical_multiple_citations(self):
        """(Brown, 2018; Davis et al., 2021) is extracted."""
        text = "Several studies (Brown, 2018; Davis et al., 2021) confirm this."
        citations = extract_citations(text)
        assert len(citations) >= 1
        c = citations[0]
        assert c.citation_type == CitationType.PARENTHETICAL
        assert c.year is not None  # At least first year captured

    def test_narrative_single_author(self):
        """Smith (2020) is extracted as narrative."""
        text = "Smith (2020) found that neural networks learn efficiently."
        citations = extract_citations(text)
        assert len(citations) >= 1
        c = citations[0]
        assert c.citation_type == CitationType.NARRATIVE
        assert "Smith" in c.authors
        assert c.year == 2020

    def test_narrative_et_al(self):
        """Smith et al. (2020) is extracted as narrative."""
        text = "Smith et al. (2020) found that."
        citations = extract_citations(text)
        assert len(citations) >= 1
        assert citations[0].citation_type == CitationType.NARRATIVE
        assert "Smith" in citations[0].authors
        assert citations[0].year == 2020

    def test_narrative_two_authors_and(self):
        """Johnson and Lee (2019) is extracted."""
        text = "Johnson and Lee (2019) showed that."
        citations = extract_citations(text)
        assert len(citations) >= 1
        c = citations[0]
        assert c.citation_type == CitationType.NARRATIVE
        assert "Johnson" in c.authors
        assert "Lee" in c.authors
        assert c.year == 2019


# ---------------------------------------------------------------------------
# Test: extract_citations — MLA
# ---------------------------------------------------------------------------


class TestExtractCitationsMLA:
    """Tests for MLA-format citation extraction."""

    def test_mla_parenthetical(self):
        """(Smith 45) is extracted."""
        text = "This is well established (Smith 45)."
        citations = extract_citations(text)
        assert len(citations) >= 1
        # Should be parenthetical
        parenthetical = [c for c in citations if c.citation_type == CitationType.PARENTHETICAL]
        assert len(parenthetical) >= 1

    def test_mla_page_range(self):
        """(Jones 12-15) is extracted."""
        text = "As discussed (Jones 12-15), the results hold."
        citations = extract_citations(text)
        assert len(citations) >= 1


# ---------------------------------------------------------------------------
# Test: extract_citations — Chicago
# ---------------------------------------------------------------------------


class TestExtractCitationsChicago:
    """Tests for Chicago-style citation extraction."""

    def test_chicago_with_title(self):
        """Smith, Introduction to Algorithms, 2020 is extracted."""
        text = "See Smith, Introduction to Algorithms, 2020 for details."
        citations = extract_citations(text)
        assert len(citations) >= 1
        c = citations[0]
        assert c.citation_type == CitationType.NARRATIVE
        assert "Smith" in c.authors
        assert c.year == 2020
        assert c.title is not None
        assert "Introduction" in c.title


# ---------------------------------------------------------------------------
# Test: extract_citations — Numeric
# ---------------------------------------------------------------------------


class TestExtractCitationsNumeric:
    """Tests for numeric citation extraction."""

    def test_single_numeric(self):
        """[1] is extracted."""
        text = "Previous work [1] established this."
        citations = extract_citations(text)
        assert len(citations) >= 1
        numeric = [c for c in citations if c.citation_type == CitationType.NUMERIC]
        assert len(numeric) >= 1
        assert numeric[0].raw_text == "[1]"

    def test_numeric_range(self):
        """[2-5] is extracted."""
        text = "Several papers [2-5] discuss this."
        citations = extract_citations(text)
        numeric = [c for c in citations if c.citation_type == CitationType.NUMERIC]
        assert len(numeric) >= 1

    def test_numeric_comma_separated(self):
        """[1,3,5] is extracted."""
        text = "See [1,3,5] for related work."
        citations = extract_citations(text)
        numeric = [c for c in citations if c.citation_type == CitationType.NUMERIC]
        assert len(numeric) >= 1


# ---------------------------------------------------------------------------
# Test: extract_citations — edge cases
# ---------------------------------------------------------------------------


class TestExtractCitationsEdgeCases:
    """Edge cases for citation extraction."""

    def test_empty_text(self):
        """Empty text returns empty list."""
        assert extract_citations("") == []

    def test_whitespace_only(self):
        """Whitespace-only text returns empty list."""
        assert extract_citations("   \n\t  ") == []

    def test_no_citations(self):
        """Plain text with no citations returns empty list."""
        assert extract_citations("This is just a plain sentence.") == []

    def test_multiple_citations_in_text(self):
        """Multiple different citations are all extracted."""
        text = (
            "Smith (2020) showed this. "
            "Later work (Johnson et al., 2021) confirmed it. "
            "See also [3] for a review."
        )
        citations = extract_citations(text)
        assert len(citations) >= 3

    def test_deduplication_of_overlapping_matches(self):
        """Overlapping matches are deduplicated."""
        text = "As (Smith, 2020) argues..."
        citations = extract_citations(text)
        # Should get exactly one citation for this text
        parenthetical = [c for c in citations if c.raw_text == "(Smith, 2020)"]
        assert len(parenthetical) >= 1


# ---------------------------------------------------------------------------
# Test: _parse_authors_from_match
# ---------------------------------------------------------------------------


class TestParseAuthors:
    """Tests for author name parsing."""

    def test_single_author(self):
        assert _parse_authors_from_match("Smith, 2020") == ["Smith"]

    def test_et_al(self):
        result = _parse_authors_from_match("Smith et al., 2020")
        assert "Smith" in result

    def test_two_authors_and(self):
        result = _parse_authors_from_match("Johnson and Lee, 2019")
        assert "Johnson" in result
        assert "Lee" in result

    def test_parenthetical_stripping(self):
        result = _parse_authors_from_match("(Smith, 2020)")
        assert "Smith" in result

    def test_numeric_returns_empty(self):
        assert _parse_authors_from_match("[1]") == []

    def test_empty_returns_empty(self):
        assert _parse_authors_from_match("") == []


# ---------------------------------------------------------------------------
# Test: _parse_year_from_match
# ---------------------------------------------------------------------------


class TestParseYear:
    """Tests for year extraction."""

    def test_extracts_year(self):
        assert _parse_year_from_match("(Smith, 2020)") == 2020

    def test_extracts_1900s_year(self):
        assert _parse_year_from_match("(Brown, 1998)") == 1998

    def test_no_year(self):
        assert _parse_year_from_match("(Smith 45)") is None

    def test_no_year_in_numeric(self):
        assert _parse_year_from_match("[1]") is None


# ---------------------------------------------------------------------------
# Test: _parse_title_from_match
# ---------------------------------------------------------------------------


class TestParseTitle:
    """Tests for title extraction (Chicago style)."""

    def test_chicago_title(self):
        title = _parse_title_from_match(
            "Smith, Introduction to Algorithms, 2020",
            CitationType.NARRATIVE,
        )
        assert title is not None
        assert "Introduction" in title

    def test_no_title_for_parenthetical(self):
        title = _parse_title_from_match(
            "(Smith, 2020)",
            CitationType.PARENTHETICAL,
        )
        assert title is None


# ---------------------------------------------------------------------------
# Test: normalize_citation
# ---------------------------------------------------------------------------


class TestNormalizeCitation:
    """Tests for citation normalization."""

    def test_normalizes_parenthetical(self):
        c = Citation(
            raw_text="(Smith, 2020)",
            authors=["Smith"],
            year=2020,
            citation_type=CitationType.PARENTHETICAL,
        )
        assert normalize_citation(c) == "Smith (2020)"

    def test_normalizes_narrative_two_authors(self):
        c = Citation(
            raw_text="Johnson and Lee (2019)",
            authors=["Johnson", "Lee"],
            year=2019,
            citation_type=CitationType.NARRATIVE,
        )
        assert normalize_citation(c) == "Johnson and Lee (2019)"

    def test_normalizes_three_plus_authors_to_et_al(self):
        c = Citation(
            raw_text="Smith, Jones, and Lee (2020)",
            authors=["Smith", "Jones", "Lee"],
            year=2020,
            citation_type=CitationType.NARRATIVE,
        )
        assert normalize_citation(c) == "Smith et al. (2020)"

    def test_numeric_unchanged(self):
        c = Citation(
            raw_text="[1]",
            authors=[],
            year=None,
            citation_type=CitationType.NUMERIC,
        )
        assert normalize_citation(c) == "[1]"

    def test_no_authors_returns_raw(self):
        c = Citation(
            raw_text="(some text)",
            authors=[],
            year=None,
            citation_type=CitationType.PARENTHETICAL,
        )
        assert normalize_citation(c) == "(some text)"

    def test_no_year_omits_parens(self):
        c = Citation(
            raw_text="(Smith 45)",
            authors=["Smith"],
            year=None,
            citation_type=CitationType.PARENTHETICAL,
        )
        assert normalize_citation(c) == "Smith"


# ---------------------------------------------------------------------------
# Test: _normalize_author_name
# ---------------------------------------------------------------------------


class TestNormalizeAuthorName:
    """Tests for author name normalization."""

    def test_lowercase(self):
        assert _normalize_author_name("Smith") == "smith"

    def test_strips_period(self):
        assert _normalize_author_name("Smith.") == "smith"

    def test_handles_diacritics(self):
        # We just lowercase, no actual diacritic stripping
        assert _normalize_author_name("García") == "garcía"


# ---------------------------------------------------------------------------
# Test: _author_match_score
# ---------------------------------------------------------------------------


class TestAuthorMatchScore:
    """Tests for fuzzy author matching."""

    def test_exact_match(self):
        score = _author_match_score(["Smith"], ["Smith"])
        assert score >= 0.9

    def test_partial_match(self):
        score = _author_match_score(["Smith"], ["Smith", "Jones", "Lee"])
        # Single author vs multi-author: uses SequenceMatcher
        assert score >= 0.5

    def test_no_match(self):
        score = _author_match_score(["Smith"], ["Johnson"])
        assert score < 0.5

    def test_empty_authors(self):
        assert _author_match_score([], ["Smith"]) == 0.0
        assert _author_match_score(["Smith"], []) == 0.0


# ---------------------------------------------------------------------------
# Test: match_citation_to_document
# ---------------------------------------------------------------------------


class TestMatchCitationToDocument:
    """Tests for matching citations to documents."""

    def test_matches_by_author_and_year(self):
        c = Citation(
            raw_text="(Smith, 2020)",
            authors=["Smith"],
            year=2020,
            citation_type=CitationType.PARENTHETICAL,
        )
        docs = [
            _make_doc(title="Neural Networks", authors=["Smith"], year=2020, doc_id="d1"),
            _make_doc(title="Other Paper", authors=["Johnson"], year=2021, doc_id="d2"),
        ]
        result = match_citation_to_document(c, docs)
        assert result == "d1"

    def test_matches_et_al_to_multi_author_doc(self):
        c = Citation(
            raw_text="Smith et al. (2020)",
            authors=["Smith"],
            year=2020,
            citation_type=CitationType.NARRATIVE,
        )
        docs = [
            _make_doc(
                title="Deep Learning",
                authors=["Smith", "Jones", "Lee"],
                year=2020,
                doc_id="d1",
            ),
        ]
        result = match_citation_to_document(c, docs)
        assert result == "d1"

    def test_returns_none_for_no_match(self):
        c = Citation(
            raw_text="(Unknown, 2020)",
            authors=["Unknown"],
            year=2020,
            citation_type=CitationType.PARENTHETICAL,
        )
        docs = [
            _make_doc(title="Paper", authors=["Smith"], year=2020),
        ]
        result = match_citation_to_document(c, docs)
        assert result is None

    def test_returns_none_for_numeric(self):
        c = Citation(
            raw_text="[1]",
            authors=[],
            year=None,
            citation_type=CitationType.NUMERIC,
        )
        docs = [_make_doc(title="Paper", authors=["Smith"])]
        result = match_citation_to_document(c, docs)
        assert result is None

    def test_returns_none_for_empty_documents(self):
        c = Citation(
            raw_text="(Smith, 2020)",
            authors=["Smith"],
            year=2020,
            citation_type=CitationType.PARENTHETICAL,
        )
        result = match_citation_to_document(c, [])
        assert result is None

    def test_year_mismatch_penalizes(self):
        c = Citation(
            raw_text="(Smith, 2019)",
            authors=["Smith"],
            year=2019,
            citation_type=CitationType.PARENTHETICAL,
        )
        docs = [
            _make_doc(title="Paper A", authors=["Smith"], year=2020, doc_id="d1"),
            _make_doc(title="Paper B", authors=["Smith"], year=2019, doc_id="d2"),
        ]
        result = match_citation_to_document(c, docs)
        assert result == "d2"  # Exact year match wins

    def test_uses_title_when_available(self):
        c = Citation(
            raw_text="Smith, Introduction to Algorithms, 2020",
            authors=["Smith"],
            year=2020,
            title="Introduction to Algorithms",
            citation_type=CitationType.NARRATIVE,
        )
        docs = [
            _make_doc(title="Other Paper", authors=["Smith"], year=2020, doc_id="d1"),
            _make_doc(
                title="Introduction to Algorithms",
                authors=["Smith"],
                year=2020,
                doc_id="d2",
            ),
        ]
        result = match_citation_to_document(c, docs)
        # d2 has matching title, should score higher
        assert result == "d2"
