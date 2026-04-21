"""Unit tests for the semantic chunker.

Tests cover:
- Paragraph splitting
- Short paragraph merging
- Token cap enforcement
- Overlap between chunks
- Section title detection
- Page boundary preservation
- ChunkingConfig defaults and customization
- chunk_from_extraction convenience wrapper
- Edge cases (empty, single page, oversized paragraph)
"""

from __future__ import annotations

import pytest

from src.core.models import Chunk
from src.ingestion.chunker import (
    ChunkingConfig,
    _detect_section_title,
    _estimate_tokens,
    _merge_short_paragraphs,
    _split_by_token_cap,
    _split_paragraphs,
    _truncate_to_tokens,
    chunk_document,
    chunk_from_extraction,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc_id() -> str:
    return "00000000-0000-0000-0000-000000000001"


# ---------------------------------------------------------------------------
# Token estimation tests
# ---------------------------------------------------------------------------


class TestEstimateTokens:
    def test_empty_string(self):
        assert _estimate_tokens("") == 1  # min 1

    def test_short_text(self):
        # "Hello" = 5 chars → 1 token
        assert _estimate_tokens("Hello") == 1

    def test_longer_text(self):
        # 40 chars → 10 tokens
        text = "a" * 40
        assert _estimate_tokens(text) == 10

    def test_always_positive(self):
        assert _estimate_tokens("x") >= 1


class TestTruncateToTokens:
    def test_short_enough(self):
        text = "Hello world"
        assert _truncate_to_tokens(text, 100) == text

    def test_truncation(self):
        text = "word " * 100  # 500 chars
        result = _truncate_to_tokens(text, 10)  # 40 chars max
        assert len(result) <= 45  # some slack for ellipsis
        assert result.endswith("…")


# ---------------------------------------------------------------------------
# Paragraph splitting tests
# ---------------------------------------------------------------------------


class TestSplitParagraphs:
    def test_single_paragraph(self):
        assert _split_paragraphs("Hello world") == ["Hello world"]

    def test_two_paragraphs(self):
        text = "First para.\n\nSecond para."
        assert _split_paragraphs(text) == ["First para.", "Second para."]

    def test_multiple_newlines(self):
        text = "Para 1\n\n\n\nPara 2"
        assert _split_paragraphs(text) == ["Para 1", "Para 2"]

    def test_empty_page(self):
        assert _split_paragraphs("") == []

    def test_whitespace_only(self):
        assert _split_paragraphs("   \n\n   ") == []


# ---------------------------------------------------------------------------
# Short paragraph merging tests
# ---------------------------------------------------------------------------


class TestMergeShortParagraphs:
    def test_no_short_paragraphs(self):
        paras = ["a" * 100, "b" * 200]
        result = _merge_short_paragraphs(paras, 80)
        assert len(result) == 2

    def test_merge_with_previous(self):
        paras = ["Long paragraph " * 10, "Short"]
        result = _merge_short_paragraphs(paras, 80)
        assert len(result) == 1
        assert "Short" in result[0]

    def test_multiple_short_in_sequence(self):
        paras = ["First short", "Second short", "Third short"]
        result = _merge_short_paragraphs(paras, 80)
        # First one stays, second merges with first, third merges too
        assert len(result) == 1

    def test_empty_list(self):
        assert _merge_short_paragraphs([], 80) == []

    def test_single_short_paragraph(self):
        result = _merge_short_paragraphs(["short"], 80)
        assert result == ["short"]

    def test_alternating_short_long(self):
        paras = ["Long enough paragraph with sufficient text " * 5, "tiny", "Another long paragraph with sufficient text " * 5]
        result = _merge_short_paragraphs(paras, 80)
        assert len(result) == 2
        assert "tiny" in result[0]  # merged with first long


# ---------------------------------------------------------------------------
# Token cap splitting tests
# ---------------------------------------------------------------------------


class TestSplitByTokenCap:
    def test_within_cap(self):
        text = "Short text."
        assert _split_by_token_cap(text, 100) == [text]

    def test_over_cap_splits(self):
        # 500 words = ~2500 chars
        text = "word " * 500
        max_tokens = 50  # ~200 chars
        pieces = _split_by_token_cap(text, max_tokens)
        assert len(pieces) > 1
        for piece in pieces:
            assert _estimate_tokens(piece) <= max_tokens * 1.1  # some tolerance

    def test_exact_cap(self):
        text = "x" * 400  # 100 tokens
        pieces = _split_by_token_cap(text, 100)
        assert len(pieces) == 1

    def test_sentence_boundary_preferred(self):
        text = "First sentence here. Second sentence here. Third sentence here. Fourth one."
        pieces = _split_by_token_cap(text, 5)  # ~20 chars
        assert len(pieces) > 1
        # Pieces should start at sentence boundaries when possible
        for piece in pieces[1:]:
            # Should not start mid-word
            assert not piece.startswith(" ")


# ---------------------------------------------------------------------------
# Section title detection tests
# ---------------------------------------------------------------------------


class TestDetectSectionTitle:
    def test_all_caps_heading(self):
        assert _detect_section_title("INTRODUCTION\nSome text") == "INTRODUCTION"

    def test_markdown_heading(self):
        assert _detect_section_title("## Methods\nWe used...") == "Methods"

    def test_h3_markdown(self):
        assert _detect_section_title("### Results\nThe results...") == "Results"

    def test_no_heading(self):
        assert _detect_section_title("This is regular text.") is None

    def test_h4_not_detected(self):
        # Only h1-h3 are detected
        assert _detect_section_title("#### Sub Sub Section") is None

    def test_long_all_caps_ignored(self):
        # > 120 chars should not be a heading
        text = "A" * 150
        assert _detect_section_title(text) is None

    def test_mixed_case_not_heading(self):
        assert _detect_section_title("Introduction to the Topic") is None


# ---------------------------------------------------------------------------
# Full chunk_document tests
# ---------------------------------------------------------------------------


class TestChunkDocument:
    def test_empty_pages(self):
        chunks = chunk_document(_make_doc_id(), [])
        assert chunks == []

    def test_single_page_single_paragraph(self):
        doc_id = _make_doc_id()
        chunks = chunk_document(
            doc_id,
            ["This is a single paragraph on one page."],
        )
        assert len(chunks) == 1
        assert chunks[0].document_id == doc_id
        assert chunks[0].chunk_index == 0
        assert chunks[0].page_start == 0
        assert chunks[0].page_end == 0
        assert "single paragraph" in chunks[0].content

    def test_multi_page(self):
        pages = [
            "Page one has some text about the introduction.",
            "Page two has more text about the methods used in the study.",
        ]
        chunks = chunk_document(_make_doc_id(), pages)
        assert len(chunks) >= 2
        # Verify page numbers are set
        assert chunks[0].page_start == 0
        assert chunks[-1].page_start == 1

    def test_chunk_index_sequential(self):
        pages = ["Para " * 50 for _ in range(5)]
        chunks = chunk_document(_make_doc_id(), pages)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_all_chunks_have_document_id(self):
        doc_id = _make_doc_id()
        chunks = chunk_document(doc_id, ["Text " * 100 for _ in range(3)])
        for chunk in chunks:
            assert chunk.document_id == doc_id

    def test_short_paragraphs_merged(self):
        page = "Short.\n\n" + "Long paragraph with sufficient content. " * 10
        chunks = chunk_document(
            _make_doc_id(),
            [page],
            config=ChunkingConfig(min_paragraph_length=80),
        )
        # Short paragraph should have been merged
        assert len(chunks) >= 1
        # The chunk should contain both the short and long text
        assert any("Short." in c.content for c in chunks)

    def test_token_cap_respected(self):
        # Create text that's way over the cap
        long_text = ("This is a sentence with some content. " * 200)  # ~7200 chars
        chunks = chunk_document(
            _make_doc_id(),
            [long_text],
            config=ChunkingConfig(max_chunk_tokens=100),
        )
        assert len(chunks) > 1
        for chunk in chunks:
            estimated = _estimate_tokens(chunk.content)
            # Allow some tolerance since we add overlap
            assert estimated < 200  # generous tolerance

    def test_overlap_between_chunks(self):
        config = ChunkingConfig(
            max_chunk_tokens=50,
            overlap_tokens=20,
            min_paragraph_length=10,
        )
        long_text = "Unique word alpha. " * 50 + "Unique word beta. " * 50
        chunks = chunk_document(_make_doc_id(), [long_text], config=config)

        if len(chunks) >= 2:
            # The second chunk should contain some text from the end of the first
            # (overlap). We check that at least one chunk has content that
            # partially overlaps with its predecessor.
            found_overlap = False
            for i in range(1, len(chunks)):
                # Check that the overlap mechanism was applied
                # (second chunk starts with text from the first)
                prev_tail = chunks[i - 1].content[-200:]
                curr_head = chunks[i].content[:200]
                # There should be some shared words
                prev_words = set(prev_tail.split())
                curr_words = set(curr_head.split())
                if prev_words & curr_words:
                    found_overlap = True
                    break
            assert found_overlap, "Expected overlap between consecutive chunks"

    def test_no_overlap_when_zero(self):
        config = ChunkingConfig(
            max_chunk_tokens=50,
            overlap_tokens=0,
            min_paragraph_length=10,
        )
        text = ("Sentence one is here. " * 30)
        chunks = chunk_document(_make_doc_id(), [text], config=config)
        assert len(chunks) >= 1

    def test_max_chunks_per_doc(self):
        config = ChunkingConfig(
            max_chunk_tokens=20,
            max_chunks_per_doc=3,
            min_paragraph_length=5,
        )
        text = ("Word " * 500)  # lots of chunks
        chunks = chunk_document(_make_doc_id(), [text], config=config)
        assert len(chunks) <= 3

    def test_preserves_section_title(self):
        page = "## Introduction\n\nThis is the introduction section of the paper."
        chunks = chunk_document(
            _make_doc_id(),
            [page],
            config=ChunkingConfig(preserve_section_headers=True),
        )
        assert len(chunks) >= 1
        # At least one chunk should have detected the section title
        titles = [c.section_title for c in chunks if c.section_title]
        assert "Introduction" in titles

    def test_no_section_title_when_disabled(self):
        page = "## Introduction\n\nThis is the intro."
        chunks = chunk_document(
            _make_doc_id(),
            [page],
            config=ChunkingConfig(preserve_section_headers=False),
        )
        assert all(c.section_title is None for c in chunks)

    def test_page_offset(self):
        chunks = chunk_document(
            _make_doc_id(),
            ["Some text here."],
            page_offset=5,
        )
        assert chunks[0].page_start == 5

    def test_blank_pages_skipped(self):
        pages = ["", "   ", "Content here."]
        chunks = chunk_document(_make_doc_id(), pages)
        assert len(chunks) == 1
        assert chunks[0].page_start == 2  # Only page 2 has content

    def test_oversized_paragraph_split(self):
        # A single paragraph that exceeds max_chunk_tokens
        huge_para = "This is a sentence. " * 500  # ~5000 chars
        chunks = chunk_document(
            _make_doc_id(),
            [huge_para],
            config=ChunkingConfig(max_chunk_tokens=100),
        )
        assert len(chunks) > 1

    def test_returns_chunk_model_instances(self):
        chunks = chunk_document(
            _make_doc_id(),
            ["Some text for the chunk."],
        )
        assert all(isinstance(c, Chunk) for c in chunks)
        assert all(c.id for c in chunks)  # UUID4 ids

    def test_full_text_parameter(self):
        """full_text parameter should be accepted even if not used directly."""
        chunks = chunk_document(
            _make_doc_id(),
            ["Page text."],
            full_text="Page text.",
        )
        assert len(chunks) == 1


# ---------------------------------------------------------------------------
# chunk_from_extraction tests
# ---------------------------------------------------------------------------


class TestChunkFromExtraction:
    def test_with_extraction_result(self):
        """Test the convenience wrapper with an ExtractionResult-like object."""

        class FakeResult:
            pages = ["Page one text. " * 20, "Page two text. " * 20]
            full_text = "Page one text. " * 20 + "\n" + "Page two text. " * 20

        result = FakeResult()
        chunks = chunk_from_extraction(_make_doc_id(), result)
        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_with_custom_config(self):
        class FakeResult:
            pages = ["Short text."]
            full_text = "Short text."

        config = ChunkingConfig(max_chunk_tokens=500)
        chunks = chunk_from_extraction(_make_doc_id(), FakeResult(), config=config)
        assert len(chunks) == 1


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestChunkingConfig:
    def test_defaults(self):
        cfg = ChunkingConfig()
        assert cfg.strategy == "semantic"
        assert cfg.min_paragraph_length == 80
        assert cfg.max_chunk_tokens == 1000
        assert cfg.overlap_tokens == 100
        assert cfg.preserve_section_headers is True
        assert cfg.max_chunks_per_doc == 200

    def test_custom(self):
        cfg = ChunkingConfig(max_chunk_tokens=500, overlap_tokens=50)
        assert cfg.max_chunk_tokens == 500
        assert cfg.overlap_tokens == 50

    def test_frozen(self):
        cfg = ChunkingConfig()
        with pytest.raises(AttributeError):
            cfg.max_chunk_tokens = 999  # type: ignore[misc]
