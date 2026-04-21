"""Unit tests for the LLM-based document enricher.

Tests cover:
- Response parsing (JSON with/without fences)
- Field extraction and validation
- Default metadata fallback
- Difficulty validation and aliases
- Language code normalization
- Concept response parsing
- Full enrich_document flow with mocked LLM
- EnrichmentConfig
- Error handling (LLM failures, malformed responses)
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ingestion.enricher import (
    EnrichmentConfig,
    _default_metadata,
    _extract_difficulty,
    _extract_language,
    _extract_string,
    _extract_string_list,
    _parse_concept_response,
    _parse_metadata_response,
    _strip_json_fences,
    enrich_document,
)


# ---------------------------------------------------------------------------
# JSON fence stripping tests
# ---------------------------------------------------------------------------


class TestStripJsonFences:
    def test_plain_json(self):
        text = '{"title": "Test"}'
        assert _strip_json_fences(text) == '{"title": "Test"}'

    def test_json_with_fences(self):
        text = '```json\n{"title": "Test"}\n```'
        assert _strip_json_fences(text) == '{"title": "Test"}'

    def test_json_with_plain_fences(self):
        text = '```\n{"title": "Test"}\n```'
        assert _strip_json_fences(text) == '{"title": "Test"}'

    def test_json_with_extra_whitespace(self):
        text = '```json\n  {"title": "Test"}  \n```'
        result = _strip_json_fences(text)
        assert json.loads(result) == {"title": "Test"}

    def test_no_fences(self):
        text = 'just some text'
        assert _strip_json_fences(text) == 'just some text'


# ---------------------------------------------------------------------------
# Field extraction tests
# ---------------------------------------------------------------------------


class TestExtractString:
    def test_valid_string(self):
        assert _extract_string({"title": "My Title"}, "title") == "My Title"

    def test_none_value(self):
        assert _extract_string({"title": None}, "title") is None

    def test_missing_key(self):
        assert _extract_string({}, "title") is None

    def test_empty_string(self):
        assert _extract_string({"title": "   "}, "title") is None

    def test_non_string(self):
        assert _extract_string({"title": 123}, "title") is None


class TestExtractStringList:
    def test_valid_list(self):
        data = {"authors": ["Alice", "Bob"]}
        assert _extract_string_list(data, "authors") == ["Alice", "Bob"]

    def test_empty_list(self):
        assert _extract_string_list({"authors": []}, "authors") == []

    def test_missing_key(self):
        assert _extract_string_list({}, "authors") == []

    def test_comma_separated_string(self):
        data = {"authors": "Alice, Bob, Charlie"}
        result = _extract_string_list(data, "authors")
        assert result == ["Alice", "Bob", "Charlie"]

    def test_filters_empty_strings(self):
        data = {"tags": ["python", "", "  ", "ml"]}
        result = _extract_string_list(data, "tags")
        assert result == ["python", "ml"]


class TestExtractDifficulty:
    def test_valid_values(self):
        assert _extract_difficulty("introductory") == "introductory"
        assert _extract_difficulty("intermediate") == "intermediate"
        assert _extract_difficulty("advanced") == "advanced"

    def test_none(self):
        assert _extract_difficulty(None) is None

    def test_case_insensitive(self):
        assert _extract_difficulty("Introductory") == "introductory"
        assert _extract_difficulty("ADVANCED") == "advanced"

    def test_aliases(self):
        assert _extract_difficulty("beginner") == "introductory"
        assert _extract_difficulty("basic") == "introductory"
        assert _extract_difficulty("expert") == "advanced"

    def test_invalid(self):
        assert _extract_difficulty("unknown") is None


class TestExtractLanguage:
    def test_two_letter_code(self):
        assert _extract_language("en") == "en"
        assert _extract_language("es") == "es"

    def test_none(self):
        assert _extract_language(None) == "en"

    def test_language_name(self):
        assert _extract_language("English") == "en"
        assert _extract_language("Spanish") == "es"
        assert _extract_language("french") == "fr"

    def test_invalid(self):
        assert _extract_language("xx") == "xx"  # passes through as 2-letter

    def test_too_long(self):
        assert _extract_language("eng") == "en"  # not in map, default


# ---------------------------------------------------------------------------
# Metadata response parsing tests
# ---------------------------------------------------------------------------


class TestParseMetadataResponse:
    def test_valid_json(self):
        raw = json.dumps({
            "title": "Test Paper",
            "authors": ["Alice"],
            "year": 2024,
            "summary": "A test paper.",
            "tags": ["test"],
            "topics": ["Testing"],
            "difficulty": "intermediate",
            "language": "en",
        })
        result = _parse_metadata_response(raw)
        assert result["title"] == "Test Paper"
        assert result["authors"] == ["Alice"]
        assert result["year"] == 2024
        assert result["difficulty"] == "intermediate"
        assert result["language"] == "en"

    def test_json_with_fences(self):
        data = {
            "title": "Fenced",
            "authors": [],
            "year": None,
            "summary": "Test",
            "tags": [],
            "topics": [],
            "difficulty": None,
            "language": "en",
        }
        raw = f"```json\n{json.dumps(data)}\n```"
        result = _parse_metadata_response(raw)
        assert result["title"] == "Fenced"

    def test_partial_json(self):
        raw = '{"title": "Partial"}'
        result = _parse_metadata_response(raw)
        assert result["title"] == "Partial"
        assert result["authors"] == []  # default
        assert result["language"] == "en"  # default

    def test_invalid_json(self):
        result = _parse_metadata_response("not json at all")
        assert result == _default_metadata()

    def test_non_dict_json(self):
        result = _parse_metadata_response('"a string"')
        assert result == _default_metadata()

    def test_null_fields(self):
        raw = json.dumps({
            "title": None,
            "authors": None,
            "year": None,
            "summary": None,
            "tags": None,
            "topics": None,
            "difficulty": None,
            "language": None,
        })
        result = _parse_metadata_response(raw)
        assert result["title"] is None
        assert result["authors"] == []
        assert result["year"] is None
        assert result["language"] == "en"  # default when null


class TestDefaultMetadata:
    def test_structure(self):
        default = _default_metadata()
        assert "title" in default
        assert "authors" in default
        assert "year" in default
        assert "summary" in default
        assert "tags" in default
        assert "topics" in default
        assert "difficulty" in default
        assert "language" in default

    def test_defaults_are_safe(self):
        default = _default_metadata()
        assert default["title"] is None
        assert default["authors"] == []
        assert default["language"] == "en"


# ---------------------------------------------------------------------------
# Concept response parsing tests
# ---------------------------------------------------------------------------


class TestParseConceptResponse:
    def test_valid_response(self):
        raw = json.dumps({
            "concepts": [
                {"name": "Neural Networks", "definition": "A computational model inspired by biological neurons."},
                {"name": "Gradient Descent", "definition": "An optimization algorithm."},
            ]
        })
        result = _parse_concept_response(raw)
        assert len(result) == 2
        assert result[0]["name"] == "Neural Networks"

    def test_with_fences(self):
        data = {"concepts": [{"name": "Test", "definition": "Def"}]}
        raw = f"```json\n{json.dumps(data)}\n```"
        result = _parse_concept_response(raw)
        assert len(result) == 1

    def test_invalid_json(self):
        assert _parse_concept_response("bad") == []

    def test_missing_concepts_key(self):
        assert _parse_concept_response('{"other": []}') == []

    def test_empty_concepts(self):
        assert _parse_concept_response('{"concepts": []}') == []


# ---------------------------------------------------------------------------
# EnrichmentConfig tests
# ---------------------------------------------------------------------------


class TestEnrichmentConfig:
    def test_defaults(self):
        cfg = EnrichmentConfig()
        assert cfg.max_text_length == 15000
        assert cfg.extract_concepts is True
        assert cfg.concept_count == 10

    def test_custom(self):
        cfg = EnrichmentConfig(max_text_length=5000, extract_concepts=False)
        assert cfg.max_text_length == 5000
        assert cfg.extract_concepts is False

    def test_frozen(self):
        cfg = EnrichmentConfig()
        with pytest.raises(AttributeError):
            cfg.max_text_length = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Full enrich_document tests with mocked LLM
# ---------------------------------------------------------------------------


class TestEnrichDocument:
    """Tests for the full enrich_document async function."""

    @pytest.fixture
    def mock_provider(self):
        """Create a mock LLM provider."""
        provider = AsyncMock()

        # Default: return valid metadata JSON
        metadata_response = json.dumps({
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani", "Noam Shazeer"],
            "year": 2017,
            "summary": "A seminal paper introducing the Transformer architecture.",
            "tags": ["transformer", "attention", "neural-networks"],
            "topics": ["Deep Learning", "NLP"],
            "difficulty": "advanced",
            "language": "en",
        })
        provider.generate = AsyncMock(return_value=metadata_response)
        return provider

    @pytest.mark.asyncio
    async def test_basic_enrichment(self, mock_provider):
        text = "Attention Is All You Need\n\n" + "word " * 2000
        result = await enrich_document(text, mock_provider)

        assert result["title"] == "Attention Is All You Need"
        assert "Ashish Vaswani" in result["authors"]
        assert result["year"] == 2017
        assert result["difficulty"] == "advanced"
        assert result["language"] == "en"

    @pytest.mark.asyncio
    async def test_empty_text_returns_defaults(self, mock_provider):
        result = await enrich_document("", mock_provider)
        assert result == _default_metadata()
        # Should not call the provider
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_whitespace_only_text(self, mock_provider):
        result = await enrich_document("   \n\n  \t  ", mock_provider)
        assert result == _default_metadata()

    @pytest.mark.asyncio
    async def test_text_truncation(self, mock_provider):
        long_text = "x" * 20000
        config = EnrichmentConfig(max_text_length=5000, extract_concepts=False)
        result = await enrich_document(
            long_text,
            mock_provider,
            config=config,
        )
        # Should have been called (truncated text)
        mock_provider.generate.assert_called()
        # Check that the first (metadata) call's prompt was truncated
        call_args = mock_provider.generate.call_args
        prompt = call_args.kwargs.get("prompt", call_args[0][0] if call_args[0] else "")
        assert len(prompt) <= 5000

    @pytest.mark.asyncio
    async def test_llm_error_returns_defaults(self):
        from src.core.llm.base import LLMGenerationError

        provider = AsyncMock()
        provider.generate = AsyncMock(side_effect=LLMGenerationError("API down"))

        result = await enrich_document("Some text here", provider)
        assert result == _default_metadata()

    @pytest.mark.asyncio
    async def test_malformed_response(self):
        provider = AsyncMock()
        provider.generate = AsyncMock(return_value="This is not JSON!")

        result = await enrich_document("Some text", provider)
        assert result == _default_metadata()

    @pytest.mark.asyncio
    async def test_partial_response(self):
        provider = AsyncMock()
        provider.generate = AsyncMock(return_value='{"title": "Partial Title"}')

        result = await enrich_document("Some text", provider)
        assert result["title"] == "Partial Title"
        assert result["authors"] == []  # default
        assert result["language"] == "en"  # default

    @pytest.mark.asyncio
    async def test_concept_extraction(self):
        provider = AsyncMock()

        # First call: metadata (now includes concepts)
        metadata_json = json.dumps({
            "title": "Test",
            "authors": [],
            "year": None,
            "summary": "A test paper about testing.",
            "tags": ["test"],
            "topics": ["Testing"],
            "difficulty": "introductory",
            "language": "en",
            "concepts": [
                {"name": "Unit Testing", "definition": "Testing individual units of code."},
            ],
        })
        # Concepts now included in metadata response
        provider.generate = AsyncMock(return_value=metadata_json)

        result = await enrich_document(
            "Some text for testing",
            provider,
            config=EnrichmentConfig(extract_concepts=True),
        )

        assert "concepts" in result
        assert len(result["concepts"]) == 1
        assert result["concepts"][0]["name"] == "Unit Testing"
        # Should only be 1 call now (single LLM call)
        assert provider.generate.call_count == 1

    @pytest.mark.asyncio
    async def test_no_concepts_when_disabled(self):
        provider = AsyncMock()
        metadata_json = json.dumps({
            "title": "Test",
            "summary": "Summary here.",
            "difficulty": "introductory",
            "language": "en",
            "tags": [],
            "topics": [],
            "authors": [],
            "year": None,
        })
        provider.generate = AsyncMock(return_value=metadata_json)

        result = await enrich_document(
            "text",
            provider,
            config=EnrichmentConfig(extract_concepts=False),
        )

        # Concepts always included now (single LLM call), but may be empty
        assert "concepts" in result
        assert result["concepts"] == []
        assert provider.generate.call_count == 1

    @pytest.mark.asyncio
    async def test_concept_extraction_failure_graceful(self):
        from src.core.llm.base import LLMGenerationError

        provider = AsyncMock()
        metadata_json = json.dumps({
            "title": "Test",
            "summary": "Summary.",
            "difficulty": "introductory",
            "language": "en",
            "tags": [],
            "topics": [],
            "authors": [],
            "year": None,
        })
        provider.generate = AsyncMock(
            side_effect=[metadata_json, LLMGenerationError("timeout")]
        )

        result = await enrich_document(
            "text",
            provider,
            config=EnrichmentConfig(extract_concepts=True),
        )

        # Metadata should succeed, concepts should be empty list
        assert result["title"] == "Test"
        assert result["concepts"] == []

    @pytest.mark.asyncio
    async def test_custom_config(self, mock_provider):
        config = EnrichmentConfig(
            max_text_length=2000,  # Must be larger than template overhead
            extract_concepts=False,
        )
        result = await enrich_document("word " * 200, mock_provider, config=config)
        assert result["title"] == "Attention Is All You Need"

    @pytest.mark.asyncio
    async def test_temperature_is_low(self, mock_provider):
        """Enrichment should use low temperature for extraction."""
        await enrich_document("Some text", mock_provider)

        # Check temperature argument
        call_kwargs = mock_provider.generate.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.1

    @pytest.mark.asyncio
    async def test_system_prompt_contains_instructions(self, mock_provider):
        """Verify the system prompt is passed for metadata extraction."""
        await enrich_document(
            "Some text",
            mock_provider,
            config=EnrichmentConfig(extract_concepts=False),
        )
        call_kwargs = mock_provider.generate.call_args.kwargs
        prompt = call_kwargs.get("prompt", "")
        assert "bibliotecario" in prompt
        assert "JSON" in prompt
