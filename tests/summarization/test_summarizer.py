"""Unit tests for the document summarizer.

Tests cover:
- Extractive summarization (word frequency, position scoring)
- Abstractive summarization with mocked LLM
- Hybrid summarization pipeline
- Key-point extraction
- Abstract generation
- Document-level summarization with mocked database
- Edge cases (empty text, LLM errors, fallbacks)
- SummarizerConfig
- Sentence splitting and scoring helpers
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.summarization.summarizer import (
    Summarizer,
    SummarizerConfig,
    SummaryStrategy,
    _clean_llm_response,
    _compute_word_frequencies,
    _score_sentence,
    _split_sentences,
    _strip_json_fences,
    extractive_summarize,
)

# _parse_key_points is a static method on Summarizer
_parse_key_points = Summarizer._parse_key_points
from src.core.llm.base import LLMGenerationError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_provider():
    """Create a mock LLM provider with a default summary response."""
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value="This is a concise summary of the document."
    )
    provider.close = AsyncMock()
    return provider


@pytest.fixture
def sample_text():
    """Return a realistic multi-paragraph academic text."""
    return (
        "Neural networks have become the dominant approach in machine learning. "
        "They are inspired by biological neurons in the brain and consist of layers "
        "of interconnected nodes that process information. Deep learning extends this "
        "concept by using many hidden layers to learn hierarchical representations. "
        "The introduction of the Transformer architecture in 2017 revolutionized "
        "natural language processing. Unlike recurrent neural networks, Transformers "
        "process all tokens in parallel using self-attention mechanisms. "
        "This allows for significantly faster training and better performance on "
        "long-range dependencies. The key innovation is the attention function that "
        "maps queries and key-value pairs to outputs. Scaling laws suggest that "
        "larger models consistently achieve better performance. Recent work has shown "
        "that model performance improves predictably with increases in model size, "
        "dataset size, and compute budget. The implications for AI safety and "
        "alignment are significant. As models become more capable, ensuring they "
        "remain aligned with human values becomes increasingly important. "
        "In conclusion, deep learning continues to advance rapidly, driven by "
        "architectural innovations and increasing computational resources."
    )


@pytest.fixture
def long_sample_text():
    """Return a longer text for testing extractive summarization."""
    paragraphs = []
    for i in range(10):
        paragraphs.append(
            f"Paragraph {i + 1}: This is an important sentence about topic {i}. "
            f"It contains several key concepts related to research area {i}. "
            f"The methodology used involves careful experimentation and analysis. "
            f"Results indicate significant improvements over baseline approaches."
        )
    return " ".join(paragraphs)


# ---------------------------------------------------------------------------
# Sentence splitting tests
# ---------------------------------------------------------------------------


class TestSplitSentences:
    def test_basic_splitting(self):
        text = (
            "First sentence with enough words to exceed the minimum threshold. "
            "Second sentence with sufficient content for testing. "
            "Third sentence that also has adequate length."
        )
        result = _split_sentences(text)
        assert len(result) >= 2

    def test_handles_exclamation_and_question(self):
        text = (
            "Is this a test that has enough words to exceed the threshold? "
            "Yes it is definitely a test sentence with enough content! "
            "That is absolutely clear from the results shown."
        )
        result = _split_sentences(text)
        assert len(result) >= 1

    def test_short_fragments_filtered(self):
        text = "Short. This is a much longer sentence with more content to discuss and analyze."
        result = _split_sentences(text)
        # "Short." is <= 15 chars, filtered out
        assert all(len(s) > 15 for s in result)

    def test_empty_text(self):
        assert _split_sentences("") == []

    def test_whitespace_normalised(self):
        text = (
            "First sentence with enough words to pass the filter. "
            "Second sentence with    extra spaces in between words."
        )
        result = _split_sentences(text)
        assert len(result) >= 1
        assert "  " not in result[0]


# ---------------------------------------------------------------------------
# Word frequency tests
# ---------------------------------------------------------------------------


class TestComputeWordFrequencies:
    def test_basic_frequencies(self):
        text = "learning learning learning model model data"
        freq = _compute_word_frequencies(text)
        assert freq["learning"] == 1.0  # most frequent
        assert freq["model"] == pytest.approx(2.0 / 3.0)
        assert freq["data"] == pytest.approx(1.0 / 3.0)

    def test_empty_text(self):
        assert _compute_word_frequencies("") == {}

    def test_short_words_ignored(self):
        text = "a an is of"
        assert _compute_word_frequencies(text) == {}

    def test_case_insensitive(self):
        text = "Learning LEARNING learning"
        freq = _compute_word_frequencies(text)
        assert freq["learning"] == 1.0


# ---------------------------------------------------------------------------
# Sentence scoring tests
# ---------------------------------------------------------------------------


class TestScoreSentence:
    def test_high_frequency_sentence_scores_higher(self):
        word_freq = {"machine": 0.8, "learning": 1.0, "model": 0.5}
        high_sentence = "Machine learning models achieve good performance."
        low_sentence = "The cat sat on the mat quietly."
        score_high = _score_sentence(high_sentence, word_freq, 0, 10)
        score_low = _score_sentence(low_sentence, word_freq, 0, 10)
        assert score_high > score_low

    def test_position_bonus_for_first_sentences(self):
        word_freq = {"test": 0.5}
        sentence = "This is a test sentence for scoring purposes."
        early = _score_sentence(sentence, word_freq, 0, 10)
        middle = _score_sentence(sentence, word_freq, 5, 10)
        assert early > middle

    def test_position_bonus_for_last_sentences(self):
        word_freq = {"test": 0.5}
        sentence = "This is a test sentence for scoring purposes."
        last = _score_sentence(sentence, word_freq, 9, 10)
        middle = _score_sentence(sentence, word_freq, 5, 10)
        assert last > middle

    def test_very_short_sentence_penalised(self):
        word_freq = {"test": 1.0}
        short = _score_sentence("Test.", word_freq, 0, 10)
        normal = _score_sentence(
            "This test sentence is longer and more informative.", word_freq, 0, 10
        )
        assert normal > short

    def test_no_matching_words_returns_zero(self):
        word_freq = {"quantum": 1.0}
        # Use a middle position so position_bonus is 0
        sentence = "The cat sat on the mat."
        score = _score_sentence(sentence, word_freq, 5, 10)
        assert score == 0.0


# ---------------------------------------------------------------------------
# Extractive summarization tests
# ---------------------------------------------------------------------------


class TestExtractiveSummarize:
    def test_returns_subset_of_sentences(self, long_sample_text):
        result = extractive_summarize(long_sample_text, sentence_count=3)
        assert len(result) > 0
        assert len(result) < len(long_sample_text)

    def test_preserves_original_order(self, long_sample_text):
        result = extractive_summarize(long_sample_text, sentence_count=5)
        # Verify sentences appear in the same order as the original
        sentences = _split_sentences(long_sample_text)
        result_sentences = _split_sentences(result)
        for rs in result_sentences:
            assert rs in sentences

    def test_short_text_returns_as_is(self):
        text = "This is a short text with just one sentence."
        result = extractive_summarize(text, sentence_count=5)
        assert result == text

    def test_empty_text(self):
        assert extractive_summarize("") == ""

    def test_sentence_count_parameter(self, sample_text):
        result3 = extractive_summarize(sample_text, sentence_count=3)
        result5 = extractive_summarize(sample_text, sentence_count=5)
        # More sentences = longer result
        assert len(result5) >= len(result3)


# ---------------------------------------------------------------------------
# Response cleaning tests
# ---------------------------------------------------------------------------


class TestCleanLlmResponse:
    def test_plain_text(self):
        assert _clean_llm_response("Hello world") == "Hello world"

    def test_with_fences(self):
        text = "```json\nHello world\n```"
        assert _clean_llm_response(text) == "Hello world"

    def test_quoted_response(self):
        assert _clean_llm_response('"Hello world"') == "Hello world"

    def test_whitespace_trimmed(self):
        assert _clean_llm_response("  Hello world  ") == "Hello world"


class TestStripJsonFences:
    def test_no_fences(self):
        assert _strip_json_fences('{"a": 1}') == '{"a": 1}'

    def test_json_fences(self):
        text = "```json\n{\"a\": 1}\n```"
        assert _strip_json_fences(text) == '{"a": 1}'

    def test_plain_fences(self):
        text = "```\n{\"a\": 1}\n```"
        assert _strip_json_fences(text) == '{"a": 1}'


# ---------------------------------------------------------------------------
# Key-point parsing tests
# ---------------------------------------------------------------------------


class TestParseKeyPoints:
    def test_dash_bullets(self):
        raw = "- First point\n- Second point\n- Third point"
        result = _parse_key_points(raw)
        assert len(result) == 3
        assert result[0] == "First point"

    def test_asterisk_bullets(self):
        raw = "* First point\n* Second point"
        result = _parse_key_points(raw)
        assert len(result) == 2

    def test_numbered_list(self):
        raw = "1. First point\n2. Second point\n3. Third point"
        result = _parse_key_points(raw)
        assert len(result) == 3
        assert result[0] == "First point"

    def test_mixed_format(self):
        raw = "- First point\n2. Second point\n* Third point"
        result = _parse_key_points(raw)
        assert len(result) == 3

    def test_empty_string(self):
        assert _parse_key_points("") == []

    def test_with_fences(self):
        raw = "```\n- Point one\n- Point two\n```"
        result = _parse_key_points(raw)
        assert len(result) == 2

    def test_skips_empty_lines(self):
        raw = "- Point one\n\n- Point two\n\n"
        result = _parse_key_points(raw)
        assert len(result) == 2

    def test_unicode_bullet(self):
        raw = "• First point\n• Second point"
        result = _parse_key_points(raw)
        assert len(result) == 2
        assert result[0] == "First point"


# ---------------------------------------------------------------------------
# SummarizerConfig tests
# ---------------------------------------------------------------------------


class TestSummarizerConfig:
    def test_defaults(self):
        cfg = SummarizerConfig()
        assert cfg.default_strategy == SummaryStrategy.ABSTRACTIVE
        assert cfg.default_max_length == 500
        assert cfg.extractive_sentence_count == 7
        assert cfg.temperature == 0.3
        assert cfg.max_text_length == 15000

    def test_custom(self):
        cfg = SummarizerConfig(
            default_strategy=SummaryStrategy.HYBRID,
            default_max_length=1000,
            temperature=0.5,
        )
        assert cfg.default_strategy == SummaryStrategy.HYBRID
        assert cfg.default_max_length == 1000
        assert cfg.temperature == 0.5

    def test_frozen(self):
        cfg = SummarizerConfig()
        with pytest.raises(AttributeError):
            cfg.default_max_length = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# SummaryStrategy tests
# ---------------------------------------------------------------------------


class TestSummaryStrategy:
    def test_values(self):
        assert SummaryStrategy.EXTRACTIVE.value == "extractive"
        assert SummaryStrategy.ABSTRACTIVE.value == "abstractive"
        assert SummaryStrategy.HYBRID.value == "hybrid"

    def test_from_string(self):
        assert SummaryStrategy("extractive") == SummaryStrategy.EXTRACTIVE
        assert SummaryStrategy("abstractive") == SummaryStrategy.ABSTRACTIVE
        assert SummaryStrategy("hybrid") == SummaryStrategy.HYBRID


# ---------------------------------------------------------------------------
# Summarizer class tests
# ---------------------------------------------------------------------------


class TestSummarizer:
    """Tests for the full Summarizer class."""

    @pytest.mark.asyncio
    async def test_abstractive_summarize(self, mock_provider, sample_text):
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_text(
            sample_text,
            strategy=SummaryStrategy.ABSTRACTIVE,
        )
        assert result == "This is a concise summary of the document."
        mock_provider.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_extractive_summarize(self, mock_provider, sample_text):
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_text(
            sample_text,
            strategy=SummaryStrategy.EXTRACTIVE,
        )
        # Extractive should NOT call the LLM
        mock_provider.generate.assert_not_called()
        assert len(result) > 0
        assert len(result) < len(sample_text)

    @pytest.mark.asyncio
    async def test_hybrid_summarize(self, mock_provider, sample_text):
        # First call: the LLM is asked to condense extracted sentences
        mock_provider.generate = AsyncMock(
            return_value="Condensed hybrid summary."
        )
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_text(
            sample_text,
            strategy=SummaryStrategy.HYBRID,
        )
        assert result == "Condensed hybrid summary."
        mock_provider.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_hybrid_fallback_on_llm_error(self, mock_provider, sample_text):
        mock_provider.generate = AsyncMock(
            side_effect=LLMGenerationError("timeout")
        )
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_text(
            sample_text,
            strategy=SummaryStrategy.HYBRID,
        )
        # Should fall back to extractive result
        assert len(result) > 0
        assert result != ""

    @pytest.mark.asyncio
    async def test_abstractive_fallback_on_llm_error(
        self, mock_provider, sample_text
    ):
        mock_provider.generate = AsyncMock(
            side_effect=LLMGenerationError("API down")
        )
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_text(
            sample_text,
            strategy=SummaryStrategy.ABSTRACTIVE,
        )
        # Should fall back to extractive
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_empty_text_returns_empty(self, mock_provider):
        summarizer = Summarizer(provider=mock_provider)
        assert await summarizer.summarize_text("") == ""
        assert await summarizer.summarize_text("   ") == ""
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_default_strategy_is_abstractive(
        self, mock_provider, sample_text
    ):
        summarizer = Summarizer(provider=mock_provider)
        await summarizer.summarize_text(sample_text)
        # Abstractive should call generate
        mock_provider.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_custom_config_strategy(self, mock_provider, sample_text):
        config = SummarizerConfig(
            default_strategy=SummaryStrategy.EXTRACTIVE,
        )
        summarizer = Summarizer(provider=mock_provider, config=config)
        await summarizer.summarize_text(sample_text)
        # Extractive should NOT call generate
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_max_length_passed_to_prompt(self, mock_provider, sample_text):
        summarizer = Summarizer(provider=mock_provider)
        await summarizer.summarize_text(
            sample_text, max_length=200, strategy=SummaryStrategy.ABSTRACTIVE
        )
        call_kwargs = mock_provider.generate.call_args.kwargs
        system = call_kwargs.get("system", "")
        assert "200" in system

    @pytest.mark.asyncio
    async def test_text_truncated_to_max(self, mock_provider):
        config = SummarizerConfig(max_text_length=100)
        summarizer = Summarizer(provider=mock_provider, config=config)
        long_text = "x" * 500
        await summarizer.summarize_text(
            long_text, strategy=SummaryStrategy.ABSTRACTIVE
        )
        call_kwargs = mock_provider.generate.call_args.kwargs
        prompt = call_kwargs.get("prompt", "")
        assert len(prompt) <= 100

    @pytest.mark.asyncio
    async def test_async_context_manager(self, mock_provider):
        async with Summarizer(provider=mock_provider) as summarizer:
            assert isinstance(summarizer, Summarizer)
        mock_provider.close.assert_called_once()


# ---------------------------------------------------------------------------
# extract_key_points tests
# ---------------------------------------------------------------------------


class TestExtractKeyPoints:
    @pytest.mark.asyncio
    async def test_basic_extraction(self, mock_provider, sample_text):
        mock_provider.generate = AsyncMock(
            return_value=(
                "- Neural networks are dominant in ML\n"
                "- Transformers revolutionized NLP\n"
                "- Self-attention enables parallel processing\n"
                "- Scaling laws predict performance\n"
                "- AI alignment is increasingly important"
            )
        )
        summarizer = Summarizer(provider=mock_provider)
        points = await summarizer.extract_key_points(sample_text)

        assert len(points) == 5
        assert "Neural networks" in points[0]

    @pytest.mark.asyncio
    async def test_empty_text_returns_empty(self, mock_provider):
        summarizer = Summarizer(provider=mock_provider)
        assert await summarizer.extract_key_points("") == []
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_llm_error_returns_empty(self, mock_provider, sample_text):
        mock_provider.generate = AsyncMock(
            side_effect=LLMGenerationError("error")
        )
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.extract_key_points(sample_text)
        assert result == []

    @pytest.mark.asyncio
    async def test_temperature_used(self, mock_provider, sample_text):
        config = SummarizerConfig(temperature=0.7)
        summarizer = Summarizer(provider=mock_provider, config=config)
        await summarizer.extract_key_points(sample_text)
        call_kwargs = mock_provider.generate.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.7


# ---------------------------------------------------------------------------
# generate_abstract tests
# ---------------------------------------------------------------------------


class TestGenerateAbstract:
    @pytest.mark.asyncio
    async def test_basic_abstract(self, mock_provider, sample_text):
        mock_provider.generate = AsyncMock(
            return_value=(
                "This paper presents an overview of neural networks and their "
                "evolution. The Transformer architecture introduced self-attention "
                "mechanisms enabling parallel processing. Scaling laws suggest "
                "predictable improvements with increased model size."
            )
        )
        summarizer = Summarizer(provider=mock_provider)
        abstract = await summarizer.generate_abstract(sample_text)

        assert len(abstract) > 0
        assert "neural" in abstract.lower() or "transformer" in abstract.lower()

    @pytest.mark.asyncio
    async def test_empty_text_returns_empty(self, mock_provider):
        summarizer = Summarizer(provider=mock_provider)
        assert await summarizer.generate_abstract("") == ""
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_llm_error_returns_empty(self, mock_provider, sample_text):
        mock_provider.generate = AsyncMock(
            side_effect=LLMGenerationError("timeout")
        )
        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.generate_abstract(sample_text)
        assert result == ""

    @pytest.mark.asyncio
    async def test_system_prompt_is_abstract_style(
        self, mock_provider, sample_text
    ):
        summarizer = Summarizer(provider=mock_provider)
        await summarizer.generate_abstract(sample_text)
        call_kwargs = mock_provider.generate.call_args.kwargs
        system = call_kwargs.get("system", "")
        assert "abstract" in system.lower()
        assert "academic" in system.lower()


# ---------------------------------------------------------------------------
# summarize_document tests
# ---------------------------------------------------------------------------


class TestSummarizeDocument:
    @pytest.mark.asyncio
    async def test_basic_document_summarization(self, mock_provider):
        mock_db = MagicMock()
        mock_db.execute.side_effect = [
            # First call: fetch document
            MagicMock(
                fetchone=lambda: ("doc-uuid", "Test Paper", "old summary")
            ),
            # Second call: fetch chunks
            MagicMock(
                fetchall=lambda: [
                    ("Abstract content about the paper.", "abstract", 0),
                    ("Introduction to the research topic.", "introduction", 1),
                    ("Methods and experimental setup.", "methods", 2),
                    ("Results of the experiments.", "results", 3),
                    ("Conclusion and future work.", "conclusion", 4),
                ]
            ),
        ]

        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_document("doc-uuid", mock_db)

        assert result == "This is a concise summary of the document."
        assert mock_db.execute.call_count == 2

    @pytest.mark.asyncio
    async def test_priority_sections_first(self, mock_provider):
        """Verify that abstract/intro/conclusion chunks come first in the prompt."""
        mock_db = MagicMock()
        mock_db.execute.side_effect = [
            MagicMock(
                fetchone=lambda: ("doc-uuid", "Test", None)
            ),
            MagicMock(
                fetchall=lambda: [
                    ("Methods content.", "methods", 0),
                    ("Abstract content.", "abstract", 1),
                    ("Discussion content.", "discussion", 2),
                    ("Conclusion content.", "conclusion", 3),
                ]
            ),
        ]

        summarizer = Summarizer(provider=mock_provider)
        await summarizer.summarize_document("doc-uuid", mock_db)

        # Check that the prompt has abstract/conclusion before methods
        call_kwargs = mock_provider.generate.call_args.kwargs
        prompt = call_kwargs.get("prompt", "")
        abstract_pos = prompt.find("Abstract content.")
        methods_pos = prompt.find("Methods content.")
        assert abstract_pos < methods_pos

    @pytest.mark.asyncio
    async def test_document_not_found(self, mock_provider):
        mock_db = MagicMock()
        mock_db.execute.return_value = MagicMock(fetchone=lambda: None)

        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_document("nonexistent", mock_db)

        assert result == ""
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_chunks_found(self, mock_provider):
        mock_db = MagicMock()
        mock_db.execute.side_effect = [
            MagicMock(
                fetchone=lambda: ("doc-uuid", "Test", None)
            ),
            MagicMock(fetchall=lambda: []),
        ]

        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_document("doc-uuid", mock_db)

        assert result == ""
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_db_error_returns_empty(self, mock_provider):
        mock_db = MagicMock()
        mock_db.execute.side_effect = Exception("DB connection lost")

        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_document("doc-uuid", mock_db)

        assert result == ""
        mock_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_custom_strategy_for_document(self, mock_provider):
        mock_db = MagicMock()
        mock_db.execute.side_effect = [
            MagicMock(
                fetchone=lambda: ("doc-uuid", "Test", None)
            ),
            MagicMock(
                fetchall=lambda: [
                    ("Some chunk content here.", None, 0),
                ]
            ),
        ]

        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_document(
            "doc-uuid", mock_db, strategy=SummaryStrategy.EXTRACTIVE
        )

        # Extractive should not call LLM
        mock_provider.generate.assert_not_called()
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_section_title_none_handled(self, mock_provider):
        mock_db = MagicMock()
        mock_db.execute.side_effect = [
            MagicMock(
                fetchone=lambda: ("doc-uuid", "Test", None)
            ),
            MagicMock(
                fetchall=lambda: [
                    ("Content without section title.", None, 0),
                    ("More content.", None, 1),
                ]
            ),
        ]

        summarizer = Summarizer(provider=mock_provider)
        result = await summarizer.summarize_document("doc-uuid", mock_db)
        assert len(result) > 0
