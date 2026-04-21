"""Automatic document summarization for research-library.

Provides the :class:`Summarizer` class that generates summaries using
three strategies:

- **Extractive** – selects the most important sentences using word-frequency
  and positional scoring. No LLM calls required.
- **Abstractive** – delegates to the configured LLM to generate a condensed
  summary in its own words (default strategy).
- **Hybrid** – runs extractive first to pick key sentences, then asks the
  LLM to condense those sentences into a coherent summary.

Integration
-----------
:class:`Summarizer` accepts a :class:`BaseLLMProvider` from
:mod:`research_library.core.llm` and an optional
:class:`~research_library.core.database.Database` for document-level
operations.

Usage::

    from research_library.core.llm import get_provider
    from research_library.summarization.summarizer import Summarizer

    provider = get_provider({"provider": "ollama", "model": "llama3.2"})
    summarizer = Summarizer(provider=provider)

    async with summarizer:
        # Summarise arbitrary text
        summary = await summarizer.summarize_text(text, max_length=500)

        # Summarise a document stored in the database
        summary = await summarizer.summarize_document(doc_id, db)

        # Extract bullet points
        bullets = await summarizer.extract_key_points(text)

        # Generate a paper-style abstract
        abstract = await summarizer.generate_abstract(text)
"""

from __future__ import annotations

import enum
import logging
import math
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from src.core.cache import Cache
from src.core.llm.base import BaseLLMProvider, LLMError
from src.core.models import Chunk, Document
from src.core.prompts import (
    SUMMARIZE_PROMPT,
    KEY_POINTS_PROMPT,
    ABSTRACT_PROMPT,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Strategy enum
# ---------------------------------------------------------------------------


class SummaryStrategy(str, enum.Enum):
    """Summarization strategy."""

    EXTRACTIVE = "extractive"
    ABSTRACTIVE = "abstractive"
    HYBRID = "hybrid"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SummarizerConfig:
    """Configuration for the :class:`Summarizer`.

    Attributes:
        default_strategy: Strategy used when none is specified.
        default_max_length: Target maximum length (characters) for summaries.
        extractive_sentence_count: Number of sentences to select in
            extractive mode.
        temperature: LLM sampling temperature for generation tasks.
        max_text_length: Maximum characters of input text sent to the LLM.
            Longer inputs are truncated.
    """

    default_strategy: SummaryStrategy = SummaryStrategy.ABSTRACTIVE
    default_max_length: int = 500
    extractive_sentence_count: int = 7
    temperature: float = 0.3
    max_text_length: int = 15000


# ---------------------------------------------------------------------------
# Prompt templates (imported from src.core.prompts)
# ---------------------------------------------------------------------------

# Re-export centralized prompts for backward compatibility
_SUMMARIZE_SYSTEM_PROMPT = SUMMARIZE_PROMPT
_KEY_POINTS_SYSTEM_PROMPT = KEY_POINTS_PROMPT
_ABSTRACT_SYSTEM_PROMPT = ABSTRACT_PROMPT


# ---------------------------------------------------------------------------
# Extractive helpers
# ---------------------------------------------------------------------------


def _split_sentences(text: str) -> list[str]:
    """Split *text* into sentences.

    Handles common abbreviations to avoid premature splits.
    """
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text.strip())

    # Simple sentence splitter that respects common abbreviations
    # Split on '.', '!', '?' followed by whitespace and uppercase
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑÜ])", text)

    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if len(part) > 15:  # skip very short fragments
            sentences.append(part)

    return sentences


def _compute_word_frequencies(text: str) -> dict[str, float]:
    """Return normalised word frequencies for *text*."""
    words = re.findall(r"\b[a-záéíóúñü]{3,}\b", text.lower())
    if not words:
        return {}

    freq: dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    max_freq = max(freq.values())
    if max_freq == 0:
        return {}

    return {w: f / max_freq for w, f in freq.items()}


def _score_sentence(
    sentence: str,
    word_freq: dict[str, float],
    position: int,
    total: int,
) -> float:
    """Score a single sentence based on word frequency and position.

    Scoring:
    - Word-frequency score (sum of normalised frequencies)
    - Position bonus (first and last sentences rank higher)
    - Length penalty (very short or very long sentences score lower)
    """
    # Word frequency score
    words = re.findall(r"\b[a-záéíóúñü]{3,}\b", sentence.lower())
    if not words:
        return 0.0

    freq_score = sum(word_freq.get(w, 0.0) for w in words) / len(words)

    # Position bonus: first 20% and last 10% get a boost
    relative_pos = position / max(total - 1, 1)
    position_bonus = 0.0
    if relative_pos <= 0.2:
        position_bonus = 0.3 * (1.0 - relative_pos / 0.2)
    elif relative_pos >= 0.9:
        position_bonus = 0.15

    # Length penalty: prefer sentences between 20-300 characters
    length = len(sentence)
    if length < 20:
        length_factor = length / 20.0
    elif length > 300:
        length_factor = max(0.5, 300.0 / length)
    else:
        length_factor = 1.0

    return (freq_score + position_bonus) * length_factor


def extractive_summarize(
    text: str,
    *,
    sentence_count: int = 7,
) -> str:
    """Select the *sentence_count* most important sentences from *text*.

    Sentences are scored by word frequency, positional importance, and
    length. The selected sentences are returned **in their original order**
    to preserve coherence.

    Args:
        text: Source text to summarise.
        sentence_count: Number of sentences to select.

    Returns:
        Extractive summary (selected sentences joined with spaces).
    """
    sentences = _split_sentences(text)
    if len(sentences) <= sentence_count:
        return text

    word_freq = _compute_word_frequencies(text)
    total = len(sentences)

    scored = [
        (i, _score_sentence(s, word_freq, i, total))
        for i, s in enumerate(sentences)
    ]

    # Select top-N by score
    scored.sort(key=lambda x: x[1], reverse=True)
    top_indices = sorted(i for i, _ in scored[:sentence_count])

    return " ".join(sentences[i] for i in top_indices)


# ---------------------------------------------------------------------------
# Response cleaning
# ---------------------------------------------------------------------------


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences around JSON if present."""
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _clean_llm_response(text: str) -> str:
    """Normalise an LLM text response.

    Strips code fences and leading/trailing whitespace.
    """
    cleaned = _strip_json_fences(text)
    # Remove any leading/trailing quotes the LLM might add
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] == '"':
        cleaned = cleaned[1:-1]
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Summarizer class
# ---------------------------------------------------------------------------


class Summarizer:
    """Automatic document summarizer backed by an LLM provider.

    Parameters
    ----------
    provider:
        An initialised :class:`BaseLLMProvider` used for abstractive and
        hybrid strategies.
    config:
        Optional configuration. Uses defaults when not provided.

    Usage::

        from research_library.core.llm import get_provider
        from research_library.summarization import Summarizer

        provider = get_provider({"provider": "ollama", "model": "llama3.2"})
        summarizer = Summarizer(provider=provider)

        async with summarizer:
            summary = await summarizer.summarize_text(text)
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        *,
        config: SummarizerConfig | None = None,
        cache: Cache | None = None,
    ) -> None:
        self._provider = provider
        self._config = config or SummarizerConfig()
        self._cache = cache
        self._cache_ttl = 86400  # 24 hours for summaries
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Summarizer:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._provider.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def summarize_text(
        self,
        text: str,
        *,
        max_length: int | None = None,
        strategy: SummaryStrategy | None = None,
    ) -> str:
        """Generate a summary of arbitrary text.

        Args:
            text: Source text to summarise.
            max_length: Target maximum length in characters.
            strategy: Summarization strategy. Uses the configured default
                when ``None``.

        Returns:
            Condensed summary string.
        """
        if not text or not text.strip():
            return ""

        strat = strategy or self._config.default_strategy
        target_length = max_length or self._config.default_max_length

        # Check cache for abstractive/hybrid strategies
        if self._cache is not None and strat != SummaryStrategy.EXTRACTIVE:
            cache_key = Cache.make_key(
                "summary", strat.value, f"len={target_length}",
                Cache.hash_text(text)
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._logger.debug("Cache hit for summary")
                return cached

            result = await self._generate_summary(text, target_length, strat)
            self._cache.set(cache_key, result, ttl=self._cache_ttl)
            return result

        if strat == SummaryStrategy.EXTRACTIVE:
            # Determine sentence count from target length
            # Heuristic: ~80 chars per sentence
            sent_count = max(3, min(15, target_length // 80))
            return extractive_summarize(
                text,
                sentence_count=sent_count,
            )

        if strat == SummaryStrategy.ABSTRACTIVE:
            return await self._abstractive_summarize(text, target_length)

        # Hybrid
        return await self._hybrid_summarize(text, target_length)

    async def summarize_document(
        self,
        doc_id: str,
        db: Any,
        *,
        strategy: SummaryStrategy | None = None,
        max_length: int | None = None,
    ) -> str:
        """Generate a summary for a document stored in the database.

        Fetches the document metadata and its chunks, concatenates chunk
        content (prioritising abstract, introduction, and conclusion
        sections), and passes the combined text to :meth:`summarize_text`.

        Args:
            doc_id: UUID of the target document.
            db: :class:`~research_library.core.database.Database` instance.
            strategy: Summarization strategy override.
            max_length: Target maximum length in characters.

        Returns:
            Generated summary string. Returns an empty string if the
            document or its chunks are not found.
        """
        # Fetch document metadata
        try:
            doc_row = db.execute(
                "SELECT id, title, summary FROM documents WHERE id = ?",
                [doc_id],
            ).fetchone()
        except sqlite3.Error:
            self._logger.error("Failed to fetch document %s", doc_id)
            return ""

        if doc_row is None:
            self._logger.warning("Document not found: %s", doc_id)
            return ""

        # Fetch chunks, prioritising key sections
        try:
            rows = db.execute(
                "SELECT content, section_title, chunk_index FROM chunks "
                "WHERE document_id = ? ORDER BY chunk_index",
                [doc_id],
            ).fetchall()
        except sqlite3.Error:
            self._logger.error("Failed to fetch chunks for document %s", doc_id)
            return ""

        if not rows:
            self._logger.warning("No chunks found for document %s", doc_id)
            return ""

        # Prioritise key sections: abstract, intro, conclusion first
        priority_keywords = [
            "abstract",
            "introduction",
            "conclusion",
            "summary",
            "results",
        ]

        priority_chunks: list[str] = []
        other_chunks: list[str] = []

        for row in rows:
            content = row[0] if isinstance(row[0], str) else str(row[0])
            section = (row[1] or "").lower() if len(row) > 1 else ""

            is_priority = any(kw in section for kw in priority_keywords)
            if is_priority:
                priority_chunks.append(content)
            else:
                other_chunks.append(content)

        # Combine: priority first, then the rest
        combined = "\n\n".join(priority_chunks + other_chunks)

        # Check cache for document-level summaries
        if self._cache is not None:
            cache_key = Cache.make_key(
                "summary_doc", doc_id, strat.value if strategy else "default",
                f"len={max_length or self._config.default_max_length}"
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._logger.debug("Cache hit for document summary")
                return cached

        result = await self.summarize_text(
            combined,
            max_length=max_length,
            strategy=strategy,
        )

        if self._cache is not None:
            self._cache.set(cache_key, result, ttl=self._cache_ttl)

        return result

    async def extract_key_points(self, text: str) -> list[str]:
        """Extract key points from text as a list of bullet strings.

        Uses the LLM to identify and phrase the most important points.

        Args:
            text: Source text.

        Returns:
            List of key-point strings. Returns an empty list on failure.
        """
        if not text or not text.strip():
            return []

        snippet = text[: self._config.max_text_length]

        prompt = KEY_POINTS_PROMPT.format(text=snippet)
        try:
            raw = await self._provider.generate(
                prompt=prompt,
                system=None,
                temperature=self._config.temperature,
            )
        except LLMError as exc:
            self._logger.error("Key-point extraction failed: %s", exc)
            return []

        return self._parse_key_points(raw)

    async def generate_abstract(self, text: str) -> str:
        """Generate a paper-style abstract from document text.

        Args:
            text: Full text (or a substantial portion) of the paper.

        Returns:
            Abstract string (typically 150-300 words).
        """
        if not text or not text.strip():
            return ""

        snippet = text[: self._config.max_text_length]

        prompt = ABSTRACT_PROMPT.format(text=snippet)
        try:
            raw = await self._provider.generate(
                prompt=prompt,
                system=None,
                temperature=self._config.temperature,
            )
        except LLMError as exc:
            self._logger.error("Abstract generation failed: %s", exc)
            return ""

        return _clean_llm_response(raw)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _abstractive_summarize(
        self,
        text: str,
        max_length: int,
    ) -> str:
        """Generate an abstractive summary using the LLM."""
        snippet = text[: self._config.max_text_length]

        prompt = SUMMARIZE_PROMPT.format(text=snippet, max_length=max_length)

        try:
            raw = await self._provider.generate(
                prompt=prompt,
                system=None,
                temperature=self._config.temperature,
            )
        except LLMError as exc:
            self._logger.error("Abstractive summarization failed: %s", exc)
            # Fallback to extractive
            self._logger.info("Falling back to extractive summarization")
            sent_count = max(3, min(15, max_length // 80))
            return extractive_summarize(text, sentence_count=sent_count)

        return _clean_llm_response(raw)

    async def _hybrid_summarize(
        self,
        text: str,
        max_length: int,
    ) -> str:
        """Run extractive → abstractive pipeline."""
        # Step 1: Extract key sentences
        sent_count = self._config.extractive_sentence_count
        extracted = extractive_summarize(text, sentence_count=sent_count)

        if not extracted.strip():
            return ""

        # Step 2: Ask LLM to condense the extracted sentences
        snippet = extracted[: self._config.max_text_length]
        prompt = SUMMARIZE_PROMPT.format(text=snippet, max_length=max_length)

        try:
            raw = await self._provider.generate(
                prompt=prompt,
                system=None,
                temperature=self._config.temperature,
            )
        except LLMError as exc:
            self._logger.error("Hybrid summarization failed: %s", exc)
            # Return the extractive result as fallback
            return extracted

        return _clean_llm_response(raw)

    @staticmethod
    def _parse_key_points(raw: str) -> list[str]:
        """Parse LLM response into a list of key-point strings.

        Handles common formats:
        - ``- point text``
        - ``* point text``
        - ``1. point text``
        - Plain lines (one point per line)
        """
        cleaned = _clean_llm_response(raw)
        if not cleaned:
            return []

        lines = cleaned.strip().split("\n")
        points: list[str] = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Strip bullet prefixes: "- ", "* ", "• ", "1. ", etc.
            stripped = re.sub(r"^[-*•]\s*", "", line)
            stripped = re.sub(r"^\d+\.\s*", "", stripped)

            if stripped:
                points.append(stripped)

        return points
