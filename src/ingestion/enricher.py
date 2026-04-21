"""LLM-based metadata enrichment for indexed documents.

Uses the configured LLM provider to extract structured metadata from
document text: title, authors, year, summary, tags, topics, difficulty,
and language.

Usage::

    from research_library.ingestion.enricher import enrich_document

    metadata = await enrich_document(
        text=document_full_text,
        provider=llm_provider,
    )
    # metadata = {"title": ..., "authors": [...], "year": ..., ...}
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from src.core.cache import Cache
from src.core.llm.base import BaseLLMProvider, LLMError
from src.core.models import Difficulty
from src.core.prompts import METADATA_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnrichmentConfig:
    """Configuration for document enrichment.

    Attributes:
        max_text_length: Maximum characters of document text to send
            to the LLM for metadata extraction.
        extract_concepts: Whether to also extract key concepts.
        concept_count: Number of concepts to extract (if enabled).
    """

    max_text_length: int = 15000
    extract_concepts: bool = True
    concept_count: int = 10


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# Use centralized prompt from src.core.prompts
_METADATA_SYSTEM_PROMPT = METADATA_EXTRACTION_PROMPT

_CONCEPT_SYSTEM_PROMPT_TEMPLATE = """\
Given the following document summary and key passages, list the {count} most \
important concepts or ideas discussed. For each concept, provide a 1-sentence \
definition.

Respond ONLY with valid JSON — no markdown fences, no commentary.

Format:
{{
  "concepts": [
    {{"name": "concept name", "definition": "one sentence definition"}}
  ]
}}
"""


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences around JSON if present."""
    # Match ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_metadata_response(raw: str) -> dict[str, Any]:
    """Parse the LLM response into a metadata dict.

    Handles common issues:
    - Markdown code fences around JSON
    - Extra whitespace or newlines
    - Partial JSON (missing fields get defaults)

    Returns:
        Dict with keys: title, authors, year, summary, tags, topics,
        difficulty, language.
    """
    cleaned = _strip_json_fences(raw)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Failed to parse enrichment JSON response: %s", raw[:200])
        return _default_metadata()

    if not isinstance(data, dict):
        logger.warning("Enrichment response is not a dict: %s", type(data))
        return _default_metadata()

    # Normalize and validate each field
    result: dict[str, Any] = {}

    # title
    result["title"] = _extract_string(data, "title")

    # authors
    result["authors"] = _extract_string_list(data, "authors")

    # year
    result["year"] = _extract_int(data, "year")

    # summary
    result["summary"] = _extract_string(data, "summary")

    # tags
    result["tags"] = _extract_string_list(data, "tags")

    # topics
    result["topics"] = _extract_string_list(data, "topics")

    # difficulty
    result["difficulty"] = _extract_difficulty(data.get("difficulty"))

    # language
    result["language"] = _extract_language(data.get("language"))

    # concepts (extracted in single LLM call)
    concepts = data.get("concepts")
    if isinstance(concepts, list):
        result["concepts"] = [
            {"name": str(c["name"]).strip(), "definition": str(c.get("definition", "")).strip()}
            for c in concepts
            if isinstance(c, dict) and "name" in c and str(c["name"]).strip()
        ]
    else:
        result["concepts"] = []

    return result


def _default_metadata() -> dict[str, Any]:
    """Return a default/empty metadata dict."""
    return {
        "title": None,
        "authors": [],
        "year": None,
        "summary": None,
        "tags": [],
        "topics": [],
        "difficulty": None,
        "language": "en",
        "concepts": [],
    }


def _extract_string(data: dict, key: str) -> str | None:
    """Extract a string value or None."""
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _extract_string_list(data: dict, key: str) -> list[str]:
    """Extract a list of strings."""
    val = data.get(key, [])
    if not isinstance(val, list):
        if isinstance(val, str):
            # Comma-separated string?
            return [v.strip() for v in val.split(",") if v.strip()]
        return []
    return [str(v).strip() for v in val if v and str(v).strip()]


def _extract_int(data: dict[str, Any], key: str) -> int | None:
    """Extract an integer value from a dict key or None."""
    val = data.get(key)
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _extract_difficulty(val: Any) -> str | None:
    """Extract and validate a difficulty level."""
    if val is None:
        return None
    val_str = str(val).lower().strip()
    try:
        return Difficulty(val_str).value
    except ValueError:
        # Common aliases
        aliases = {
            "beginner": "introductory",
            "basic": "introductory",
            "intermediate": "intermediate",
            "advanced": "advanced",
            "expert": "advanced",
        }
        return aliases.get(val_str)


def _extract_language(val: Any) -> str:
    """Extract and validate a language code."""
    if val is None:
        return "en"
    val_str = str(val).strip().lower()
    if len(val_str) == 2 and val_str.isalpha():
        return val_str
    # Common language name → code mapping
    lang_map = {
        "english": "en",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "portuguese": "pt",
        "chinese": "zh",
        "japanese": "ja",
        "korean": "ko",
        "italian": "it",
        "russian": "ru",
    }
    return lang_map.get(val_str, "en")


def _parse_concept_response(raw: str) -> list[dict[str, str]]:
    """Parse the concept extraction response."""
    cleaned = _strip_json_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Failed to parse concept JSON: %s", raw[:200])
        return []

    if not isinstance(data, dict) or "concepts" not in data:
        return []

    concepts = data["concepts"]
    if not isinstance(concepts, list):
        return []

    result = []
    for c in concepts:
        if isinstance(c, dict) and "name" in c:
            result.append({
                "name": str(c["name"]).strip(),
                "definition": str(c.get("definition", "")).strip(),
            })
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def enrich_document(
    text: str,
    provider: BaseLLMProvider,
    *,
    config: EnrichmentConfig | None = None,
    cache: Cache | None = None,
    cache_ttl: int = 86400,  # 24 hours for enrichment
) -> dict[str, Any]:
    """Extract metadata from document text using an LLM.

    Takes the first *max_text_length* characters of the text and asks
    the LLM to extract structured metadata.

    Args:
        text: Full extracted text of the document.
        provider: An initialized LLM provider.
        config: Enrichment configuration.

    Returns:
        Dict with keys: title, authors, year, summary, tags, topics,
        difficulty, language.  Values are defaults if enrichment fails.

    Example::

        metadata = await enrich_document(
            text=result.full_text,
            provider=my_llm_provider,
        )
    """
    cfg = config or EnrichmentConfig()

    # Check cache first
    if cache is not None:
        cache_key = Cache.make_key(
            "enrich", Cache.hash_text(text), f"max={cfg.max_text_length}"
        )
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit for enrichment")
            return cached

    # Calculate template overhead to ensure total prompt stays within limit
    template_overhead = len(_METADATA_SYSTEM_PROMPT.format(text="", concept_count=cfg.concept_count))
    max_text = max(0, cfg.max_text_length - template_overhead)

    # Truncate text for the prompt
    snippet = text[:max_text] if len(text) > max_text else text

    if not snippet.strip():
        logger.warning("Empty text provided for enrichment")
        return _default_metadata()

    prompt = _METADATA_SYSTEM_PROMPT.format(text=snippet, concept_count=cfg.concept_count)
    try:
        raw_response = await provider.generate(
            prompt=prompt,
            system=None,
            temperature=0.1,  # Low temperature for extraction
        )
    except LLMError as exc:
        logger.error("LLM enrichment failed: %s", exc)
        return _default_metadata()

    metadata = _parse_metadata_response(raw_response)

    logger.info(
        "Enriched document: title=%r, language=%s, difficulty=%s",
        metadata.get("title"),
        metadata.get("language"),
        metadata.get("difficulty"),
    )

    # Store in cache
    if cache is not None:
        cache.set(cache_key, metadata, ttl=cache_ttl)

    return metadata


async def _extract_concepts(
    text: str,
    summary: str,
    provider: BaseLLMProvider,
    count: int = 10,
) -> list[dict[str, str]]:
    """Extract key concepts from the document using the LLM.

    Args:
        text: Document text snippet.
        summary: Previously extracted summary.
        provider: LLM provider.
        count: Number of concepts to extract.

    Returns:
        List of dicts with ``name`` and ``definition`` keys.
    """
    prompt = (
        f"Document summary:\n{summary}\n\n"
        f"Key passages:\n{text[:5000]}\n\n"
        f"Extract the {count} most important concepts."
    )

    system = _CONCEPT_SYSTEM_PROMPT_TEMPLATE.format(count=count)

    try:
        raw = await provider.generate(
            prompt=prompt,
            system=system,
            temperature=0.1,
        )
    except LLMError:
        return []

    return _parse_concept_response(raw)
