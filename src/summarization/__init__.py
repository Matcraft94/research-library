"""Summarization module for research-library.

Provides automatic summarization of academic documents using
extractive, abstractive, and hybrid strategies backed by the
configured LLM provider.

Quick start::

    from research_library.core.llm import get_provider
    from research_library.summarization import Summarizer

    provider = get_provider({"provider": "ollama", "model": "llama3.2"})
    summarizer = Summarizer(provider=provider)

    async with summarizer:
        summary = await summarizer.summarize_text(long_text)
        bullets = await summarizer.extract_key_points(long_text)
        abstract = await summarizer.generate_abstract(long_text)
"""

from src.summarization.summarizer import Summarizer, SummaryStrategy

__all__ = [
    "Summarizer",
    "SummaryStrategy",
]
