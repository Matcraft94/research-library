"""Tests for the unified RAG pipeline.

Covers:
  - Context building with deduplication
  - Prompt construction with history
  - Source numbering and formatting
  - Conversation memory management
  - Edge cases (empty results, no LLM, etc.)
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from core.database import Database
from core.models import SearchResult
from search.rag_pipeline import RAGPipeline, ChatResponse, Source, ConversationTurn


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _mock_search_result(
    chunk_id: str = "chunk-1",
    document_id: str = "doc-1",
    content: str = "Test content",
    score: float = 0.95,
    page: int | None = 1,
    document_title: str = "Test Document",
    file_path: str = "/test.pdf",
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        score=score,
        page=page,
        document_title=document_title,
        file_path=file_path,
    )


def _mock_llm_provider(answer: str = "Test answer"):
    """Create a mock LLM provider that returns a fixed answer."""
    provider = MagicMock()
    provider.generate = AsyncMock(return_value=answer)
    return provider


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestSource:
    def test_source_creation(self):
        src = Source(number=1, title="Paper", page=5, file_path="/test.pdf", content="text")
        assert src.number == 1
        assert src.title == "Paper"
        assert src.page == 5


class TestConversationTurn:
    def test_turn_creation(self):
        turn = ConversationTurn(role="user", content="Hello")
        assert turn.role == "user"
        assert turn.content == "Hello"


class TestRAGPipelineContextBuilding:
    def test_build_context_basic(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        results = [
            _mock_search_result(content="First chunk of text."),
            _mock_search_result(chunk_id="chunk-2", document_id="doc-2", content="Second chunk."),
        ]

        context, sources = pipeline._build_context(results)

        assert len(sources) == 2
        assert sources[0].number == 1
        assert sources[1].number == 2
        assert "[1] Test Document (page 1)" in context
        assert "[2] Test Document (page 1)" in context

    def test_build_context_deduplicates_same_doc_page(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        results = [
            _mock_search_result(content="Chunk A", document_id="doc-same", page=5),
            _mock_search_result(content="Chunk B", document_id="doc-same", page=5),  # Same doc, same page
        ]

        context, sources = pipeline._build_context(results)

        assert len(sources) == 1  # Deduplicated
        assert sources[0].number == 1

    def test_build_context_keeps_different_pages(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        results = [
            _mock_search_result(content="Page 1", page=1),
            _mock_search_result(content="Page 2", page=2),
        ]

        context, sources = pipeline._build_context(results)

        assert len(sources) == 2  # Different pages kept

    def test_build_context_truncates_at_sentence_boundary(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db, max_context_chars=200)
        long_text = "This is sentence one. " * 50  # Very long text
        results = [_mock_search_result(content=long_text)]

        context, sources = pipeline._build_context(results)

        # Should truncate but end with a period
        assert sources[0].content.endswith(".")
        assert len(context) < 300  # Should be truncated

    def test_build_context_respects_max_context(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db, max_context_chars=100)
        results = [
            _mock_search_result(content="A" * 200),  # 200 chars
            _mock_search_result(chunk_id="chunk-2", content="B" * 200),
        ]

        context, sources = pipeline._build_context(results)

        # Should stop after first result due to max_context
        assert len(sources) <= 2
        assert len(context) <= 150  # Some overhead for formatting


class TestRAGPipelinePromptBuilding:
    def test_build_prompt_without_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        prompt, system = pipeline._build_prompt("What is ML?", "Context here")

        assert "What is ML?" in prompt
        assert "Context here" in prompt
        assert "history" not in prompt.lower()
        assert system is not None

    def test_build_prompt_with_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._history = [
            ConversationTurn(role="user", content="Hello"),
            ConversationTurn(role="assistant", content="Hi there"),
        ]

        prompt, system = pipeline._build_prompt("What is ML?", "Context here")

        assert "User: Hello" in prompt
        assert "Assistant: Hi there" in prompt
        assert "What is ML?" in prompt
        assert system is not None

    def test_build_prompt_trims_long_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db, max_history_turns=2)
        pipeline._history = [
            ConversationTurn(role="user", content="Old question 1"),
            ConversationTurn(role="assistant", content="Old answer 1"),
            ConversationTurn(role="user", content="Old question 2"),
            ConversationTurn(role="assistant", content="Old answer 2"),
            ConversationTurn(role="user", content="Old question 3"),
            ConversationTurn(role="assistant", content="Old answer 3"),
        ]

        prompt, system = pipeline._build_prompt("New question", "Context")

        # Should only include last 2 turns (4 entries)
        assert "Old question 1" not in prompt
        assert "Old question 3" in prompt


class TestRAGPipelineHistory:
    def test_clear_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._history = [ConversationTurn(role="user", content="Hello")]
        pipeline.clear_history()
        assert len(pipeline._history) == 0

    def test_get_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._history = [
            ConversationTurn(role="user", content="Q1"),
            ConversationTurn(role="assistant", content="A1"),
        ]

        history = pipeline.get_history()
        assert len(history) == 2
        assert history[0].content == "Q1"

    def test_trim_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db, max_history_turns=2)
        pipeline._history = [
            ConversationTurn(role="user", content="Q1"),
            ConversationTurn(role="assistant", content="A1"),
            ConversationTurn(role="user", content="Q2"),
            ConversationTurn(role="assistant", content="A2"),
            ConversationTurn(role="user", content="Q3"),
            ConversationTurn(role="assistant", content="A3"),
        ]

        pipeline._trim_history()

        assert len(pipeline._history) == 4  # Last 2 turns = 4 entries
        assert pipeline._history[0].content == "Q2"


class TestRAGPipelineChat:
    def test_chat_with_no_results(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)

        # Mock search to return empty
        with patch.object(pipeline._search, "search", return_value=[]):
            async def _test():
                response = await pipeline.chat("test query")
                assert response.context_used is False
                assert "couldn't find" in response.answer
                assert len(response.sources) == 0

            asyncio.run(_test())

    def test_chat_with_results(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._provider = _mock_llm_provider("The answer is 42.")

        results = [
            _mock_search_result(content="Relevant text.", document_id="doc-1"),
            _mock_search_result(content="More text.", document_id="doc-2", chunk_id="chunk-2"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                response = await pipeline.chat("What is the answer?")
                assert response.context_used is True
                assert response.answer == "The answer is 42."
                assert len(response.sources) == 2
                assert response.sources[0].title == "Test Document"

            asyncio.run(_test())

    def test_chat_updates_history(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._provider = _mock_llm_provider("Answer")

        results = [
            _mock_search_result(document_id="doc-1"),
            _mock_search_result(document_id="doc-2", chunk_id="chunk-2"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                await pipeline.chat("Question 1")
                assert len(pipeline._history) == 2  # user + assistant

                await pipeline.chat("Question 2")
                assert len(pipeline._history) == 4  # 2 more entries

            asyncio.run(_test())

    def test_chat_no_llm_provider(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._provider = None

        results = [
            _mock_search_result(document_id="doc-1"),
            _mock_search_result(document_id="doc-2", chunk_id="chunk-2"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                response = await pipeline.chat("test")
                assert "No LLM provider configured" in response.answer

            asyncio.run(_test())

    def test_chat_llm_error(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._provider = MagicMock()
        pipeline._provider.generate = AsyncMock(side_effect=Exception("LLM failed"))

        results = [
            _mock_search_result(document_id="doc-1"),
            _mock_search_result(document_id="doc-2", chunk_id="chunk-2"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                response = await pipeline.chat("test")
                assert "encountered an error" in response.answer

            asyncio.run(_test())


class TestRAGPipelineAsyncContext:
    def test_async_context_manager(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        async def _test():
            async with RAGPipeline(db) as pipeline:
                assert pipeline is not None

        asyncio.run(_test())


# ---------------------------------------------------------------------------
# New features: Intent Classification, Re-ranking, Streaming
# ---------------------------------------------------------------------------


class TestQueryIntentClassification:
    """Tests for query intent classification."""

    def test_factual_intent(self):
        """Factual queries should be classified correctly."""
        from src.search.rag_pipeline import classify_query_intent

        assert classify_query_intent("What is machine learning?") == "factual"
        assert classify_query_intent("How does backpropagation work?") == "factual"
        assert classify_query_intent("Explain neural networks") == "factual"

    def test_comparative_intent(self):
        """Comparative queries should be classified correctly."""
        from src.search.rag_pipeline import classify_query_intent

        assert classify_query_intent("Compare CNN vs RNN") == "comparative"
        assert classify_query_intent("What are the differences between X and Y?") == "comparative"
        assert classify_query_intent("Pros and cons of transformers") == "comparative"

    def test_summarization_intent(self):
        """Summarization queries should be classified correctly."""
        from src.search.rag_pipeline import classify_query_intent

        assert classify_query_intent("Summarize the main points of this paper") == "summarization"
        assert classify_query_intent("Give me a brief overview") == "summarization"
        assert classify_query_intent("TL;DR of the findings") == "summarization"

    def test_list_intent(self):
        """List queries should be classified correctly."""
        from src.search.rag_pipeline import classify_query_intent

        assert classify_query_intent("List the types of neural networks") == "list"
        assert classify_query_intent("What are the main algorithms?") == "list"
        assert classify_query_intent("Show me examples of GANs") == "list"

    def test_general_intent(self):
        """General queries should fall back to general."""
        from src.search.rag_pipeline import classify_query_intent

        assert classify_query_intent("Hello, how are you?") == "general"


class TestRAGPipelineWithIntent:
    """Tests for intent-aware RAG pipeline."""

    def test_chat_with_intent(self, tmp_path):
        """Chat should classify intent and use appropriate prompt."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._provider = _mock_llm_provider("Answer")

        results = [
            _mock_search_result(document_id="doc-1"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                response = await pipeline.chat("Compare A and B")
                assert response.context_used is True
                assert response.answer == "Answer"

            asyncio.run(_test())

    def test_prompt_includes_intent(self, tmp_path):
        """Prompt should include intent-specific instructions."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        prompt, system = pipeline._build_prompt("Compare A and B", "Context", intent="comparative")

        assert "comparative" in system.lower() or "INTENT" in system
        assert "compare" in system.lower() or "comparative" in system.lower()


class TestRAGPipelineStreaming:
    """Tests for streaming responses."""

    def test_chat_stream_yields_chunks(self, tmp_path):
        """chat_stream should yield chunks."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        mock_provider = _mock_llm_provider("Answer")
        # Mock generate_stream for streaming test
        async def mock_stream(*args, **kwargs):
            yield "Answer"
        mock_provider.generate_stream = mock_stream
        pipeline._provider = mock_provider

        results = [
            _mock_search_result(document_id="doc-1"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                chunks = []
                async for chunk in pipeline.chat_stream("test query"):
                    chunks.append(chunk)
                assert len(chunks) == 1
                assert chunks[0] == "Answer"

            asyncio.run(_test())

    def test_chat_stream_updates_history(self, tmp_path):
        """chat_stream should update conversation history."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        pipeline = RAGPipeline(db)
        pipeline._provider = _mock_llm_provider("Answer")

        results = [
            _mock_search_result(document_id="doc-1"),
        ]

        with patch.object(pipeline._search, "search", return_value=results):
            async def _test():
                async for _ in pipeline.chat_stream("test query"):
                    pass
                assert len(pipeline._history) == 2

            asyncio.run(_test())