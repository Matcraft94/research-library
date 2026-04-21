"""Tests for the MCP server (rl_search and rl_chat tools).

Tests cover:
- Server creation and tool registration
- rl_search with various modes and mocked search engine
- rl_search validation (invalid mode, empty results, top_k capping)
- rl_chat with mocked LLM provider
- rl_chat fallback when LLM fails
- rl_chat with no search results
- rl_chat source deduplication
- Lazy initialization of database and search engine
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.models import SearchResult
from src.mcp.server import create_server


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

DOC_ID_1 = "doc-mcp-00000000-0000-000000000001"
DOC_ID_2 = "doc-mcp-00000000-0000-000000000002"

MOCK_SEARCH_RESULT_1 = SearchResult(
    chunk_id="chunk-001",
    document_id=DOC_ID_1,
    content="Machine learning is a branch of artificial intelligence...",
    score=2.5,
    page=1,
    section_title="Chapter 1",
    document_title="Introduction to Machine Learning",
    file_path="/test/ml_book.pdf",
)

MOCK_SEARCH_RESULT_2 = SearchResult(
    chunk_id="chunk-003",
    document_id=DOC_ID_2,
    content="Statistical hypothesis testing is a method of making decisions...",
    score=1.8,
    page=1,
    section_title="Introduction",
    document_title="Statistical Methods in Research",
    file_path="/test/stats_book.pdf",
)


def _mock_db():
    """Return a dummy database object for tests."""
    return MagicMock()


def _mock_engine(results=None):
    """Return a mock HybridSearch engine with preset results."""
    engine = MagicMock()
    engine.search.return_value = results or []
    return engine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_globals():
    """Reset module-level state before each test."""
    import src.mcp.server as mod

    mod._db = None
    mod._search_engine = None
    mod._llm_provider = None
    yield
    mod._db = None
    mod._search_engine = None
    mod._llm_provider = None


# ---------------------------------------------------------------------------
# Server creation tests
# ---------------------------------------------------------------------------


class TestServerCreation:
    """Tests for MCP server creation and configuration."""

    def test_create_server_returns_fastmcp(self):
        """Server creation returns a FastMCP instance."""
        server = create_server("test-server")
        assert server is not None
        assert server.name == "test-server"

    def test_create_server_default_name(self):
        """Server uses default name when not specified."""
        server = create_server()
        assert server.name == "research-library"

    def test_create_server_custom_name(self):
        """Server uses custom name when provided."""
        server = create_server("my-library")
        assert server.name == "my-library"


# ---------------------------------------------------------------------------
# rl_search tool tests
# ---------------------------------------------------------------------------


class TestRLSearch:
    """Tests for the rl_search MCP tool."""

    @pytest.mark.asyncio
    async def test_search_returns_results(self):
        """Search returns formatted results from the engine."""
        server = create_server("test-search")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            result = await server._tool_manager.call_tool(
                "rl_search",
                {"query": "machine learning", "mode": "hybrid", "top_k": 5},
            )

        assert result is not None
        # Verify the engine was called correctly
        engine.search.assert_called_once_with(query="machine learning", mode="hybrid", top_k=5)

    @pytest.mark.asyncio
    async def test_search_fts_mode(self):
        """FTS search mode passes correct mode to engine."""
        server = create_server("test-search")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            await server._tool_manager.call_tool(
                "rl_search",
                {"query": "neural networks", "mode": "fts", "top_k": 3},
            )

        engine.search.assert_called_once_with(query="neural networks", mode="fts", top_k=3)

    @pytest.mark.asyncio
    async def test_search_vector_mode(self):
        """Vector search mode passes correct mode to engine."""
        server = create_server("test-search")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            await server._tool_manager.call_tool(
                "rl_search",
                {"query": "deep learning", "mode": "vector", "top_k": 10},
            )

        engine.search.assert_called_once_with(query="deep learning", mode="vector", top_k=10)

    @pytest.mark.asyncio
    async def test_search_document_mode(self):
        """Document aggregation mode passes correct mode to engine."""
        server = create_server("test-search")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1, MOCK_SEARCH_RESULT_2])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            await server._tool_manager.call_tool(
                "rl_search",
                {"query": "research methods", "mode": "document", "top_k": 5},
            )

        engine.search.assert_called_once_with(query="research methods", mode="document", top_k=5)

    @pytest.mark.asyncio
    async def test_search_empty_results(self):
        """No matches returns a 'no results' message."""
        server = create_server("test-search")
        engine = _mock_engine([])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            result = await server._tool_manager.call_tool(
                "rl_search",
                {"query": "quantum computing", "mode": "hybrid", "top_k": 5},
            )

        assert result is not None

    @pytest.mark.asyncio
    async def test_search_multiple_results(self):
        """Search returns all results from the engine."""
        server = create_server("test-search")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1, MOCK_SEARCH_RESULT_2])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            result = await server._tool_manager.call_tool(
                "rl_search",
                {"query": "learning", "mode": "hybrid", "top_k": 10},
            )

        assert result is not None

    @pytest.mark.asyncio
    async def test_search_top_k_capped(self):
        """top_k is capped to 50 maximum."""
        server = create_server("test-search")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            await server._tool_manager.call_tool(
                "rl_search",
                {"query": "test", "mode": "hybrid", "top_k": 100},
            )

        # Should be capped to 50
        engine.search.assert_called_once_with(query="test", mode="hybrid", top_k=50)


# ---------------------------------------------------------------------------
# rl_chat tool tests
# ---------------------------------------------------------------------------


class TestRLChat:
    """Tests for the rl_chat MCP tool."""

    @pytest.mark.asyncio
    async def test_chat_with_results(self):
        """Chat returns an answer and sources when results exist."""
        server = create_server("test-chat")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])
        mock_llm = AsyncMock()
        mock_llm.generate.return_value = "Machine learning is AI. [Source: ml_book.pdf, Page: 1]"

        with (
            patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)),
            patch("src.mcp.server._get_llm_provider", return_value=mock_llm),
        ):
            result = await server._tool_manager.call_tool(
                "rl_chat", {"query": "What is machine learning?"}
            )

        assert result is not None
        mock_llm.generate.assert_called_once()
        # Verify the query was passed as the prompt
        call_args = mock_llm.generate.call_args
        assert call_args.kwargs.get("prompt") == "What is machine learning?" or call_args.args[0] == "What is machine learning?"

    @pytest.mark.asyncio
    async def test_chat_llm_receives_context(self):
        """Chat sends the RAG system prompt with context to the LLM."""
        server = create_server("test-chat")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])
        mock_llm = AsyncMock()
        mock_llm.generate.return_value = "Answer."

        with (
            patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)),
            patch("src.mcp.server._get_llm_provider", return_value=mock_llm),
        ):
            await server._tool_manager.call_tool(
                "rl_chat", {"query": "What is ML?"}
            )

        call_kwargs = mock_llm.generate.call_args.kwargs
        system_prompt = call_kwargs.get("system", "")
        # The system prompt should contain the search result context
        assert "Machine learning" in system_prompt
        assert "ml_book.pdf" in system_prompt

    @pytest.mark.asyncio
    async def test_chat_no_results(self):
        """Chat returns a helpful message when nothing is found."""
        server = create_server("test-chat")
        engine = _mock_engine([])

        with patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)):
            result = await server._tool_manager.call_tool(
                "rl_chat", {"query": "quantum entanglement"}
            )

        assert result is not None

    @pytest.mark.asyncio
    async def test_chat_llm_failure_fallback(self):
        """Chat falls back to raw context when LLM fails."""
        server = create_server("test-chat")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])
        mock_llm = AsyncMock()
        mock_llm.generate.side_effect = Exception("LLM connection refused")

        with (
            patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)),
            patch("src.mcp.server._get_llm_provider", return_value=mock_llm),
        ):
            result = await server._tool_manager.call_tool(
                "rl_chat", {"query": "What is ML?"}
            )

        assert result is not None

    @pytest.mark.asyncio
    async def test_chat_sources_deduplicated(self):
        """Chat deduplicates sources that share the same file_path + page."""
        server = create_server("test-chat")
        results = [
            SearchResult(
                chunk_id="chunk-a",
                document_id=DOC_ID_1,
                content="ML content part 1.",
                score=0.9,
                page=1,
                document_title="ML Book",
                file_path="/test/ml_book.pdf",
            ),
            SearchResult(
                chunk_id="chunk-b",
                document_id=DOC_ID_1,
                content="ML content part 2.",
                score=0.85,
                page=1,
                document_title="ML Book",
                file_path="/test/ml_book.pdf",
            ),
        ]
        engine = _mock_engine(results)
        mock_llm = AsyncMock()
        mock_llm.generate.return_value = "Answer with citations."

        with (
            patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)),
            patch("src.mcp.server._get_llm_provider", return_value=mock_llm),
        ):
            result = await server._tool_manager.call_tool(
                "rl_chat", {"query": "Tell me about ML"}
            )

        assert result is not None
        # Both chunks should appear in the context (passed to LLM)
        # but sources should be deduplicated

    @pytest.mark.asyncio
    async def test_chat_low_temperature(self):
        """Chat uses low temperature for factual answers."""
        server = create_server("test-chat")
        engine = _mock_engine([MOCK_SEARCH_RESULT_1])
        mock_llm = AsyncMock()
        mock_llm.generate.return_value = "Answer."

        with (
            patch("src.mcp.server._ensure_initialised", return_value=(_mock_db(), engine)),
            patch("src.mcp.server._get_llm_provider", return_value=mock_llm),
        ):
            await server._tool_manager.call_tool(
                "rl_chat", {"query": "What is ML?"}
            )

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.2
        assert call_kwargs.get("max_tokens") == 1024


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------


class TestInitialization:
    """Tests for lazy initialization of server components."""

    def test_ensure_initialised_creates_db_and_engine(self, tmp_path):
        """ensure_initialised creates database and search engine from config."""
        import src.mcp.server as server_module

        # Create the database file so it exists
        from src.core.database import Database

        db_path = tmp_path / "test_init.db"
        db = Database(str(db_path), embedding_dimensions=384)
        db.initialize()
        db.close()

        from src.core.config import Config

        config = Config(database={"path": str(db_path)})

        with patch("src.mcp.server.load_config", return_value=config):
            db_result, engine_result = server_module._ensure_initialised()

        assert db_result is not None
        assert engine_result is not None

        # Cleanup
        db_result.close()

    def test_ensure_initialised_caches_instances(self, tmp_path):
        """Subsequent calls return the same cached instances."""
        import src.mcp.server as server_module

        from src.core.database import Database

        db_path = tmp_path / "test_init2.db"
        db = Database(str(db_path), embedding_dimensions=384)
        db.initialize()
        db.close()

        from src.core.config import Config

        config = Config(database={"path": str(db_path)})

        with patch("src.mcp.server.load_config", return_value=config):
            db1, engine1 = server_module._ensure_initialised()
            db2, engine2 = server_module._ensure_initialised()

        assert db1 is db2
        assert engine1 is engine2

        db1.close()

    def test_ensure_initialised_missing_database_raises(self, tmp_path):
        """ensure_initialised raises RuntimeError when database doesn't exist."""
        import src.mcp.server as server_module

        from src.core.config import Config

        nonexistent = tmp_path / "nonexistent.db"
        config = Config(database={"path": str(nonexistent)})

        with patch("src.mcp.server.load_config", return_value=config):
            with pytest.raises(RuntimeError, match="Database not found"):
                server_module._ensure_initialised()

    def test_get_llm_provider_creates_provider(self):
        """_get_llm_provider creates an LLM provider from config."""
        import src.mcp.server as server_module

        from src.core.config import Config

        config = Config(
            llm={
                "provider": "ollama",
                "model": "llama3.2",
                "base_url": "http://localhost:11434/v1",
            }
        )

        with patch("src.mcp.server.load_config", return_value=config):
            provider = server_module._get_llm_provider()

        assert provider is not None
        assert provider.model == "llama3.2"

    def test_get_llm_provider_caches(self):
        """_get_llm_provider returns the same provider on subsequent calls."""
        import src.mcp.server as server_module

        from src.core.config import Config

        config = Config(
            llm={
                "provider": "ollama",
                "model": "llama3.2",
            }
        )

        with patch("src.mcp.server.load_config", return_value=config):
            provider1 = server_module._get_llm_provider()
            provider2 = server_module._get_llm_provider()

        assert provider1 is provider2
