"""MCP server exposing ``rl_search`` and ``rl_chat`` tools.

This module creates an MCP server using the official Python SDK (FastMCP)
that exposes two tools:

- **rl_search**: Search the research library with multiple modes
  (fts, vector, hybrid, document).
- **rl_chat**: Ask a question and get a cited answer powered by
  hybrid search + an LLM provider.

Transport: stdio (default for Claude Desktop, Cursor, OpenCode).

Configuration is loaded from ``config.toml`` in the project root.
The server discovers the database path, embedding settings, and LLM
provider from the configuration file.

Entry point::

    python -m src.mcp.server

Or add to Claude Desktop config::

    {
      "mcpServers": {
        "research-library": {
          "command": "python",
          "args": ["-m", "src.mcp.server"],
          "cwd": "/path/to/research-library"
        }
      }
    }
"""

from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.core.config import load_config
from src.core.database import Database
from src.core.llm.registry import get_provider
from src.search.hybrid_search import HybridSearch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# RAG system prompt (from TECH_SPECS.md §5.3)
# ---------------------------------------------------------------------------

_RAG_SYSTEM_PROMPT = """\
You are a research assistant with access to a personal library of documents. \
Answer the user's question using ONLY the provided context. If the context \
does not contain enough information, say so.

For every claim you make, cite the source using the format \
[Source: filename, Page: N].

Context:
---
{context}
---
"""

# ---------------------------------------------------------------------------
# Server state (initialised lazily on first tool call)
# ---------------------------------------------------------------------------

_db: Database | None = None
_search_engine: HybridSearch | None = None
_llm_provider = None  # BaseLLMProvider | None


def _ensure_initialised() -> tuple[Database, HybridSearch]:
    """Lazy-initialise database and search engine on first call.

    Returns the active Database and HybridSearch instances.
    Raises RuntimeError if initialisation fails.
    """
    global _db, _search_engine

    if _db is not None and _search_engine is not None:
        return _db, _search_engine

    try:
        config = load_config()
    except FileNotFoundError:
        # Fallback: look for config.toml relative to the project root
        project_root = pathlib.Path(__file__).resolve().parents[2]
        config = load_config(project_root / "config.toml")

    db_path = config.db_path
    if not db_path.exists():
        raise RuntimeError(
            f"Database not found at {db_path}. "
            "Run 'rl index' first to create and populate the database."
        )

    _db = Database(str(db_path))
    _db.initialize()

    _search_engine = HybridSearch(
        db=_db,
        model_name=config.embeddings.model,
        device=config.embeddings.device,
    )

    return _db, _search_engine


def _get_llm_provider():
    """Lazy-initialise the LLM provider for RAG chat."""
    global _llm_provider

    if _llm_provider is not None:
        return _llm_provider

    try:
        config = load_config()
    except FileNotFoundError:
        project_root = pathlib.Path(__file__).resolve().parents[2]
        config = load_config(project_root / "config.toml")

    llm_config = {
        "provider": config.llm.provider,
        "model": config.llm.model,
        "base_url": config.llm.base_url,
        "api_key": config.llm.api_key,
        "temperature": config.llm.temperature,
        "max_tokens": config.llm.max_tokens,
        "request_timeout": config.llm.request_timeout,
    }
    _llm_provider = get_provider(llm_config)
    return _llm_provider


# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------


def create_server(name: str = "research-library") -> FastMCP:
    """Create and configure the MCP server with all tools.

    Parameters
    ----------
    name:
        Server name advertised to MCP clients.

    Returns
    -------
    FastMCP
        Configured server instance ready to run.
    """
    mcp = FastMCP(name)

    # ------------------------------------------------------------------
    # Tool: rl_search
    # ------------------------------------------------------------------

    @mcp.tool()
    async def rl_search(
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search the personal research library for relevant documents and passages.

        Supports four search modes:
        - **fts**: Fast full-text search using BM25 ranking.
        - **vector**: Semantic similarity search using embeddings.
        - **hybrid**: Reciprocal Rank Fusion of FTS + vector (best results).
        - **document**: Aggregate results by document (returns top documents).

        Args:
            query: Natural language search query.
            mode: Search mode - one of: fts, vector, hybrid, document. Default: hybrid.
            top_k: Maximum number of results to return. Default: 5.

        Returns:
            List of search results, each with title, snippet, page, file_path, and score.
        """
        db, engine = _ensure_initialised()

        # Validate mode
        valid_modes = {"fts", "vector", "hybrid", "document"}
        if mode not in valid_modes:
            return [
                {
                    "error": f"Invalid mode '{mode}'. Must be one of: {', '.join(sorted(valid_modes))}",
                }
            ]

        # Cap top_k to prevent excessive results
        top_k = max(1, min(top_k, 50))

        results = engine.search(query=query, mode=mode, top_k=top_k)

        # Convert SearchResult objects to the MCP output schema
        output: list[dict[str, Any]] = []
        for r in results:
            output.append(
                {
                    "title": r.document_title or "Untitled",
                    "snippet": r.content,
                    "page": r.page,
                    "file_path": r.file_path,
                    "section": r.section_title,
                    "score": round(r.score, 4),
                }
            )

        if not output:
            return [
                {
                    "title": "No results found",
                    "snippet": f"No documents matched the query: {query!r}",
                    "page": None,
                    "file_path": None,
                    "section": None,
                    "score": 0.0,
                }
            ]

        return output

    # ------------------------------------------------------------------
    # Tool: rl_chat
    # ------------------------------------------------------------------

    @mcp.tool()
    async def rl_chat(query: str) -> dict[str, Any]:
        """Ask a question to the research library and get a cited answer.

        Uses the unified RAG pipeline with hybrid search, context building,
        and LLM generation with source citations.

        Args:
            query: Question to ask the library.

        Returns:
            Dictionary with 'answer' (the LLM response) and 'sources'
            (list of cited documents with title, page, and file_path).
        """
        db, _ = _ensure_initialised()

        from src.search.rag_pipeline import RAGPipeline

        pipeline = RAGPipeline(db, top_k=10)

        try:
            response = await pipeline.chat(query, mode="hybrid", temperature=0.2)

            return {
                "answer": response.answer,
                "sources": [
                    {
                        "title": src.title,
                        "page": src.page,
                        "file_path": src.file_path,
                        "number": src.number,
                    }
                    for src in response.sources
                ],
            }
        except Exception as exc:
            logger.error("RAG chat failed: %s", exc)
            return {
                "answer": f"Sorry, I encountered an error: {exc}",
                "sources": [],
            }

    return mcp


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Start the MCP server with stdio transport."""
    try:
        config = load_config()
        server_name = config.mcp.server_name
    except (FileNotFoundError, Exception):
        server_name = "research-library"

    server = create_server(name=server_name)
    logger.info("Starting MCP server: %s (stdio transport)", server_name)

    # stdio transport is the default for FastMCP.run()
    server.run()


if __name__ == "__main__":
    main()
