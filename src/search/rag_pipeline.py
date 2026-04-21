"""Unified RAG (Retrieval-Augmented Generation) pipeline.

Provides a single, reusable RAG implementation for the web app, MCP server,
and CLI. Features:

- Conversation memory (last N turns)
- Smart context building with deduplication and source numbering
- Structured output with numbered citations [N]
- Configurable search parameters
- Proper handling of "no relevant context" scenarios

Usage::

    from src.search.rag_pipeline import RAGPipeline
    from src.core.database import Database

    db = Database("./data/library.db")
    pipeline = RAGPipeline(db)

    # Simple question
    response = await pipeline.chat("What is machine learning?")
    print(response.answer)
    for src in response.sources:
        print(f"  [{src.number}] {src.title} (p. {src.page})")

    # Follow-up (uses conversation memory)
    response2 = await pipeline.chat("What algorithms are commonly used?")
    # -> Has context from previous question + answer
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from src.core.database import Database
from src.core.llm.registry import get_provider
from src.core.prompts import (
    RAG_SYSTEM_PROMPT,
    RAG_WITH_HISTORY_PROMPT,
    RAG_NO_HISTORY_PROMPT,
    RAG_FACTUAL_PROMPT,
    RAG_COMPARATIVE_PROMPT,
    RAG_SUMMARIZATION_PROMPT,
    RAG_LIST_PROMPT,
)
from src.search.hybrid_search import HybridSearch
from src.search.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_TOP_K = 8
_DEFAULT_MAX_CONTEXT_CHARS = 4000
_DEFAULT_MAX_HISTORY_TURNS = 5
_DEFAULT_TEMPERATURE = 0.3


# ---------------------------------------------------------------------------
# Query Intent Classification
# ---------------------------------------------------------------------------

def classify_query_intent(query: str) -> str:
    """Classify the intent of a user query.
    
    Returns one of: factual, comparative, summarization, list, general
    
    Parameters
    ----------
    query:
        User query string.
    
    Returns
    -------
    str
        Intent category.
    """
    query_lower = query.lower()
    
    # Comparative patterns
    comparative_keywords = [
        "compare", "comparison", "versus", "vs", "difference between",
        "differences", "similarities", "pros and cons", "advantages",
        "disadvantages", "better", "worse", "best", "worst"
    ]
    for kw in comparative_keywords:
        if kw in query_lower:
            return "comparative"
    
    # Summarization patterns
    summarization_keywords = [
        "summarize", "summary", "overview", "main points", "key takeaways",
        "tldr", "tl;dr", "brief", "concise", "in short"
    ]
    for kw in summarization_keywords:
        if kw in query_lower:
            return "summarization"
    
    # List patterns
    list_keywords = [
        "list", "what are", "enumerate", "examples of", "types of",
        "name some", "give me", "show me"
    ]
    for kw in list_keywords:
        if kw in query_lower:
            return "list"
    
    # Factual patterns (most common)
    factual_patterns = [
        "what is", "how does", "why is", "when did", "where is",
        "who is", "explain", "describe", "tell me about", "what are"
    ]
    for pattern in factual_patterns:
        if pattern in query_lower:
            return "factual"
    
    return "general"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Source:
    """A single source citation."""

    number: int
    title: str
    page: Optional[int]
    file_path: Optional[str]
    content: str  # The actual text used as context


@dataclass
class ChatResponse:
    """Response from the RAG pipeline."""

    answer: str
    sources: list[Source]
    query: str
    context_used: bool  # False if no relevant docs found


@dataclass
class ConversationTurn:
    """A single turn in the conversation."""

    role: str  # "user" or "assistant"
    content: str


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------


class RAGPipeline:
    """Unified RAG pipeline with conversation memory.

    Parameters
    ----------
    db:
        Initialized Database instance.
    llm_config:
        Optional dict with LLM configuration (provider, model, etc.).
        If None, loads from config.toml.
    top_k:
        Number of chunks to retrieve (default: 8).
    max_context_chars:
        Maximum characters of context to send to LLM (default: 4000).
    max_history_turns:
        Number of previous turns to include (default: 5).
    """

    def __init__(
        self,
        db: Database,
        llm_config: dict | None = None,
        top_k: int = _DEFAULT_TOP_K,
        max_context_chars: int = _DEFAULT_MAX_CONTEXT_CHARS,
        max_history_turns: int = _DEFAULT_MAX_HISTORY_TURNS,
        use_reranker: bool = True,
        reranker_top_k: int = 10,
    ):
        self._db = db
        self._search = HybridSearch(db)
        self._top_k = top_k
        self._max_context = max_context_chars
        self._max_history = max_history_turns
        self._history: list[ConversationTurn] = []

        # Initialize cross-encoder re-ranker
        self._reranker = None
        if use_reranker:
            try:
                self._reranker = CrossEncoderReranker()
                if not self._reranker.is_available:
                    self._reranker = None
            except Exception as exc:
                logger.warning("Could not initialize re-ranker: %s", exc)
        self._reranker_top_k = reranker_top_k

        # Initialize LLM provider
        if llm_config:
            self._provider = get_provider(llm_config)
        else:
            from src.core.config import load_config

            cfg = load_config()
            if cfg.llm:
                self._provider = get_provider(cfg.llm.model_dump())
            else:
                self._provider = None
                logger.warning("No LLM configured. RAG will return raw context.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        temperature: float = _DEFAULT_TEMPERATURE,
        max_tokens: int = 2048,
    ) -> ChatResponse:
        """Answer a question using RAG with conversation memory.

        Parameters
        ----------
        query:
            User's question.
        mode:
            Search mode: "fts", "vector", "hybrid", "document".
        temperature:
            LLM temperature (default 0.3).
        max_tokens:
            Max tokens for LLM response (default 2048).

        Returns
        -------
        ChatResponse
            Contains answer, sources, and metadata.
        """
        # 1. Classify query intent
        intent = classify_query_intent(query)
        logger.debug("Query intent: %s", intent)

        # 2. Search
        results = self._search.search(query, mode=mode, top_k=self._top_k)

        if not results:
            # No relevant docs found
            return ChatResponse(
                answer="I couldn't find any relevant documents to answer your question.",
                sources=[],
                query=query,
                context_used=False,
            )

        # 3. Re-rank if available
        if self._reranker is not None and self._reranker.is_available:
            results = self._reranker.rerank(query, results, top_k=self._reranker_top_k)
            logger.debug("Re-ranked results: %d", len(results))

        # 4. Build context with deduplication
        context_str, sources = self._build_context(results)

        # 5. Build prompt with history and intent
        prompt, system_prompt = self._build_prompt(query, context_str, intent=intent)

        # 6. Generate answer
        if self._provider is None:
            answer = "No LLM provider configured. Please configure one in config.toml."
        else:
            try:
                answer = await self._provider.generate(
                    prompt=prompt,
                    system=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except (ConnectionError, TimeoutError) as exc:
                logger.error("LLM connection failed: %s", exc)
                answer = "Sorry, I couldn't connect to the language model. Please check your LLM provider."
            except Exception as exc:
                logger.error("LLM generation failed: %s", exc)
                answer = f"Sorry, I encountered an error generating a response: {exc}"

        # 7. Update history
        self._history.append(ConversationTurn(role="user", content=query))
        self._history.append(ConversationTurn(role="assistant", content=answer))
        self._trim_history()

        return ChatResponse(
            answer=answer,
            sources=sources,
            query=query,
            context_used=True,
        )

    async def chat_stream(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        temperature: float = _DEFAULT_TEMPERATURE,
        max_tokens: int = 2048,
    ):
        """Stream an answer using RAG with conversation memory.
        
        Yields tokens as they are generated by the LLM.
        
        Parameters
        ----------
        query:
            User's question.
        mode:
            Search mode: "fts", "vector", "hybrid", "document".
        temperature:
            LLM temperature (default 0.3).
        max_tokens:
            Max tokens for LLM response (default 2048).
        
        Yields
        ------
        str
            Chunks of the generated answer.
        """
        # 1. Classify query intent
        intent = classify_query_intent(query)
        logger.debug("Query intent (stream): %s", intent)

        # 2. Search
        results = self._search.search(query, mode=mode, top_k=self._top_k)

        if not results:
            yield "I couldn't find any relevant documents to answer your question."
            return

        # 3. Re-rank if available
        if self._reranker is not None and self._reranker.is_available:
            results = self._reranker.rerank(query, results, top_k=self._reranker_top_k)

        # 4. Build context with deduplication
        context_str, sources = self._build_context(results)

        # 5. Build prompt with history and intent
        prompt, system_prompt = self._build_prompt(query, context_str, intent=intent)

        # 6. Stream answer
        full_answer = ""
        if self._provider is None:
            yield "No LLM provider configured. Please configure one in config.toml."
        else:
            try:
                # Check if provider supports streaming
                if hasattr(self._provider, 'generate_stream'):
                    async for chunk in self._provider.generate_stream(
                        prompt=prompt,
                        system=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ):
                        full_answer += chunk
                        yield chunk
                else:
                    # Fallback to non-streaming
                    answer = await self._provider.generate(
                        prompt=prompt,
                        system=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    full_answer = answer
                    yield answer
            except Exception as exc:
                logger.error("LLM streaming failed: %s", exc)
                yield f"Sorry, I encountered an error: {exc}"

        # 7. Update history
        self._history.append(ConversationTurn(role="user", content=query))
        self._history.append(ConversationTurn(role="assistant", content=full_answer))
        self._trim_history()

    def clear_history(self) -> None:
        """Clear conversation history."""
        self._history = []

    def get_history(self) -> list[ConversationTurn]:
        """Return current conversation history."""
        return list(self._history)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_context(
        self,
        results: list,
    ) -> tuple[str, list[Source]]:
        """Build context string from search results with deduplication.

        Returns
        -------
        (context_str, sources)
            context_str: Formatted context for LLM
            sources: List of Source objects with numbering
        """
        sources: list[Source] = []
        seen_docs: set[tuple[str, Optional[int]]] = set()
        context_parts: list[str] = []
        total_chars = 0

        for i, r in enumerate(results, start=1):
            # Deduplicate by (document_id, page)
            doc_key = (r.document_id, r.page)
            if doc_key in seen_docs:
                continue
            seen_docs.add(doc_key)

            title = r.document_title or "Unknown"
            page = r.page
            content = r.content

            # Truncate content if needed (leave room for other sources)
            chars_per_source = self._max_context // self._top_k
            if len(content) > chars_per_source:
                # Try to truncate at sentence boundary
                truncated = content[:chars_per_source]
                last_period = truncated.rfind(".")
                if last_period > chars_per_source * 0.7:  # At least 70% of target
                    content = truncated[: last_period + 1]
                else:
                    content = truncated + "..."

            source = Source(
                number=i,
                title=title,
                page=page,
                file_path=getattr(r, "file_path", None),
                content=content,
            )
            sources.append(source)

            part = f"[{i}] {title}"
            if page:
                part += f" (page {page})"
            part += f":\n{content}\n"

            context_parts.append(part)
            total_chars += len(part)

            if total_chars >= self._max_context:
                break

        context_str = "\n---\n".join(context_parts)
        return context_str, sources

    def _build_prompt(
        self, query: str, context: str, intent: str = "general"
    ) -> tuple[str, str | None]:
        """Build the user prompt and system prompt.

        Parameters
        ----------
        query:
            User's question.
        context:
            Retrieved context string.
        intent:
            Query intent classification (factual, comparative, summarization, list, general).

        Returns
        -------
        (user_prompt, system_prompt)
            user_prompt: The formatted prompt to send to the LLM
            system_prompt: The system prompt (or None if included in user prompt)
        """
        # Select intent-specific instructions
        intent_instructions = {
            "factual": "Provide a clear, factual answer based on the context. Cite sources with [N].",
            "comparative": "Compare and contrast the items mentioned. Present both sides objectively. Use [N] for citations.",
            "summarization": "Provide a concise summary of the key points. Focus on main arguments and conclusions. Use [N] for citations.",
            "list": "Present the answer as a clear, numbered or bulleted list. Each item should be complete and self-contained. Use [N] for citations.",
            "general": "Answer the question comprehensively. Use [N] for citations after each major claim.",
        }.get(intent, "")

        # Build history section
        if self._history:
            history_lines = []
            for turn in self._history[-self._max_history * 2 :]:
                prefix = "User" if turn.role == "user" else "Assistant"
                history_lines.append(f"{prefix}: {turn.content}")
            history_str = "\n".join(history_lines)
            user_prompt = RAG_WITH_HISTORY_PROMPT.format(
                history=history_str,
                context=context,
                question=query,
            )
        else:
            user_prompt = RAG_NO_HISTORY_PROMPT.format(
                context=context,
                question=query,
            )

        # Build intent-aware system prompt
        system_prompt = f"""{RAG_SYSTEM_PROMPT}

INTENT: {intent}
INSTRUCTIONS FOR THIS QUERY TYPE:
{intent_instructions}"""

        return user_prompt, system_prompt

    def _trim_history(self) -> None:
        """Keep only the last max_history turns."""
        # Each turn = user + assistant = 2 entries
        max_entries = self._max_history * 2
        if len(self._history) > max_entries:
            self._history = self._history[-max_entries:]

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._provider:
            await self._provider.close()