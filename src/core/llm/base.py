"""Abstract base class for LLM providers.

All LLM providers must implement the async interface defined here.
The interface supports text generation, structured JSON generation,
and text embedding via a common contract.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Configuration for an LLM provider instance.

    Attributes:
        provider: Provider identifier (e.g. "ollama", "openai").
        model: Model name to use for generation.
        base_url: Base URL for the provider API.
        api_key: Optional API key for authentication.
        temperature: Default sampling temperature (0.0 - 2.0).
        max_tokens: Maximum tokens in the response.
        request_timeout: HTTP request timeout in seconds.
        extra: Provider-specific extra configuration.
    """

    provider: str
    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    temperature: float = 0.3
    max_tokens: int = 2048
    request_timeout: int = 60
    extra: dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider(abc.ABC):
    """Abstract base class that every LLM provider must implement.

    Subclasses must provide:
        - ``generate``   : free-form text completion
        - ``generate_json``: structured JSON completion
        - ``embed``       : text embedding

    Lifecycle:
        - Use as an async context manager (``async with provider``) to
          ensure underlying HTTP clients are properly closed.
        - Or call ``close()`` manually when done.
    """

    def __init__(self, config: LLMConfig) -> None:
        self._config = config
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> LLMConfig:
        """Return the immutable configuration for this provider."""
        return self._config

    @property
    def provider_name(self) -> str:
        """Human-readable provider identifier."""
        return self._config.provider

    @property
    def model(self) -> str:
        """Model name in use."""
        return self._config.model

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a free-form text completion.

        Args:
            prompt: The user prompt / message content.
            system: Optional system prompt for conditioning.
            temperature: Override default temperature if given.
            max_tokens: Override default max tokens if given.

        Returns:
            The generated text string.

        Raises:
            LLMGenerationError: On API or generation failure.
        """

    @abc.abstractmethod
    async def generate_json(
        self,
        prompt: str,
        *,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON completion.

        Args:
            prompt: The user prompt / message content.
            system: Optional system prompt for conditioning.
            schema: Optional JSON schema the response should conform to.
                    Providers may use this to enable structured output
                    (e.g. OpenAI ``response_format``).
            temperature: Override default temperature if given.
            max_tokens: Override default max tokens if given.

        Returns:
            Parsed JSON as a dictionary.

        Raises:
            LLMGenerationError: On API or generation failure.
            LLMJsonParseError: When the response cannot be parsed as JSON.
        """

    @abc.abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for a list of texts.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (one per input text).

        Raises:
            LLMEmbeddingError: On API or embedding failure.
        """

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Release underlying resources (HTTP clients, etc.).

        Subclasses that hold resources should override this method.
        """

    async def __aenter__(self) -> BaseLLMProvider:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _effective_temperature(self, override: float | None) -> float:
        return override if override is not None else self._config.temperature

    def _effective_max_tokens(self, override: int | None) -> int:
        return override if override is not None else self._config.max_tokens


# ------------------------------------------------------------------
# Exceptions
# ------------------------------------------------------------------


class LLMError(Exception):
    """Base exception for all LLM-related errors."""


class LLMGenerationError(LLMError):
    """Raised when text/JSON generation fails."""


class LLMJsonParseError(LLMError):
    """Raised when the LLM response cannot be parsed as valid JSON."""


class LLMEmbeddingError(LLMError):
    """Raised when embedding generation fails."""


class LLMConnectionError(LLMError):
    """Raised when the provider cannot be reached."""
