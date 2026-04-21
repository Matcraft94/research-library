"""LLM provider module for research-library.

Supports multiple LLM backends through a common async interface:

- **FLM** – NPU-optimized local inference via FastFlowLM with auto-start
- **Ollama** – local LLM inference via ``ollama serve``
- **OpenAI-compatible** – any API that exposes /v1/chat/completions
  (OpenAI, Kimi/Moonshot, GLM/Zhipu, Claude, etc.)

Quick start::

    from research_library.core.llm import get_provider

    provider = get_provider({
        "provider": "flm",
        "model": "qwen3.5:9b",
    })

    async with provider:
        text = await provider.generate("Summarize this paper")
        data = await provider.generate_json(
            "Extract concepts",
            schema={"type": "object", "properties": {"concepts": {"type": "array"}}}
        )
        vectors = await provider.embed(["hello", "world"])

Configuration is read from ``config.toml`` under the ``[llm]`` section.
"""

from .base import (
    BaseLLMProvider,
    LLMConfig,
    LLMConnectionError,
    LLMEmbeddingError,
    LLMError,
    LLMGenerationError,
    LLMJsonParseError,
)
from .flm import FLMProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatibleProvider
from .registry import (
    get_provider,
    get_provider_by_name,
    list_providers,
    register_provider,
)

__all__ = [
    # Base
    "BaseLLMProvider",
    "LLMConfig",
    # Exceptions
    "LLMError",
    "LLMConnectionError",
    "LLMEmbeddingError",
    "LLMGenerationError",
    "LLMJsonParseError",
    # Providers
    "FLMProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    # Registry
    "get_provider",
    "get_provider_by_name",
    "list_providers",
    "register_provider",
]
