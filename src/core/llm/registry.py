"""LLM provider registry.

Provides a single entry point to instantiate the correct LLM provider
from a configuration dictionary (typically parsed from ``config.toml``).

Usage::

    from research_library.core.llm import get_provider

    # From a parsed config.toml [llm] section:
    config = {
        "provider": "ollama",
        "model": "llama3.2",
        "base_url": "http://localhost:11434/v1",
        "temperature": 0.3,
        "max_tokens": 2048,
        "request_timeout": 60,
    }

    provider = get_provider(config)
    result = await provider.generate("Summarize this paper")

Multiple providers can coexist.  Use :func:`get_provider` for the
default (based on ``provider`` key) or :func:`get_provider_by_name`
for a specific named provider.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import BaseLLMProvider, LLMConfig, LLMError
from .flm import FLMProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatibleProvider

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Provider type registry
# ------------------------------------------------------------------

_PROVIDER_CLASSES: dict[str, type[BaseLLMProvider]] = {
    "flm": FLMProvider,
    "ollama": OllamaProvider,
    "openai": OpenAICompatibleProvider,
    # Aliases for common providers (all use OpenAICompatibleProvider)
    "kimi": OpenAICompatibleProvider,
    "moonshot": OpenAICompatibleProvider,
    "glm": OpenAICompatibleProvider,
    "zhipu": OpenAICompatibleProvider,
    "claude": OpenAICompatibleProvider,
}

# Default base URLs for known providers
_DEFAULT_BASE_URLS: dict[str, str] = {
    "flm": "http://localhost:52625/v1",
    "openai": "https://api.openai.com/v1",
    "kimi": "https://api.moonshot.cn/v1",
    "moonshot": "https://api.moonshot.cn/v1",
    "glm": "https://open.bigmodel.cn/api/paas/v4",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
}


def register_provider(name: str, cls: type[BaseLLMProvider]) -> None:
    """Register a custom provider class under a given name.

    Args:
        name: Provider identifier (lowercase, used in config).
        cls: A subclass of :class:`BaseLLMProvider`.

    Raises:
        TypeError: If *cls* is not a :class:`BaseLLMProvider` subclass.
    """
    if not (isinstance(cls, type) and issubclass(cls, BaseLLMProvider)):
        raise TypeError(
            f"Expected a BaseLLMProvider subclass, got {cls!r}"
        )
    _PROVIDER_CLASSES[name.lower()] = cls
    logger.info("Registered LLM provider: %s -> %s", name, cls.__name__)


def _build_config(raw: dict[str, Any]) -> LLMConfig:
    """Convert a raw config dict into an :class:`LLMConfig`.

    Handles default values, base URL inference, and extra keys.
    """
    provider_name = raw.get("provider", "ollama").lower()
    base_url = raw.get(
        "base_url", _DEFAULT_BASE_URLS.get(provider_name, "http://localhost:11434/v1")
    )

    # Collect any keys not in the standard set into ``extra``
    known_keys = {
        "provider",
        "model",
        "base_url",
        "api_key",
        "temperature",
        "max_tokens",
        "request_timeout",
    }
    extra = {k: v for k, v in raw.items() if k not in known_keys}

    return LLMConfig(
        provider=provider_name,
        model=raw.get("model", "llama3.2"),
        base_url=base_url,
        api_key=raw.get("api_key"),
        temperature=float(raw.get("temperature", 0.3)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        request_timeout=int(raw.get("request_timeout", 60)),
        extra=extra,
    )


def get_provider(config: dict[str, Any]) -> BaseLLMProvider:
    """Create an LLM provider from a configuration dictionary.

    The ``provider`` key determines which provider class is instantiated.
    All other keys are passed through to :class:`LLMConfig`.

    Args:
        config: Configuration dictionary (typically from ``config.toml`` [llm]).

    Returns:
        An instance of the appropriate :class:`BaseLLMProvider` subclass.

    Raises:
        ValueError: If the provider name is not registered.
    """
    llm_config = _build_config(config)
    provider_name = llm_config.provider

    cls = _PROVIDER_CLASSES.get(provider_name)
    if cls is None:
        available = ", ".join(sorted(_PROVIDER_CLASSES.keys()))
        raise ValueError(
            f"Unknown LLM provider: {provider_name!r}. "
            f"Available providers: {available}"
        )

    logger.info(
        "Creating LLM provider: %s (model=%s, base_url=%s)",
        provider_name,
        llm_config.model,
        llm_config.base_url,
    )
    return cls(llm_config)


def get_provider_by_name(
    name: str,
    *,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    request_timeout: int = 60,
    **extra: Any,
) -> BaseLLMProvider:
    """Create an LLM provider by explicit name and parameters.

    This is a convenience function for programmatic construction
    without a config dict.

    Args:
        name: Provider name (e.g. ``"ollama"``, ``"openai"``, ``"kimi"``).
        model: Model identifier.
        base_url: Override base URL (inferred from name if omitted).
        api_key: API key for authenticated providers.
        temperature: Sampling temperature.
        max_tokens: Maximum response tokens.
        request_timeout: HTTP timeout in seconds.
        **extra: Additional provider-specific configuration.

    Returns:
        An instance of the appropriate :class:`BaseLLMProvider`.

    Raises:
        ValueError: If *name* is not a registered provider.
    """
    config = LLMConfig(
        provider=name.lower(),
        model=model,
        base_url=base_url or _DEFAULT_BASE_URLS.get(name.lower(), "http://localhost:11434/v1"),
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        request_timeout=request_timeout,
        extra=extra,
    )

    cls = _PROVIDER_CLASSES.get(config.provider)
    if cls is None:
        available = ", ".join(sorted(_PROVIDER_CLASSES.keys()))
        raise ValueError(
            f"Unknown LLM provider: {name!r}. "
            f"Available providers: {available}"
        )

    return cls(config)


def list_providers() -> list[str]:
    """Return a sorted list of registered provider names."""
    return sorted(_PROVIDER_CLASSES.keys())
