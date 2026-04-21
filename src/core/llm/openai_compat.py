"""OpenAI-compatible LLM provider.

A generic provider that works with any OpenAI-compatible API, including:
  - OpenAI (api.openai.com)
  - Moonshot / Kimi (api.moonshot.cn)
  - Zhipu / GLM (open.bigmodel.cn)
  - Anthropic Claude via OpenAI-compatible gateways
  - Any other service exposing the /v1/chat/completions interface

Uses ``httpx`` for HTTP communication with retry + backoff.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx

from .base import (
    BaseLLMProvider,
    LLMConfig,
    LLMConnectionError,
    LLMEmbeddingError,
    LLMGenerationError,
    LLMJsonParseError,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Retry defaults
# ------------------------------------------------------------------

_DEFAULT_MAX_RETRIES: int = 3
_DEFAULT_RETRY_BASE_DELAY: float = 1.0
_DEFAULT_RETRY_MAX_DELAY: float = 30.0


class OpenAICompatibleProvider(BaseLLMProvider):
    """LLM provider for OpenAI-compatible APIs.

    Configuration is read from :class:`LLMConfig`.  Relevant fields:

    * ``base_url`` – e.g. ``https://api.openai.com/v1``
    * ``api_key`` – Bearer token for authentication
    * ``model`` – Model identifier (e.g. ``gpt-4o-mini``, ``moonshot-v1-8k``)
    * ``request_timeout`` – HTTP timeout in seconds
    * ``extra["max_retries"]`` – retry count (default 3)
    * ``extra["organization"]`` – Optional OpenAI organization header
    """

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        base = config.base_url.rstrip("/")
        self._chat_url = f"{base}/chat/completions"
        self._embed_url = f"{base}/embeddings"

        headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        org = config.extra.get("organization")
        if org:
            headers["OpenAI-Organization"] = org

        timeout = httpx.Timeout(config.request_timeout, connect=10.0)
        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)
        self._max_retries: int = config.extra.get("max_retries", _DEFAULT_MAX_RETRIES)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a free-form text completion."""
        messages = self._build_messages(prompt, system=system)
        payload = self._chat_payload(
            messages,
            temperature=self._effective_temperature(temperature),
            max_tokens=self._effective_max_tokens(max_tokens),
        )

        data = await self._request_with_retry("POST", self._chat_url, json=payload)
        return self._extract_content(data)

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

        When a *schema* is provided, the provider will:
          1. Augment the system prompt with JSON formatting instructions.
          2. Request ``"response_format": {"type": "json_object"}``
             (supported by most OpenAI-compatible APIs).
        """
        json_system = self._json_system_prompt(system, schema)
        messages = self._build_messages(prompt, system=json_system)
        payload = self._chat_payload(
            messages,
            temperature=self._effective_temperature(temperature),
            max_tokens=self._effective_max_tokens(max_tokens),
            json_mode=True,
        )

        data = await self._request_with_retry("POST", self._chat_url, json=payload)
        raw = self._extract_content(data)
        return self._parse_json(raw)

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        batch_size = 64

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload: dict[str, Any] = {
                "model": self._config.model,
                "input": batch,
            }
            data = await self._request_with_retry(
                "POST", self._embed_url, json=payload
            )
            batch_embs = self._extract_embeddings(data)
            all_embeddings.extend(batch_embs)

        return all_embeddings

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_messages(
        prompt: str,
        *,
        system: str | None = None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _chat_payload(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        """Extract text content from an OpenAI-format response."""
        try:
            choices = data["choices"]
            return choices[0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMGenerationError(
                f"Malformed response: {exc}"
            ) from exc

    @staticmethod
    def _extract_embeddings(data: dict[str, Any]) -> list[list[float]]:
        """Extract embedding vectors from an OpenAI-format response."""
        try:
            items = data["data"]
            sorted_items = sorted(items, key=lambda x: x.get("index", 0))
            return [item["embedding"] for item in sorted_items]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMEmbeddingError(
                f"Malformed embedding response: {exc}"
            ) from exc

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        """Parse raw text as JSON, handling markdown fences."""
        text = raw.strip()
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            text = text[start:end].strip()

        try:
            result = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMJsonParseError(
                f"Failed to parse response as JSON: {exc}\n"
                f"Raw (first 500 chars): {raw[:500]}"
            ) from exc

        if not isinstance(result, dict):
            raise LLMJsonParseError(
                f"Expected JSON object (dict), got {type(result).__name__}"
            )
        return result

    @staticmethod
    def _json_system_prompt(
        base_system: str | None,
        schema: dict[str, Any] | None,
    ) -> str:
        parts: list[str] = []
        if base_system:
            parts.append(base_system)
        parts.append(
            "You MUST respond with valid JSON only. "
            "No markdown, no explanation, just the JSON object."
        )
        if schema:
            parts.append(
                f"The JSON must conform to this schema:\n"
                f"{json.dumps(schema, indent=2)}"
            )
        return "\n\n".join(parts)

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute an HTTP request with exponential backoff retry."""
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(method, url, **kwargs)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (400, 401, 403, 404, 422):
                    raise LLMGenerationError(
                        f"API error (HTTP {status}): {exc.response.text}"
                    ) from exc
                last_exc = exc
                self._logger.warning(
                    "Request failed (HTTP %d), attempt %d/%d",
                    status,
                    attempt + 1,
                    self._max_retries + 1,
                )
            except httpx.ConnectError as exc:
                last_exc = exc
                self._logger.warning(
                    "Cannot connect to %s, attempt %d/%d",
                    url,
                    attempt + 1,
                    self._max_retries + 1,
                )
            except httpx.TimeoutException as exc:
                last_exc = exc
                self._logger.warning(
                    "Request timed out, attempt %d/%d",
                    attempt + 1,
                    self._max_retries + 1,
                )

            if attempt < self._max_retries:
                delay = min(
                    _DEFAULT_RETRY_BASE_DELAY * (2**attempt),
                    _DEFAULT_RETRY_MAX_DELAY,
                )
                jitter = delay * 0.1 * (hash(str(time.time())) % 10 / 10)
                await asyncio.sleep(delay + jitter)

        if isinstance(last_exc, httpx.ConnectError):
            raise LLMConnectionError(
                f"Cannot connect to {url} after "
                f"{self._max_retries + 1} attempts"
            ) from last_exc
        if isinstance(last_exc, httpx.TimeoutException):
            raise LLMConnectionError(
                f"Request to {url} timed out after "
                f"{self._max_retries + 1} attempts"
            ) from last_exc
        raise LLMGenerationError(
            f"Request failed after {self._max_retries + 1} attempts"
        ) from last_exc
