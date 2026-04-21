"""FastFlowLM (FLM) LLM provider with native NPU support.

FLM is an NPU-optimized local LLM inference engine that exposes an
OpenAI-compatible REST API. This provider adds auto-detection and
auto-start capabilities so the server is transparent to the user.

Configuration::

    [llm]
    provider = "flm"
    model = "qwen3.5:9b"
    base_url = "http://localhost:52625/v1"

    [llm.extra]
    pmode = "performance"      # powersaver | balanced | performance | turbo
    auto_start = true
    max_retries = 3

Usage::

    provider = get_provider({
        "provider": "flm",
        "model": "qwen3.5:9b",
        "base_url": "http://localhost:52625/v1",
    })
    result = await provider.generate("Summarize this paper")
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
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
# Defaults
# ------------------------------------------------------------------

_DEFAULT_PORT: int = 52625
_DEFAULT_BASE_URL: str = f"http://localhost:{_DEFAULT_PORT}/v1"
_DEFAULT_MAX_RETRIES: int = 3
_DEFAULT_RETRY_BASE_DELAY: float = 1.0
_DEFAULT_RETRY_MAX_DELAY: float = 30.0
_DEFAULT_PMODE: str = "performance"

# NPU power modes supported by FLM
_VALID_PMODES: set[str] = {"powersaver", "balanced", "performance", "turbo"}

# How long to wait for FLM server to start (seconds)
_SERVER_START_TIMEOUT: float = 60.0
_SERVER_START_POLL_INTERVAL: float = 2.0


class FLMProvider(BaseLLMProvider):
    """LLM provider backed by FastFlowLM (FLM) with NPU acceleration.

    Automatically detects whether an FLM server is already running and,
    if not, starts one for the configured model. The server is stopped
    when the provider is closed **only if** the provider started it.

    Configuration (via :class:`LLMConfig` or ``config.toml``):

    * ``base_url`` – FLM REST API endpoint (default: ``http://localhost:52625/v1``)
    * ``model`` – FLM model tag (e.g. ``qwen3.5:9b``, ``llama3.2:1b``)
    * ``request_timeout`` – HTTP timeout in seconds
    * ``extra["pmode"]`` – NPU power mode: ``powersaver``, ``balanced``,
      ``performance``, or ``turbo`` (default: ``performance``)
    * ``extra["auto_start"]`` – Whether to start the FLM server if not
      already running (default: ``True``)
    * ``extra["max_retries"]`` – Retry count for HTTP requests (default: 3)
    """

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)

        # Resolve base URL (strip trailing slash)
        base = (config.base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._chat_url = f"{base}/chat/completions"
        self._embed_url = f"{base}/embeddings"
        self._models_url = f"{base}/models"

        # NPU / auto-start settings
        self._pmode: str = config.extra.get("pmode", _DEFAULT_PMODE)
        if self._pmode not in _VALID_PMODES:
            logger.warning(
                "Invalid FLM pmode '%s', falling back to '%s'. "
                "Valid modes: %s",
                self._pmode,
                _DEFAULT_PMODE,
                ", ".join(sorted(_VALID_PMODES)),
            )
            self._pmode = _DEFAULT_PMODE

        self._auto_start: bool = config.extra.get("auto_start", True)
        self._max_retries: int = config.extra.get(
            "max_retries", _DEFAULT_MAX_RETRIES
        )

        # Track whether *we* started the server so we can stop it on close
        self._server_started_by_us: bool = False
        self._flm_process: subprocess.Popen | None = None

        # HTTP client
        timeout = httpx.Timeout(config.request_timeout, connect=10.0)
        self._client = httpx.AsyncClient(timeout=timeout)

        # Server initialization is lazy – first request will trigger it.
        self._server_ready: bool = False

    # ------------------------------------------------------------------
    # Server management
    # ------------------------------------------------------------------

    async def _ensure_server(self) -> None:
        """Check if FLM is running; start it if not and *auto_start* is enabled."""
        if await self._is_server_alive():
            logger.debug("FLM server already running at %s", self._models_url)
            return

        if not self._auto_start:
            raise LLMConnectionError(
                f"FLM server not reachable at {self._models_url} and "
                f"auto_start is disabled."
            )

        logger.info(
            "FLM server not running. Starting 'flm serve %s --pmode %s' ...",
            self._config.model,
            self._pmode,
        )
        await self._start_server()

    async def _is_server_alive(self) -> bool:
        """Return ``True`` if the FLM REST API responds."""
        try:
            response = await self._client.get(self._models_url, timeout=5.0)
            return response.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            return False

    async def _start_server(self) -> None:
        """Launch ``flm serve <model> --pmode <mode>`` in the background."""
        cmd = [
            "flm",
            "serve",
            self._config.model,
            "--pmode",
            self._pmode,
            "--quiet",  # Reduce FLM console noise
        ]

        try:
            self._flm_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise LLMConnectionError(
                "Cannot start FLM server: 'flm' command not found. "
                "Is FastFlowLM installed?"
            ) from exc

        self._server_started_by_us = True

        # Poll until the REST API is ready or timeout expires
        started_at = time.time()
        while time.time() - started_at < _SERVER_START_TIMEOUT:
            await asyncio.sleep(_SERVER_START_POLL_INTERVAL)
            if await self._is_server_alive():
                logger.info(
                    "FLM server ready (%s, pmode=%s).",
                    self._config.model,
                    self._pmode,
                )
                return

        # Timeout – clean up the process
        self._flm_process.terminate()
        try:
            self._flm_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._flm_process.kill()
        raise LLMConnectionError(
            f"FLM server failed to start within {_SERVER_START_TIMEOUT}s. "
            f"Command: {' '.join(cmd)}"
        )

    async def _stop_server(self) -> None:
        """Terminate the FLM server if we started it."""
        if not self._server_started_by_us or self._flm_process is None:
            return

        logger.info("Stopping FLM server (started by provider).")
        self._flm_process.terminate()
        try:
            self._flm_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._flm_process.kill()
            self._flm_process.wait(timeout=2)
        self._server_started_by_us = False
        self._flm_process = None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def _lazy_init(self) -> None:
        """Ensure the FLM server is ready before the first request."""
        if self._server_ready:
            return
        if self._auto_start:
            await self._ensure_server()
        self._server_ready = True

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a free-form text completion via FLM."""
        await self._lazy_init()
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
        """Generate a structured JSON completion via FLM.

        Sets ``"format": "json"`` in the payload to force JSON output.
        """
        await self._lazy_init()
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
        """Generate embeddings for a list of texts via FLM."""
        if not texts:
            return []

        await self._lazy_init()
        all_embeddings: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {
                "model": self._config.model,
                "input": batch,
            }
            data = await self._request_with_retry(
                "POST", self._embed_url, json=payload
            )
            batch_embeddings = self._extract_embeddings(data)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        await self._client.aclose()
        await self._stop_server()

    # ------------------------------------------------------------------
    # Internal helpers (shared with OllamaProvider)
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
            payload["format"] = "json"
        return payload

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        """Extract text content from an OpenAI-compatible response."""
        try:
            choices = data["choices"]
            return choices[0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMGenerationError(
                f"Malformed response from FLM: {exc}"
            ) from exc

    @staticmethod
    def _extract_embeddings(data: dict[str, Any]) -> list[list[float]]:
        """Extract embedding vectors from an OpenAI-compatible response."""
        try:
            items = data["data"]
            sorted_items = sorted(items, key=lambda x: x.get("index", 0))
            return [item["embedding"] for item in sorted_items]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMEmbeddingError(
                f"Malformed embedding response from FLM: {exc}"
            ) from exc

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        """Parse raw string as JSON, stripping markdown fences if present."""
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
                f"Failed to parse LLM response as JSON: {exc}\n"
                f"Raw response (first 500 chars): {raw[:500]}"
            ) from exc

        if not isinstance(result, dict):
            raise LLMJsonParseError(
                f"Expected a JSON object (dict), got {type(result).__name__}"
            )
        return result

    @staticmethod
    def _json_system_prompt(
        base_system: str | None,
        schema: dict[str, Any] | None,
    ) -> str:
        """Build a system prompt that requests JSON output."""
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
                        f"FLM API error (HTTP {status}): {exc.response.text}"
                    ) from exc
                last_exc = exc
                self._logger.warning(
                    "FLM request failed (HTTP %d), attempt %d/%d",
                    status,
                    attempt + 1,
                    self._max_retries + 1,
                )
            except httpx.ConnectError as exc:
                last_exc = exc
                self._logger.warning(
                    "Cannot connect to FLM at %s, attempt %d/%d",
                    url,
                    attempt + 1,
                    self._max_retries + 1,
                )
            except httpx.TimeoutException as exc:
                last_exc = exc
                self._logger.warning(
                    "FLM request timed out, attempt %d/%d",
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
                f"Cannot connect to FLM at {url} after "
                f"{self._max_retries + 1} attempts. "
                f"Is the FLM server running?"
            ) from last_exc
        if isinstance(last_exc, httpx.TimeoutException):
            raise LLMConnectionError(
                f"FLM request to {url} timed out after "
                f"{self._max_retries + 1} attempts"
            ) from last_exc
        raise LLMGenerationError(
            f"FLM request failed after {self._max_retries + 1} attempts"
        ) from last_exc