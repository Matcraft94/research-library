"""Tests for the LLM provider module.

Tests cover:
  - LLMConfig dataclass
  - BaseLLMProvider interface
  - OllamaProvider (with mocked HTTP)
  - OpenAICompatibleProvider (with mocked HTTP)
  - Registry (get_provider, get_provider_by_name, register_provider)
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

# We import directly from the module files to avoid package-path issues
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from core.llm.base import (
    BaseLLMProvider,
    LLMConfig,
    LLMConnectionError,
    LLMEmbeddingError,
    LLMGenerationError,
    LLMJsonParseError,
)
from core.llm.flm import FLMProvider
from core.llm.ollama import OllamaProvider
from core.llm.openai_compat import OpenAICompatibleProvider
from core.llm.registry import (
    get_provider,
    get_provider_by_name,
    list_providers,
    register_provider,
)


# ==================================================================
# Fixtures
# ==================================================================


def _ollama_config() -> LLMConfig:
    return LLMConfig(
        provider="ollama",
        model="llama3.2",
        base_url="http://localhost:11434/v1",
        temperature=0.3,
        max_tokens=2048,
        request_timeout=60,
    )


def _openai_config() -> LLMConfig:
    return LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test-key",
        temperature=0.3,
        max_tokens=2048,
        request_timeout=60,
    )


def _flm_config() -> LLMConfig:
    return LLMConfig(
        provider="flm",
        model="qwen3.5:9b",
        base_url="http://localhost:52625/v1",
        temperature=0.3,
        max_tokens=2048,
        request_timeout=60,
        extra={"pmode": "performance", "auto_start": False},
    )


def _mock_response(
    status_code: int = 200,
    json_data: dict[str, Any] | None = None,
) -> httpx.Response:
    """Create a mock httpx.Response."""
    if json_data is None:
        json_data = {}
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.json.return_value = json_data
    response.raise_for_status = MagicMock()
    if status_code >= 400:
        error_response = MagicMock()
        error_response.status_code = status_code
        error_response.text = json.dumps(json_data)
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}",
            request=MagicMock(),
            response=error_response,
        )
    return response


def _chat_response(content: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "index": 0,
                "finish_reason": "stop",
            }
        ],
        "model": "test",
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }


def _embed_response(embeddings: list[list[float]]) -> dict[str, Any]:
    return {
        "data": [
            {"embedding": emb, "index": i} for i, emb in enumerate(embeddings)
        ],
        "model": "test",
        "usage": {"prompt_tokens": 10, "total_tokens": 10},
    }


# ==================================================================
# LLMConfig tests
# ==================================================================


class TestLLMConfig:
    def test_default_values(self) -> None:
        config = LLMConfig(provider="test", model="test-model")
        assert config.provider == "test"
        assert config.model == "test-model"
        assert config.base_url == "http://localhost:11434/v1"
        assert config.api_key is None
        assert config.temperature == 0.3
        assert config.max_tokens == 2048
        assert config.request_timeout == 60
        assert config.extra == {}

    def test_custom_values(self) -> None:
        config = LLMConfig(
            provider="openai",
            model="gpt-4",
            base_url="https://api.openai.com/v1",
            api_key="sk-123",
            temperature=0.7,
            max_tokens=4096,
            request_timeout=120,
            extra={"organization": "org-123"},
        )
        assert config.api_key == "sk-123"
        assert config.temperature == 0.7
        assert config.extra["organization"] == "org-123"

    def test_frozen(self) -> None:
        config = LLMConfig(provider="test", model="m")
        with pytest.raises(AttributeError):
            config.provider = "other"  # type: ignore[misc]


# ==================================================================
# BaseLLMProvider tests
# ==================================================================


class TestBaseLLMProvider:
    def test_cannot_instantiate_directly(self) -> None:
        config = _ollama_config()
        with pytest.raises(TypeError):
            BaseLLMProvider(config)  # type: ignore[abstract]

    def test_properties(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        assert provider.config is config
        assert provider.provider_name == "ollama"
        assert provider.model == "llama3.2"

    @pytest.mark.asyncio
    async def test_context_manager(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        async with provider as p:
            assert p is provider


# ==================================================================
# OllamaProvider tests
# ==================================================================


class TestOllamaProvider:
    @pytest.mark.asyncio
    async def test_generate_success(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        mock_resp = _mock_response(200, _chat_response("Hello world"))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
            result = await provider.generate("Say hello")
            assert result == "Hello world"

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_with_system_prompt(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        mock_resp = _mock_response(200, _chat_response("Summarized"))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp) as mock_req:
            result = await provider.generate("Summarize", system="You are a librarian")
            assert result == "Summarized"
            # Verify system message was included
            call_kwargs = mock_req.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert any(m["role"] == "system" for m in payload["messages"])

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_temperature_override(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        mock_resp = _mock_response(200, _chat_response("test"))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp) as mock_req:
            await provider.generate("test", temperature=0.9)
            call_kwargs = mock_req.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert payload["temperature"] == 0.9

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_json_success(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        json_content = json.dumps({"concepts": ["AI", "ML"]})
        mock_resp = _mock_response(200, _chat_response(json_content))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp) as mock_req:
            result = await provider.generate_json("Extract concepts")
            assert result == {"concepts": ["AI", "ML"]}
            # Verify format: json was set
            call_kwargs = mock_req.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert payload.get("format") == "json"

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_json_with_schema(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        json_content = json.dumps({"title": "Test", "author": "Author"})
        mock_resp = _mock_response(200, _chat_response(json_content))

        schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "author": {"type": "string"},
            },
        }

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
            result = await provider.generate_json("Extract", schema=schema)
            assert result["title"] == "Test"

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_json_parse_error(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        mock_resp = _mock_response(200, _chat_response("not json at all"))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
            with pytest.raises(LLMJsonParseError):
                await provider.generate_json("Extract")

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_json_from_markdown_fenced(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        fenced = '```json\n{"key": "value"}\n```'
        mock_resp = _mock_response(200, _chat_response(fenced))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
            result = await provider.generate_json("test")
            assert result == {"key": "value"}

        await provider.close()

    @pytest.mark.asyncio
    async def test_embed_success(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        mock_resp = _mock_response(200, _embed_response(embeddings))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
            result = await provider.embed(["hello", "world"])
            assert result == embeddings

        await provider.close()

    @pytest.mark.asyncio
    async def test_embed_empty_list(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)
        result = await provider.embed([])
        assert result == []
        await provider.close()

    @pytest.mark.asyncio
    async def test_connection_error(self) -> None:
        config = _ollama_config()
        config = LLMConfig(
            provider="ollama",
            model="llama3.2",
            extra={"max_retries": 1},
        )
        provider = OllamaProvider(config)

        with patch.object(
            provider._client,
            "request",
            new_callable=AsyncMock,
            side_effect=httpx.ConnectError("Connection refused"),
        ):
            with pytest.raises(LLMConnectionError, match="Cannot connect"):
                await provider.generate("test")

        await provider.close()

    @pytest.mark.asyncio
    async def test_timeout_error(self) -> None:
        config = LLMConfig(
            provider="ollama",
            model="llama3.2",
            extra={"max_retries": 1},
        )
        provider = OllamaProvider(config)

        with patch.object(
            provider._client,
            "request",
            new_callable=AsyncMock,
            side_effect=httpx.TimeoutException("timed out"),
        ):
            with pytest.raises(LLMConnectionError, match="timed out"):
                await provider.generate("test")

        await provider.close()

    @pytest.mark.asyncio
    async def test_non_retryable_error(self) -> None:
        config = _ollama_config()
        provider = OllamaProvider(config)

        error_resp = MagicMock()
        error_resp.status_code = 401
        error_resp.text = "Unauthorized"

        with patch.object(
            provider._client,
            "request",
            new_callable=AsyncMock,
            side_effect=httpx.HTTPStatusError(
                "401",
                request=MagicMock(),
                response=error_resp,
            ),
        ):
            with pytest.raises(LLMGenerationError, match="HTTP 401"):
                await provider.generate("test")

        await provider.close()


# ==================================================================
# OpenAICompatibleProvider tests
# ==================================================================


class TestOpenAICompatibleProvider:
    @pytest.mark.asyncio
    async def test_generate_success(self) -> None:
        config = _openai_config()
        provider = OpenAICompatibleProvider(config)
        mock_resp = _mock_response(200, _chat_response("Response text"))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp) as mock_req:
            result = await provider.generate("Hello")
            assert result == "Response text"
            # Verify Authorization header was set
            headers = provider._client.headers
            assert "Authorization" in headers
            assert headers["Authorization"] == "Bearer sk-test-key"

        await provider.close()

    @pytest.mark.asyncio
    async def test_generate_json_with_response_format(self) -> None:
        config = _openai_config()
        provider = OpenAICompatibleProvider(config)
        json_content = json.dumps({"result": True})
        mock_resp = _mock_response(200, _chat_response(json_content))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp) as mock_req:
            result = await provider.generate_json("test")
            assert result == {"result": True}
            call_kwargs = mock_req.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert payload.get("response_format") == {"type": "json_object"}

        await provider.close()

    @pytest.mark.asyncio
    async def test_embed_success(self) -> None:
        config = _openai_config()
        provider = OpenAICompatibleProvider(config)
        embeddings = [[0.1, 0.2], [0.3, 0.4]]
        mock_resp = _mock_response(200, _embed_response(embeddings))

        with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
            result = await provider.embed(["hello", "world"])
            assert result == embeddings

        await provider.close()

    @pytest.mark.asyncio
    async def test_no_api_key_no_auth_header(self) -> None:
        config = LLMConfig(
            provider="openai",
            model="test",
            base_url="https://api.example.com/v1",
            api_key=None,
        )
        provider = OpenAICompatibleProvider(config)
        headers = provider._client.headers
        assert "Authorization" not in headers
        await provider.close()

    @pytest.mark.asyncio
    async def test_organization_header(self) -> None:
        config = LLMConfig(
            provider="openai",
            model="test",
            api_key="sk-test",
            extra={"organization": "org-123"},
        )
        provider = OpenAICompatibleProvider(config)
        headers = provider._client.headers
        assert headers.get("OpenAI-Organization") == "org-123"
        await provider.close()


# ==================================================================
# Registry tests
# ==================================================================


class TestRegistry:
    def test_get_ollama_provider(self) -> None:
        config = {"provider": "ollama", "model": "llama3.2"}
        provider = get_provider(config)
        assert isinstance(provider, OllamaProvider)
        assert provider.model == "llama3.2"

    def test_get_openai_provider(self) -> None:
        config = {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": "sk-test",
        }
        provider = get_provider(config)
        assert isinstance(provider, OpenAICompatibleProvider)

    def test_get_kimi_provider(self) -> None:
        config = {
            "provider": "kimi",
            "model": "moonshot-v1-8k",
            "api_key": "test-key",
        }
        provider = get_provider(config)
        assert isinstance(provider, OpenAICompatibleProvider)
        assert "moonshot" in provider.config.base_url

    def test_get_glm_provider(self) -> None:
        config = {
            "provider": "glm",
            "model": "glm-4-flash",
            "api_key": "test-key",
        }
        provider = get_provider(config)
        assert isinstance(provider, OpenAICompatibleProvider)
        assert "bigmodel" in provider.config.base_url

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            get_provider({"provider": "nonexistent", "model": "test"})

    def test_get_provider_by_name(self) -> None:
        provider = get_provider_by_name("ollama", model="llama3.2")
        assert isinstance(provider, OllamaProvider)

    def test_get_provider_by_name_with_api_key(self) -> None:
        provider = get_provider_by_name(
            "openai",
            model="gpt-4o-mini",
            api_key="sk-test",
        )
        assert isinstance(provider, OpenAICompatibleProvider)

    def test_get_provider_by_name_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            get_provider_by_name("unknown", model="test")

    def test_list_providers(self) -> None:
        providers = list_providers()
        assert "ollama" in providers
        assert "openai" in providers
        assert "kimi" in providers
        assert "glm" in providers
        assert "claude" in providers

    def test_register_custom_provider(self) -> None:
        class CustomProvider(BaseLLMProvider):
            async def generate(self, prompt, *, system=None, temperature=None, max_tokens=None):
                return "custom"
            async def generate_json(self, prompt, *, system=None, schema=None, temperature=None, max_tokens=None):
                return {}
            async def embed(self, texts):
                return []

        register_provider("custom", CustomProvider)
        assert "custom" in list_providers()

        provider = get_provider_by_name("custom", model="custom-model")
        assert isinstance(provider, CustomProvider)

    def test_register_non_provider_raises(self) -> None:
        with pytest.raises(TypeError, match="BaseLLMProvider"):
            register_provider("bad", str)  # type: ignore[arg-type]

    def test_extra_keys_passed_through(self) -> None:
        config = {
            "provider": "ollama",
            "model": "llama3.2",
            "max_retries": 5,
            "custom_option": "value",
        }
        provider = get_provider(config)
        assert provider.config.extra["max_retries"] == 5
        assert provider.config.extra["custom_option"] == "value"

    def test_default_base_url_inference(self) -> None:
        provider = get_provider_by_name("kimi", model="moonshot-v1-8k", api_key="test")
        assert "moonshot" in provider.config.base_url

        provider = get_provider_by_name("openai", model="gpt-4o", api_key="test")
        assert "api.openai.com" in provider.config.base_url

    def test_flm_provider_registered(self) -> None:
        providers = list_providers()
        assert "flm" in providers

    def test_flm_default_base_url(self) -> None:
        provider = get_provider_by_name("flm", model="qwen3.5:9b")
        assert provider.config.base_url == "http://localhost:52625/v1"

    def test_flm_extra_options(self) -> None:
        provider = get_provider({
            "provider": "flm",
            "model": "qwen3.5:9b",
            "pmode": "turbo",
            "auto_start": False,
            "max_retries": 5,
        })
        assert provider.config.extra["pmode"] == "turbo"
        assert provider.config.extra["auto_start"] is False
        assert provider.config.extra["max_retries"] == 5


# ==================================================================
# FLMProvider tests
# ==================================================================


class TestFLMProvider:
    def test_generate_success(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)
            mock_resp = _mock_response(200, _chat_response("Hello from FLM"))

            with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
                result = await provider.generate("Say hello")
                assert result == "Hello from FLM"

            await provider.close()

        asyncio.run(_test())

    def test_generate_with_system_prompt(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)
            mock_resp = _mock_response(200, _chat_response("System acknowledged"))

            with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
                result = await provider.generate("Test", system="You are a test assistant")
                assert result == "System acknowledged"

            await provider.close()

        asyncio.run(_test())

    def test_generate_json_success(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)
            mock_resp = _mock_response(200, _chat_response('{"key": "value"}'))

            with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
                result = await provider.generate_json("Return JSON")
                assert result == {"key": "value"}

            await provider.close()

        asyncio.run(_test())

    def test_embed_success(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)
            embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
            mock_resp = _mock_response(200, _embed_response(embeddings))

            with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
                result = await provider.embed(["hello", "world"])
                assert len(result) == 2
                assert result[0] == [0.1, 0.2, 0.3]
                assert result[1] == [0.4, 0.5, 0.6]

            await provider.close()

        asyncio.run(_test())

    def test_embed_empty_list(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)
            result = await provider.embed([])
            assert result == []
            await provider.close()

        asyncio.run(_test())

    def test_connection_error(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)

            with patch.object(
                provider._client, "request", new_callable=AsyncMock,
                side_effect=httpx.ConnectError("Connection refused")
            ):
                with pytest.raises(LLMConnectionError):
                    await provider.generate("Test")

            await provider.close()

        asyncio.run(_test())

    def test_http_error_non_retryable(self) -> None:
        import asyncio

        async def _test():
            config = _flm_config()
            provider = FLMProvider(config)
            mock_resp = _mock_response(404, {"error": "Not found"})

            with patch.object(provider._client, "request", new_callable=AsyncMock, return_value=mock_resp):
                with pytest.raises(LLMGenerationError):
                    await provider.generate("Test")

            await provider.close()

        asyncio.run(_test())

    def test_pmode_validation(self) -> None:
        config = LLMConfig(
            provider="flm",
            model="qwen3.5:9b",
            extra={"pmode": "invalid_mode", "auto_start": False},
        )
        provider = FLMProvider(config)
        # Should fall back to default "performance"
        assert provider._pmode == "performance"
        # No need to close since we didn't start the server

    def test_provider_name(self) -> None:
        config = _flm_config()
        provider = FLMProvider(config)
        assert provider.provider_name == "flm"
        assert provider.model == "qwen3.5:9b"
