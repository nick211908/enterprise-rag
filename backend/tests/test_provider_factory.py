"""
tests/test_provider_factory.py — Tests for provider factory, OpenAI-compatible,
Gemini, and SentenceTransformer fallback embedding providers.
"""
from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from app.core.config import EmbeddingProviderType, Settings, get_settings
from app.providers.base import GenerationResult, Message, TokenUsage
from app.providers.factory import get_embedding_provider, get_llm_provider
from app.providers.gemini import GeminiEmbeddingProvider
from app.providers.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMProvider,
)
from app.providers.sentence_transformer import SentenceTransformerEmbeddingProvider


class TestConfigProviderEnum:
    def test_enum_normalization(self) -> None:
        s1 = Settings(
            database_url=SecretStr("postgresql+asyncpg://u:p@localhost/db"),
            embed_provider=EmbeddingProviderType.OPENAI,
        )
        assert s1.embed_provider == EmbeddingProviderType.OPENAI

        s2 = Settings(
            database_url=SecretStr("postgresql+asyncpg://u:p@localhost/db"),
            embed_provider="sentence-transformer",  # type: ignore[arg-type]
        )
        assert s2.embed_provider == EmbeddingProviderType.SENTENCE_TRANSFORMER

        s3 = Settings(
            database_url=SecretStr("postgresql+asyncpg://u:p@localhost/db"),
            embed_provider="sentence_transformer",  # type: ignore[arg-type]
        )
        assert s3.embed_provider == EmbeddingProviderType.SENTENCE_TRANSFORMER

        s4 = Settings(
            database_url=SecretStr("postgresql+asyncpg://u:p@localhost/db"),
            embed_provider="gemini",  # type: ignore[arg-type]
        )
        assert s4.embed_provider == EmbeddingProviderType.GEMINI

        s5 = Settings(
            database_url=SecretStr("postgresql+asyncpg://u:p@localhost/db"),
            embed_provider="nvidia",  # type: ignore[arg-type]
        )
        assert s5.embed_provider == EmbeddingProviderType.OPENAI


class TestProviderFactory:
    def test_llm_factory_openai(self) -> None:
        with patch.object(get_settings(), "llm_provider", "openai"):
            provider = get_llm_provider()
            assert isinstance(provider, OpenAICompatibleLLMProvider)

    def test_llm_factory_ollama(self) -> None:
        with patch.object(get_settings(), "llm_provider", "ollama"):
            from app.providers.ollama import OllamaLLMProvider

            provider = get_llm_provider()
            assert isinstance(provider, OllamaLLMProvider)

    def test_embedding_factory_openai_with_key(self) -> None:
        with (
            patch.object(get_settings(), "embed_provider", EmbeddingProviderType.OPENAI),
            patch.object(get_settings(), "openai_embed_api_key", SecretStr("test-key")),
            patch.object(get_settings(), "llm_api_key", None),
            patch.object(get_settings(), "nvidia_api_key", None),
        ):
            provider = get_embedding_provider()
            assert isinstance(provider, OpenAICompatibleEmbeddingProvider)

    def test_embedding_factory_openai_missing_key_fallback(self) -> None:
        with (
            patch.object(get_settings(), "embed_provider", EmbeddingProviderType.OPENAI),
            patch.object(get_settings(), "openai_embed_api_key", None),
            patch.object(get_settings(), "llm_api_key", None),
            patch.object(get_settings(), "nvidia_api_key", None),
        ):
            provider = get_embedding_provider()
            assert isinstance(provider, SentenceTransformerEmbeddingProvider)

    def test_embedding_factory_gemini_with_key(self) -> None:
        with (
            patch.object(get_settings(), "embed_provider", EmbeddingProviderType.GEMINI),
            patch.object(get_settings(), "gemini_api_key", SecretStr("test-gemini-key")),
        ):
            provider = get_embedding_provider()
            assert isinstance(provider, GeminiEmbeddingProvider)

    def test_embedding_factory_gemini_missing_key_fallback(self) -> None:
        with (
            patch.object(get_settings(), "embed_provider", EmbeddingProviderType.GEMINI),
            patch.object(get_settings(), "gemini_api_key", None),
        ):
            provider = get_embedding_provider()
            assert isinstance(provider, SentenceTransformerEmbeddingProvider)

    def test_embedding_factory_sentence_transformer(self) -> None:
        with patch.object(
            get_settings(),
            "embed_provider",
            EmbeddingProviderType.SENTENCE_TRANSFORMER,
        ):
            provider = get_embedding_provider()
            assert isinstance(provider, SentenceTransformerEmbeddingProvider)

    def test_factories_cache_singletons_for_unchanged_config(self) -> None:
        assert get_llm_provider() is get_llm_provider()
        assert get_embedding_provider() is get_embedding_provider()


class TestOpenAICompatibleLLMProvider:
    @pytest.mark.asyncio
    async def test_generate_non_streaming(self) -> None:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Answer from OpenAI-compatible LLM"
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5
        mock_response.usage.total_tokens = 15

        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAICompatibleLLMProvider(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-4o-mini",
        )
        provider._client = mock_client

        result = await provider.generate([Message(role="user", content="Hello")])
        assert isinstance(result, GenerationResult)
        assert result.answer == "Answer from OpenAI-compatible LLM"
        assert result.model == "gpt-4o-mini"
        assert result.usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_generate_streaming(self) -> None:
        async def fake_stream() -> AsyncGenerator[MagicMock, None]:
            for token in ["Hello", " ", "World"]:
                chunk = MagicMock()
                chunk.choices = [MagicMock()]
                chunk.choices[0].delta.content = token
                yield chunk
            # Final usage/keepalive chunk often has empty choices in NIM/OpenAI streams
            trailing = MagicMock()
            empty_choices: list[MagicMock] = []
            trailing.choices = empty_choices
            yield trailing

        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = fake_stream()

        provider = OpenAICompatibleLLMProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="test-key",
            model="llama-3.3-70b-versatile",
        )
        provider._client = mock_client

        stream_iter = await provider.generate(
            [Message(role="user", content="Hi")], stream=True
        )
        assert isinstance(stream_iter, AsyncIterator)
        tokens = [t async for t in stream_iter]
        assert "".join(tokens) == "Hello World"

    @pytest.mark.asyncio
    async def test_stream_with_usage_captures_tokens(self) -> None:
        async def fake_stream() -> AsyncGenerator[MagicMock, None]:
            c1 = MagicMock()
            c1.choices = [MagicMock()]
            c1.choices[0].delta.content = "Hi"
            c1.usage = None
            yield c1

            c2 = MagicMock()
            empty_choices: list[MagicMock] = []
            c2.choices = empty_choices
            c2.usage = MagicMock(prompt_tokens=12, completion_tokens=3, total_tokens=15)
            yield c2

        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = fake_stream()

        provider = OpenAICompatibleLLMProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="test-key",
            model="llama-3.3-70b-versatile",
        )
        provider._client = mock_client

        deltas: list[str] = []
        captured_usage: TokenUsage | None = None
        async for delta, usage in provider.stream_with_usage([Message(role="user", content="Hi")]):
            if delta:
                deltas.append(delta)
            if usage is not None:
                captured_usage = usage

        assert "".join(deltas) == "Hi"
        assert captured_usage is not None
        assert captured_usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_health_check(self) -> None:
        mock_client = AsyncMock()
        mock_client.models.list.return_value = MagicMock(data=[MagicMock()])

        provider = OpenAICompatibleLLMProvider(
            base_url="https://api.deepseek.com/v1",
            api_key="test-key",
            model="deepseek-chat",
        )
        provider._client = mock_client

        assert await provider.health_check() is True

        provider_no_key = OpenAICompatibleLLMProvider(
            base_url="https://api.deepseek.com/v1",
            api_key="",
            model="deepseek-chat",
        )
        assert await provider_no_key.health_check() is False


class TestGeminiEmbeddingProvider:
    @pytest.mark.asyncio
    async def test_gemini_embed_batch(self) -> None:
        provider = GeminiEmbeddingProvider(
            api_key="test-key",
            model="text-embedding-004",
            dimension=768,
        )

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "embeddings": [
                {"values": [0.1] * 768},
                {"values": [0.2] * 768},
            ]
        }

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_resp
            result = await provider.embed(["chunk 1", "chunk 2"])

            assert len(result.embeddings) == 2
            assert len(result.embeddings[0]) == 768
            assert result.model == "text-embedding-004"
            assert mock_post.called

    @pytest.mark.asyncio
    async def test_gemini_embed_query(self) -> None:
        provider = GeminiEmbeddingProvider(
            api_key="test-key",
            model="text-embedding-004",
            dimension=768,
        )

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "embedding": {"values": [0.5] * 768}
        }

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_resp
            query_vec = await provider.embed_query("search query")

            assert len(query_vec) == 768
            assert query_vec[0] == 0.5


class TestSentenceTransformerEmbeddingProvider:
    @pytest.mark.asyncio
    async def test_sentence_transformer_embed(self) -> None:
        import numpy as np

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

        provider = SentenceTransformerEmbeddingProvider(
            model="all-MiniLM-L6-v2",
            dimension=384,
        )
        provider._model_instance = mock_st

        result = await provider.embed(["text 1", "text 2"])
        assert len(result.embeddings) == 2
        assert result.embeddings[0] == [0.1, 0.2, 0.3]
        assert provider.dimension() == 384
        assert provider.model_name == "all-MiniLM-L6-v2"

    @pytest.mark.asyncio
    async def test_sentence_transformer_embed_query(self) -> None:
        import numpy as np

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([0.7, 0.8, 0.9])

        provider = SentenceTransformerEmbeddingProvider(
            model="all-MiniLM-L6-v2",
            dimension=384,
        )
        provider._model_instance = mock_st

        vec = await provider.embed_query("query test")
        assert vec == [0.7, 0.8, 0.9]

