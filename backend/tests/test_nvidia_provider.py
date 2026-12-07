"""
tests/test_nvidia_provider.py — unit tests for NVIDIA NIM providers.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from app.core.config import EmbeddingProviderType, get_settings
from app.providers.factory import get_embedding_provider, get_llm_provider
from app.providers.nvidia import NvidiaEmbeddingProvider, NvidiaLLMProvider


class TestNvidiaLLMProvider:
    @pytest.mark.asyncio
    async def test_generate_success(self) -> None:
        provider = NvidiaLLMProvider(model="meta/llama-3.3-70b-instruct")

        mock_choice = MagicMock()
        mock_choice.message.content = "Contextual RAG answer"
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_resp.usage.prompt_tokens = 10
        mock_resp.usage.completion_tokens = 5
        mock_resp.usage.total_tokens = 15

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)

        with patch.object(provider, "_get_client", return_value=mock_client):
            from app.providers.base import Message

            result = await provider.generate(
                [Message(role="user", content="Test prompt")],
                temperature=0.0,
            )

        from app.providers.base import GenerationResult

        assert isinstance(result, GenerationResult)
        assert result.answer == "Contextual RAG answer"
        assert result.model == "meta/llama-3.3-70b-instruct"
        assert result.usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_health_check_true(self) -> None:
        provider = NvidiaLLMProvider()
        mock_client = AsyncMock()
        mock_model = MagicMock(id="test-model")
        mock_models = MagicMock(data=[mock_model])
        mock_client.models.list = AsyncMock(return_value=mock_models)

        with patch.object(provider, "_get_client", return_value=mock_client):
            is_healthy = await provider.health_check()

        assert is_healthy is True


class TestNvidiaEmbeddingProvider:
    @pytest.mark.asyncio
    async def test_embed_success(self) -> None:
        provider = NvidiaEmbeddingProvider(model="snowflake/arctic-embed-l", dimension=1024)

        mock_data = [MagicMock(embedding=[0.1] * 1024)]
        mock_resp = MagicMock(data=mock_data)

        mock_client = AsyncMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_resp)

        with patch.object(provider, "_get_client", return_value=mock_client):
            result = await provider.embed(["Test chunk text"])

        assert len(result.embeddings) == 1
        assert len(result.embeddings[0]) == 1024
        assert result.model == "snowflake/arctic-embed-l"

    @pytest.mark.asyncio
    async def test_embed_query_success(self) -> None:
        provider = NvidiaEmbeddingProvider(model="snowflake/arctic-embed-l", dimension=1024)

        mock_data = [MagicMock(embedding=[0.5] * 1024)]
        mock_resp = MagicMock(data=mock_data)

        mock_client = AsyncMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_resp)

        with patch.object(provider, "_get_client", return_value=mock_client):
            vector = await provider.embed_query("User search query")

        assert len(vector) == 1024
        assert vector[0] == 0.5


class TestProviderFactory:
    def test_factory_returns_nvidia_providers(self) -> None:
        settings = get_settings()
        with (
            patch.object(settings, "llm_provider", "openai"),
            patch.object(settings, "embed_provider", EmbeddingProviderType.OPENAI),
            patch.object(settings, "openai_embed_api_key", SecretStr("test-key")),
            patch.object(settings, "llm_api_key", SecretStr("test-key")),
        ):
            llm = get_llm_provider()
            embed = get_embedding_provider()

        assert isinstance(llm, NvidiaLLMProvider)
        assert isinstance(embed, NvidiaEmbeddingProvider)

