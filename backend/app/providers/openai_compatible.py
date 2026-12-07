"""
app/providers/openai_compatible.py — Generic OpenAI-compatible LLM and Embedding providers.

Works with any OpenAI-compatible endpoint: NVIDIA NIM, Groq, DeepSeek, OpenAI, vLLM, etc.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

from openai.types.chat import ChatCompletionMessageParam

from app.core.config import get_settings
from app.core.logging import get_logger
from app.providers.base import (
    EmbeddingProvider,
    EmbeddingResult,
    GenerationResult,
    LLMProvider,
    Message,
    TokenUsage,
)

if TYPE_CHECKING:
    from openai import AsyncOpenAI

logger = get_logger(__name__)


class OpenAICompatibleLLMProvider(LLMProvider):
    """
    Cloud or self-hosted LLM inference via any OpenAI-compatible API
    (e.g. NVIDIA NIM, Groq, DeepSeek, OpenAI).
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.llm_model or settings.nvidia_llm_model
        self._base_url = base_url or settings.llm_base_url or settings.nvidia_base_url
        self._timeout = timeout or settings.llm_timeout

        if api_key is not None:
            self._api_key = api_key
        else:
            resolved = settings.resolved_llm_api_key
            self._api_key = resolved.get_secret_value().strip() if resolved else ""

        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            from openai import AsyncOpenAI as _AsyncOpenAI

            self._client = _AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._timeout,
            )
        return self._client

    @property
    def model_name(self) -> str:
        return self._model

    async def health_check(self) -> bool:
        if not self._api_key:
            return False
        try:
            client = self._get_client()
            models = await client.models.list()
            return len(models.data) > 0
        except Exception as exc:
            logger.warning("openai_compatible_llm_health_check_failed", error=str(exc))
            return False

    async def generate(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> GenerationResult | AsyncIterator[str]:
        client = self._get_client()
        formatted_messages = cast(
            list[ChatCompletionMessageParam],
            [{"role": m.role, "content": m.content} for m in messages],
        )

        if stream:
            stream_resp = await client.chat.completions.create(
                model=self._model,
                messages=formatted_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )

            async def _stream_chunks() -> AsyncIterator[str]:
                async for chunk in stream_resp:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta

            return _stream_chunks()

        t0 = time.monotonic()
        response = await client.chat.completions.create(
            model=self._model,
            messages=formatted_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        latency_ms = (time.monotonic() - t0) * 1000
        usage = response.usage
        answer = (response.choices[0].message.content or "") if response.choices else ""
        return GenerationResult(
            answer=answer,
            model=self._model,
            usage=TokenUsage(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
            ),
            latency_ms=latency_ms,
        )

    async def stream_with_usage(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[tuple[str | None, TokenUsage | None]]:
        """Stream `(delta, None)` chunks followed by `(None, TokenUsage)` when reported."""
        client = self._get_client()
        formatted_messages = cast(
            list[ChatCompletionMessageParam],
            [{"role": m.role, "content": m.content} for m in messages],
        )
        try:
            stream_resp = await client.chat.completions.create(
                model=self._model,
                messages=formatted_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
        except Exception:
            stream_resp = await client.chat.completions.create(
                model=self._model,
                messages=formatted_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )

        async for chunk in stream_resp:
            usage_obj = chunk.usage
            if usage_obj is not None:
                yield (
                    None,
                    TokenUsage(
                        prompt_tokens=usage_obj.prompt_tokens or 0,
                        completion_tokens=usage_obj.completion_tokens or 0,
                        total_tokens=usage_obj.total_tokens or 0,
                    ),
                )
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield (delta, None)


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """
    Vector embeddings via any OpenAI-compatible API (NVIDIA NIM, OpenAI, etc.).
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.openai_embed_model or settings.nvidia_embed_model
        self._dim = (
            dimension
            or settings.openai_embed_dimension
            or settings.nvidia_embed_dimension
        )
        self._base_url = (
            base_url
            or settings.openai_embed_base_url
            or settings.llm_base_url
            or settings.nvidia_base_url
        )
        self._timeout = timeout or settings.llm_timeout

        if api_key is not None:
            self._api_key = api_key
        else:
            resolved = settings.resolved_embed_api_key
            self._api_key = resolved.get_secret_value().strip() if resolved else ""

        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            from openai import AsyncOpenAI as _AsyncOpenAI

            self._client = _AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._timeout,
            )
        return self._client

    @property
    def model_name(self) -> str:
        return self._model

    def dimension(self) -> int:
        return self._dim

    async def _embed_single(
        self, client: AsyncOpenAI, text: str, input_type: str | None = None
    ) -> list[float]:
        kwargs: dict[str, Any] = {
            "input": [text],
            "model": self._model,
        }
        # Add extra_body for NVIDIA NIM models when appropriate
        if "nvidia" in self._base_url.lower() or "nemotron" in self._model.lower():
            kwargs["extra_body"] = {
                "input_type": input_type or "passage",
                "truncate": "END",
            }

        response = await client.embeddings.create(**kwargs)
        return response.data[0].embedding

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(embeddings=[], model=self._model, latency_ms=0.0)

        client = self._get_client()
        t0 = time.monotonic()
        embeddings = await asyncio.gather(
            *[self._embed_single(client, text, input_type="passage") for text in texts]
        )
        return EmbeddingResult(
            embeddings=list(embeddings),
            model=self._model,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

    async def embed_query(self, query: str) -> list[float]:
        client = self._get_client()
        return await self._embed_single(client, query, input_type="query")

    async def health_check(self) -> bool:
        if not self._api_key:
            return False
        try:
            res = await self.embed(["health check"])
            return len(res.embeddings) > 0 and len(res.embeddings[0]) > 0
        except Exception as exc:
            logger.warning("openai_compatible_embed_health_check_failed", error=str(exc))
            return False

