"""
app/providers/ollama.py — Ollama-backed LLM and Embedding providers.

Ollama exposes an OpenAI-compatible /v1 endpoint, so we use the
openai Python SDK pointed at http://localhost:11434/v1 — no API key needed.

Both providers perform a health check on first use and log model info.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import httpx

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

# TYPE_CHECKING guard: AsyncOpenAI is imported only for the type checker.
# At runtime we lazy-import inside _get_client() so the `openai` package
# is not required until Phase 10 when generation is actually wired up.
if TYPE_CHECKING:
    from openai import AsyncOpenAI

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Ollama LLM  (uses OpenAI-compatible /v1/chat/completions)
# ---------------------------------------------------------------------------

class OllamaLLMProvider(LLMProvider):
    """
    Local LLM via Ollama.  Uses the openai SDK's AsyncOpenAI client
    pointing at Ollama's OpenAI-compatible endpoint — zero cloud traffic.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._model = settings.ollama_llm_model
        self._base_url = settings.ollama_base_url
        self._timeout = settings.ollama_timeout
        # Annotated as AsyncOpenAI so the type checker understands _get_client().
        # Lazily populated on first call — openai package not required until Phase 10.
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        """Return (and cache) an AsyncOpenAI client pointed at Ollama's /v1 endpoint."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI as _AsyncOpenAI  # noqa: PLC0415
                self._client = _AsyncOpenAI(
                    base_url=f"{self._base_url}/v1",
                    api_key="ollama",   # Ollama validates presence, ignores value
                    timeout=self._timeout,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "openai package not installed. Run: uv add openai"
                ) from exc
        return self._client

    @property
    def model_name(self) -> str:
        return self._model

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self._base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    async def generate(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> GenerationResult | AsyncIterator[str]:
        # _get_client() now returns AsyncOpenAI — .chat is visible to the type checker
        client = self._get_client()
        payload: list[Any] = [{"role": m.role, "content": m.content} for m in messages]
        t0 = time.monotonic()

        response = await client.chat.completions.create(
            model=self._model,
            messages=payload,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )

        if stream:
            # Return async generator of string token chunks
            async def _stream_chunks() -> AsyncIterator[str]:
                async for chunk in response:  # type: ignore[union-attr]
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta

            return _stream_chunks()

        latency_ms = (time.monotonic() - t0) * 1000
        usage = response.usage  # type: ignore[union-attr]
        return GenerationResult(
            answer=response.choices[0].message.content or "",  # type: ignore[union-attr]
            model=self._model,
            usage=TokenUsage(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
            ),
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Ollama Embedding  (uses /api/embeddings endpoint directly)
# ---------------------------------------------------------------------------

_EMBED_DIMENSIONS: dict[str, int] = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
}


class OllamaEmbeddingProvider(EmbeddingProvider):
    """
    Local embedding via Ollama's /api/embeddings endpoint.
    All data stays on-machine — no external API calls.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._model = settings.ollama_embed_model
        self._base_url = settings.ollama_base_url
        self._timeout = settings.ollama_timeout
        self._dim = settings.ollama_embed_dimension

    @property
    def model_name(self) -> str:
        return self._model

    def dimension(self) -> int:
        return self._dim

    async def _embed_single(self, client: httpx.AsyncClient, text: str) -> list[float]:
        response = await client.post(
            f"{self._base_url}/api/embeddings",
            json={"model": self._model, "prompt": text},
            timeout=self._timeout,
        )
        response.raise_for_status()
        return response.json()["embedding"]  # type: ignore[no-any-return]

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        t0 = time.monotonic()
        async with httpx.AsyncClient() as client:
            # Ollama processes embeddings sequentially; gather keeps it tidy
            embeddings = await asyncio.gather(
                *[self._embed_single(client, text) for text in texts]
            )
        return EmbeddingResult(
            embeddings=list(embeddings),
            model=self._model,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

    async def embed_query(self, query: str) -> list[float]:
        result = await self.embed([query])
        return result.embeddings[0]

    async def health_check(self) -> bool:
        try:
            result = await self.embed(["health check"])
            return len(result.embeddings[0]) == self._dim
        except Exception:
            return False
