"""
app/providers/sentence_transformer.py — Local CPU fallback embedding provider
using sentence-transformers.
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, cast

from app.core.config import get_settings
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider, EmbeddingResult

logger = get_logger(__name__)

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """
    Lightweight local CPU embedding provider using SentenceTransformers.
    Zero external API calls, zero API keys required, ideal fallback.
    """

    def __init__(
        self,
        model: str | None = None,
        dimension: int | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.sentence_transformer_model
        self._dim = dimension or settings.sentence_transformer_dimension
        self._model_instance: Any = None

    def _load_model(self) -> Any:
        if self._model_instance is not None:
            return self._model_instance
        with _MODEL_LOCK:
            cached = _MODEL_CACHE.get(self._model)
            if cached is None:
                from sentence_transformers import SentenceTransformer

                logger.info("loading_sentence_transformer", model=self._model)
                cached = SentenceTransformer(self._model)
                _MODEL_CACHE[self._model] = cached
            self._model_instance = cached
        return self._model_instance

    @property
    def model_name(self) -> str:
        return self._model

    def dimension(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(embeddings=[], model=self._model, latency_ms=0.0)

        def _encode() -> list[list[float]]:
            model = self._load_model()
            embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return [cast(list[float], v.tolist()) for v in embeddings]

        t0 = time.monotonic()
        embeddings = await asyncio.to_thread(_encode)
        return EmbeddingResult(
            embeddings=embeddings,
            model=self._model,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

    async def embed_query(self, query: str) -> list[float]:
        def _encode_single() -> list[float]:
            model = self._load_model()
            embedding = model.encode(query, convert_to_numpy=True, show_progress_bar=False)
            return cast(list[float], embedding.tolist())

        return await asyncio.to_thread(_encode_single)

    async def health_check(self) -> bool:
        try:
            res = await self.embed(["health check"])
            return len(res.embeddings) > 0 and len(res.embeddings[0]) > 0
        except Exception as exc:
            logger.warning("sentence_transformer_health_check_failed", error=str(exc))
            return False
