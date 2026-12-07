"""
app/retrieval/reranker.py — Cross-encoder reranker for second-stage precision scoring.
"""
from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from typing import Any, cast

from app.core.config import get_settings
from app.core.logging import get_logger
from app.retrieval.base import RetrievalResult

logger = get_logger(__name__)

_RERANKER_CACHE: dict[str, Any] = {}
_RERANKER_LOCK = threading.Lock()


class CrossEncoderReranker:
    """
    Reranks retrieval candidates using a local HuggingFace CrossEncoder model
    (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`).

    The model is lazy-loaded on first use and inference runs in a worker thread
    so the async event loop is never blocked.
    """

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self._model_name = model_name or settings.reranker_model
        self._model_instance: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_model(self) -> Any:
        if self._model_instance is not None:
            return self._model_instance
        with _RERANKER_LOCK:
            cached = _RERANKER_CACHE.get(self._model_name)
            if cached is None:
                from sentence_transformers import CrossEncoder

                logger.info("loading_cross_encoder", model=self._model_name)
                cached = CrossEncoder(self._model_name)
                _RERANKER_CACHE[self._model_name] = cached
            self._model_instance = cached
        return self._model_instance

    async def warmup(self) -> None:
        """Preload the cross-encoder weights in a worker thread."""
        await asyncio.to_thread(self._load_model)

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Score `(query, candidate)` pairs jointly and return the top `top_n` results.

        Args:
            query: User's search query.
            candidates: First-stage retrieval results to rerank.
            top_n: Number of top-scoring results to keep (defaults to `settings.reranker_top_n`).

        Returns:
            List of RetrievalResult copies sorted by cross-encoder score descending.
        """
        settings = get_settings()
        limit = settings.reranker_top_n if top_n is None else top_n

        if not candidates or limit <= 0:
            return []

        if len(candidates) == 1:
            return candidates[:limit]

        clean_query = query.strip() if query else ""
        if not clean_query:
            return candidates[:limit]

        pairs: list[tuple[str, str]] = [
            (clean_query, item.contextualized_text or item.content)
            for item in candidates
        ]

        def _predict() -> list[float]:
            model = self._load_model()
            raw_scores = model.predict(pairs, show_progress_bar=False)
            return [float(s) for s in cast(list[Any], raw_scores.tolist())]

        scores = await asyncio.to_thread(_predict)

        reranked = [
            replace(candidate, score=score)
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda r: r.score, reverse=True)

        logger.debug(
            "reranking_complete",
            model=self._model_name,
            candidate_count=len(candidates),
            returned_count=min(limit, len(reranked)),
        )
        return reranked[:limit]
