"""
app/retrieval/hybrid.py — Hybrid retrieval combining dense + sparse via Reciprocal Rank Fusion.
"""
from __future__ import annotations

import uuid
from dataclasses import replace
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider
from app.retrieval.base import BaseRetriever, RetrievalResult
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalResult]],
    rrf_k: int = 60,
    top_k: int | None = None,
    weights: list[float] | None = None,
) -> list[RetrievalResult]:
    """
    Merge multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF).

    For each chunk appearing at 1-based rank `r` in list `i`:
        score += weight[i] / (rrf_k + r)

    Args:
        ranked_lists: List of result lists, each already ordered best-first.
        rrf_k: Smoothing constant (default: 60).
        top_k: Optional cap on the number of fused results returned.
        weights: Optional per-list weights (defaults to 1.0 for every list).

    Returns:
        Deduplicated list of RetrievalResult objects sorted by fused RRF score descending.
    """
    if not ranked_lists:
        return []

    list_weights = weights if weights is not None else [1.0] * len(ranked_lists)
    if len(list_weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    scores: dict[uuid.UUID, float] = {}
    best_items: dict[uuid.UUID, RetrievalResult] = {}

    for results, weight in zip(ranked_lists, list_weights, strict=True):
        for rank, item in enumerate(results, start=1):
            rrf_contribution = weight / (rrf_k + rank)
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + rrf_contribution
            if item.chunk_id not in best_items:
                best_items[item.chunk_id] = item

    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    if top_k is not None and top_k >= 0:
        sorted_ids = sorted_ids[:top_k]

    return [replace(best_items[cid], score=scores[cid]) for cid in sorted_ids]


class HybridRetriever(BaseRetriever):
    """
    Combines dense vector search and sparse keyword search via Reciprocal Rank Fusion.
    """

    def __init__(
        self,
        session: AsyncSession | None = None,
        dense_retriever: BaseRetriever | None = None,
        sparse_retriever: BaseRetriever | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> None:
        """
        Initialize HybridRetriever.

        Either supply `dense_retriever` + `sparse_retriever`, or pass `session`
        to build default `DenseRetriever` and `SparseRetriever` instances.
        """
        settings = get_settings()
        if dense_retriever is None:
            if session is None:
                raise ValueError("Either session or dense_retriever must be provided")
            dense_retriever = DenseRetriever(
                session=session, embedding_provider=embedding_provider
            )
        if sparse_retriever is None:
            if session is None:
                raise ValueError("Either session or sparse_retriever must be provided")
            sparse_retriever = SparseRetriever(session=session)

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k if rrf_k is not None else settings.rrf_k
        self.dense_weight = (
            dense_weight if dense_weight is not None else settings.hybrid_dense_weight
        )
        self.sparse_weight = (
            sparse_weight if sparse_weight is not None else settings.hybrid_sparse_weight
        )

    async def retrieve(
        self,
        query: str,
        top_k: int = 20,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve candidates from both dense and sparse retrievers and fuse with RRF.

        Note: Queries execute sequentially so callers sharing one SQLAlchemy AsyncSession
        do not trigger concurrent-operation errors on the underlying connection.
        """
        if not query or not query.strip() or top_k <= 0:
            return []

        kwargs: dict[str, Any] = {"query": query, "top_k": top_k, "document_id": document_id}
        if owner_id is not None:
            kwargs["owner_id"] = owner_id

        dense_results = await self.dense_retriever.retrieve(**kwargs)
        sparse_results = await self.sparse_retriever.retrieve(**kwargs)

        fused = reciprocal_rank_fusion(
            ranked_lists=[dense_results, sparse_results],
            rrf_k=self.rrf_k,
            top_k=top_k,
            weights=[self.dense_weight, self.sparse_weight],
        )

        logger.debug(
            "hybrid_retrieval_complete",
            query=query,
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            fused_count=len(fused),
            top_k=top_k,
        )
        return fused
