"""
app/api/v1/search.py — Retrieval / search endpoint.

POST /api/v1/search
    Runs dense, sparse (Postgres FTS), or hybrid (RRF) retrieval over indexed
    chunks, optionally followed by cross-encoder reranking.
"""
from __future__ import annotations

import time
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.core.auth import AuthenticatedUser
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import QueryLog
from app.retrieval.base import BaseRetriever, RetrievalResult
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import SparseRetriever

logger = get_logger(__name__)
router = APIRouter(prefix="/search", tags=["retrieval"])

_reranker: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    """Return a lazily cached CrossEncoderReranker singleton."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query text")
    top_k: int = Field(default=5, ge=1, le=100, description="Final number of chunks to return")
    document_id: uuid.UUID | None = Field(
        default=None, description="Optional document UUID to scope search"
    )
    mode: Literal["hybrid", "dense", "sparse"] = Field(
        default="hybrid", description="Retrieval strategy"
    )
    rerank: bool = Field(
        default=True, description="Whether to apply second-stage cross-encoder reranking"
    )


class SearchResultOut(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    contextualized_text: str | None
    score: float
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    query: str
    mode: str
    reranked: bool
    total: int
    results: list[SearchResultOut]


# ---------------------------------------------------------------------------
# POST /search
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=SearchResponse,
    summary="Retrieve relevant document chunks",
)
async def search_chunks(
    payload: SearchRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> SearchResponse:
    """
    Retrieve relevant chunks using dense vector search, sparse FTS, or hybrid RRF,
    optionally reranked by a local cross-encoder.
    """
    settings = get_settings()
    t0 = time.monotonic()

    retriever: BaseRetriever
    if payload.mode == "dense":
        retriever = DenseRetriever(session=db)
    elif payload.mode == "sparse":
        retriever = SparseRetriever(session=db)
    else:
        retriever = HybridRetriever(session=db)

    # Fetch broader candidate pool before reranking
    candidate_k = (
        max(payload.top_k, settings.retrieval_top_k) if payload.rerank else payload.top_k
    )
    candidates: list[RetrievalResult] = await retriever.retrieve(
        query=payload.query,
        top_k=candidate_k,
        document_id=payload.document_id,
        owner_id=current_user.id,
    )

    if payload.rerank and candidates:
        reranker = get_reranker()
        final_results = await reranker.rerank(
            query=payload.query,
            candidates=candidates,
            top_n=payload.top_k,
        )
    else:
        final_results = candidates[: payload.top_k]

    latency_ms = (time.monotonic() - t0) * 1000
    try:
        db.add(
            QueryLog(
                user_id=current_user.id,
                endpoint="search",
                query_text=payload.query,
                mode=payload.mode,
                reranked=payload.rerank,
                streamed=False,
                document_id=payload.document_id,
                retrieved_count=len(final_results),
                cited_count=0,
                no_context=len(final_results) == 0,
                latency_ms=latency_ms,
            )
        )
    except Exception as exc:
        logger.warning("search_log_add_failed", error=str(exc))

    logger.info(
        "search_complete",
        mode=payload.mode,
        reranked=payload.rerank,
        result_count=len(final_results),
    )

    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        reranked=payload.rerank,
        total=len(final_results),
        results=[
            SearchResultOut(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                content=r.content,
                contextualized_text=r.contextualized_text,
                score=r.score,
                metadata=r.metadata,
            )
            for r in final_results
        ],
    )
