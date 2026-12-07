"""
app/api/v1/query.py — End-to-end RAG query endpoint (JSON + SSE streaming).

POST /api/v1/query
    Retrieves relevant context, reranks, and generates a grounded answer with citations.
    Supports both standard JSON (`stream=false`) and Server-Sent Events (`stream=true`).
"""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.api.v1.search import get_reranker
from app.core.auth import AuthenticatedUser
from app.core.logging import get_logger
from app.db.models import QueryLog
from app.db.telemetry import record_query_log
from app.generation.service import RAGGenerator

logger = get_logger(__name__)
router = APIRouter(prefix="/query", tags=["generation"])


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of context chunks to use")
    document_id: uuid.UUID | None = Field(
        default=None, description="Optional document UUID to scope retrieval"
    )
    mode: Literal["hybrid", "dense", "sparse"] = Field(
        default="hybrid", description="Retrieval strategy"
    )
    rerank: bool = Field(
        default=True, description="Apply cross-encoder reranking before generation"
    )
    stream: bool = Field(
        default=False, description="Stream answer tokens via Server-Sent Events (SSE)"
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)


class CitationOut(BaseModel):
    index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    contextualized_text: str | None
    score: float
    metadata: dict[str, Any]


class TokenUsageOut(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[CitationOut]
    cited_indices: list[int]
    model: str
    usage: TokenUsageOut
    ttft_ms: float | None = None
    latency_ms: float


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=QueryResponse,
    summary="Ask a question over indexed documents",
)
async def query_documents(
    payload: QueryRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> QueryResponse | StreamingResponse:
    """
    Answer a user question grounded in indexed documents.
    Returns JSON by default, or `text/event-stream` when `stream=true`.
    """
    generator = RAGGenerator(session=db, reranker=get_reranker())

    if payload.stream:
        # Run DB retrieval before returning StreamingResponse so the request-scoped
        # DB session can safely commit/close without interfering with SSE streaming.
        t0 = time.monotonic()
        results = await generator.retrieve_context(
            query=payload.query,
            top_k=payload.top_k,
            document_id=payload.document_id,
            owner_id=current_user.id,
            mode=payload.mode,
            rerank=payload.rerank,
        )

        async def _sse_stream() -> AsyncIterator[str]:
            done_data: dict[str, Any] = {}
            async for evt in generator.stream_from_context(
                payload.query,
                results,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                start_time=t0,
            ):
                if evt["event"] == "done":
                    done_data = dict(evt["data"])
                yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"

            usage_data = done_data.get("usage") or {}
            raw_ttft = done_data.get("ttft_ms")
            await record_query_log(
                endpoint="query",
                query_text=payload.query,
                mode=payload.mode,
                reranked=payload.rerank,
                streamed=True,
                user_id=current_user.id,
                document_id=payload.document_id,
                retrieved_count=len(results),
                cited_count=len(done_data.get("cited_indices", [])),
                no_context=len(results) == 0,
                model=done_data.get("model"),
                prompt_tokens=int(usage_data.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage_data.get("completion_tokens", 0) or 0),
                total_tokens=int(usage_data.get("total_tokens", 0) or 0),
                ttft_ms=float(raw_ttft) if raw_ttft is not None else None,
                latency_ms=float(done_data.get("latency_ms", 0.0)),
            )

        return StreamingResponse(_sse_stream(), media_type="text/event-stream")

    result = await generator.generate_answer(
        query=payload.query,
        top_k=payload.top_k,
        document_id=payload.document_id,
        owner_id=current_user.id,
        mode=payload.mode,
        rerank=payload.rerank,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )

    try:
        db.add(
            QueryLog(
                user_id=current_user.id,
                endpoint="query",
                query_text=payload.query,
                mode=payload.mode,
                reranked=payload.rerank,
                streamed=False,
                document_id=payload.document_id,
                retrieved_count=len(result.citations),
                cited_count=len(result.cited_indices),
                no_context=len(result.citations) == 0,
                model=result.model,
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                total_tokens=result.usage.total_tokens,
                ttft_ms=result.ttft_ms,
                latency_ms=result.latency_ms,
            )
        )
    except Exception as exc:
        logger.warning("query_log_add_failed", error=str(exc))

    return QueryResponse(
        query=payload.query,
        answer=result.answer,
        citations=[
            CitationOut(
                index=c.index,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                content=c.content,
                contextualized_text=c.contextualized_text,
                score=c.score,
                metadata=c.metadata,
            )
            for c in result.citations
        ],
        cited_indices=result.cited_indices,
        model=result.model,
        usage=TokenUsageOut(
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
        ),
        ttft_ms=result.ttft_ms,
        latency_ms=result.latency_ms,
    )
