"""
app/api/v1/admin.py — Admin telemetry, query audit logs, and chunk inspection endpoints.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, require_admin
from app.core.config import get_settings
from app.db.models import Chunk, Document, IngestionJob, QueryLog
from app.providers.factory import get_embedding_provider, get_llm_provider

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


class ProviderSummary(BaseModel):
    llm_provider: str
    llm_model: str
    embed_provider: str
    embed_model: str
    embed_dimension: int
    reranker_model: str


class JobStatusCounts(BaseModel):
    pending: int = 0
    processing: int = 0
    done: int = 0
    failed: int = 0


class ModeCounts(BaseModel):
    hybrid: int = 0
    dense: int = 0
    sparse: int = 0


class AdminMetricsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    embedded_chunks: int
    jobs: JobStatusCounts
    total_queries: int
    no_context_count: int
    no_context_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_ttft_ms: float = 0.0
    p95_ttft_ms: float = 0.0
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    mode_counts: ModeCounts
    providers: ProviderSummary


class QueryLogOut(BaseModel):
    id: uuid.UUID
    endpoint: str
    query_text: str
    mode: str
    reranked: bool
    streamed: bool
    document_id: uuid.UUID | None
    retrieved_count: int
    cited_count: int
    no_context: bool
    model: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    ttft_ms: float | None = None
    latency_ms: float
    created_at: datetime


class QueryLogsResponse(BaseModel):
    total: int
    logs: list[QueryLogOut]


class ChunkInspectOut(BaseModel):
    id: uuid.UUID
    chunk_index: int | None
    content: str
    contextualized_text: str | None
    token_count: int | None
    has_embedding: bool
    metadata: dict[str, Any]


class DocumentChunksResponse(BaseModel):
    document_id: uuid.UUID
    document_name: str
    total: int
    chunks: list[ChunkInspectOut]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, round((pct / 100.0) * (len(sorted_vals) - 1)))
    return float(sorted_vals[idx])


@router.get("/metrics", response_model=AdminMetricsResponse, summary="System KPIs & telemetry")
async def get_admin_metrics(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AdminMetricsResponse:
    """Return aggregate corpus, latency, token, and provider statistics."""
    settings = get_settings()
    llm = get_llm_provider()
    embed = get_embedding_provider()

    total_docs = (await db.execute(select(func.count(Document.id)))).scalar_one() or 0
    chunk_agg = (
        await db.execute(
            select(
                func.count(Chunk.id),
                func.coalesce(
                    func.sum(case((Chunk.embedding.isnot(None), 1), else_=0)), 0
                ),
            )
        )
    ).one()
    total_chunks = chunk_agg[0] or 0
    embedded_chunks = int(chunk_agg[1] or 0)

    job_rows = (
        await db.execute(
            select(IngestionJob.status, func.count(IngestionJob.id)).group_by(IngestionJob.status)
        )
    ).all()
    job_map = {row[0]: row[1] for row in job_rows}

    log_agg = (
        await db.execute(
            select(
                func.count(QueryLog.id),
                func.coalesce(func.sum(case((QueryLog.no_context.is_(True), 1), else_=0)), 0),
                func.coalesce(func.avg(QueryLog.latency_ms), 0.0),
                func.coalesce(func.sum(QueryLog.prompt_tokens), 0),
                func.coalesce(func.sum(QueryLog.completion_tokens), 0),
                func.coalesce(func.sum(QueryLog.total_tokens), 0),
                func.coalesce(func.avg(QueryLog.ttft_ms), 0.0),
            )
        )
    ).one()
    total_queries = log_agg[0] or 0
    no_context_count = int(log_agg[1] or 0)
    avg_latency_ms = float(log_agg[2] or 0.0)
    avg_ttft_ms = float(log_agg[6] or 0.0) if len(log_agg) > 6 else 0.0

    timing_rows = (
        await db.execute(select(QueryLog.latency_ms, QueryLog.ttft_ms))
    ).all()
    sorted_latencies = sorted(float(r[0]) for r in timing_rows if r[0] is not None)
    sorted_ttfts = sorted(float(r[1]) for r in timing_rows if r[1] is not None)
    p95_latency_ms = _percentile(sorted_latencies, 95.0)
    p95_ttft_ms = _percentile(sorted_ttfts, 95.0)

    mode_rows = (
        await db.execute(
            select(QueryLog.mode, func.count(QueryLog.id)).group_by(QueryLog.mode)
        )
    ).all()
    mode_map = {row[0]: row[1] for row in mode_rows}

    return AdminMetricsResponse(
        total_documents=total_docs,
        total_chunks=total_chunks,
        embedded_chunks=embedded_chunks,
        jobs=JobStatusCounts(
            pending=job_map.get("pending", 0),
            processing=job_map.get("processing", 0),
            done=job_map.get("done", 0),
            failed=job_map.get("failed", 0),
        ),
        total_queries=total_queries,
        no_context_count=no_context_count,
        no_context_rate=(no_context_count / total_queries) if total_queries else 0.0,
        avg_latency_ms=avg_latency_ms,
        p95_latency_ms=p95_latency_ms,
        avg_ttft_ms=avg_ttft_ms,
        p95_ttft_ms=p95_ttft_ms,
        total_prompt_tokens=log_agg[3] or 0,
        total_completion_tokens=log_agg[4] or 0,
        total_tokens=log_agg[5] or 0,
        mode_counts=ModeCounts(
            hybrid=mode_map.get("hybrid", 0),
            dense=mode_map.get("dense", 0),
            sparse=mode_map.get("sparse", 0),
        ),
        providers=ProviderSummary(
            llm_provider=settings.llm_provider,
            llm_model=llm.model_name,
            embed_provider=str(settings.embed_provider.value),
            embed_model=embed.model_name,
            embed_dimension=embed.dimension(),
            reranker_model=settings.reranker_model,
        ),
    )


@router.get("/logs", response_model=QueryLogsResponse, summary="Recent query audit logs")
async def get_query_logs(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> QueryLogsResponse:
    """Return recent query & search telemetry rows sorted newest first."""
    total = (await db.execute(select(func.count(QueryLog.id)))).scalar_one() or 0
    rows = (
        await db.execute(
            select(QueryLog)
            .order_by(QueryLog.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars().all()

    return QueryLogsResponse(
        total=total,
        logs=[
            QueryLogOut(
                id=row.id,
                endpoint=row.endpoint,
                query_text=row.query_text,
                mode=row.mode,
                reranked=row.reranked,
                streamed=row.streamed,
                document_id=row.document_id,
                retrieved_count=row.retrieved_count,
                cited_count=row.cited_count,
                no_context=row.no_context,
                model=row.model,
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
                total_tokens=row.total_tokens,
                ttft_ms=row.ttft_ms,
                latency_ms=row.latency_ms,
                created_at=row.created_at,
            )
            for row in rows
        ],
    )


@router.get(
    "/documents/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="Inspect raw vs contextualized chunks for a document",
)
async def inspect_document_chunks(
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentChunksResponse:
    """Return chunks for `document_id` so admins can inspect contextualization & embeddings."""
    doc = (
        await db.execute(select(Document).where(Document.id == document_id))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )

    total = (
        await db.execute(
            select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
        )
    ).scalar_one() or 0
    chunks = (
        await db.execute(
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index.asc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars().all()

    return DocumentChunksResponse(
        document_id=doc.id,
        document_name=doc.name,
        total=total,
        chunks=[
            ChunkInspectOut(
                id=c.id,
                chunk_index=c.chunk_index,
                content=c.content,
                contextualized_text=c.contextualized_text,
                token_count=c.token_count,
                has_embedding=c.embedding is not None,
                metadata=dict(c.metadata_ or {}),
            )
            for c in chunks
        ],
    )


class AdminDocumentOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID | None
    is_global: bool
    name: str
    file_type: str
    status: str
    chunk_count: int
    created_at: datetime


class AdminDocumentsResponse(BaseModel):
    total: int
    documents: list[AdminDocumentOut]


class VisibilityUpdateIn(BaseModel):
    is_global: bool


@router.get(
    "/documents",
    response_model=AdminDocumentsResponse,
    summary="List all documents across all users (Admin)",
)
async def list_all_documents_admin(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AdminDocumentsResponse:
    chunk_count_sq = (
        select(Chunk.document_id, func.count(Chunk.id).label("cnt"))
        .group_by(Chunk.document_id)
        .subquery()
    )
    total = (await db.execute(select(func.count(Document.id)))).scalar_one() or 0
    rows = (
        await db.execute(
            select(Document, func.coalesce(chunk_count_sq.c.cnt, 0).label("chunk_count"))
            .outerjoin(chunk_count_sq, Document.id == chunk_count_sq.c.document_id)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()

    return AdminDocumentsResponse(
        total=total,
        documents=[
            AdminDocumentOut(
                id=doc.id,
                user_id=doc.user_id,
                is_global=bool(doc.is_global),
                name=doc.name,
                file_type=doc.file_type,
                status=doc.status,
                chunk_count=int(cnt),
                created_at=doc.created_at,
            )
            for doc, cnt in rows
        ],
    )


@router.patch(
    "/documents/{document_id}/visibility",
    response_model=AdminDocumentOut,
    summary="Toggle whether a document is globally shared across all users",
)
async def update_document_visibility(
    document_id: uuid.UUID,
    payload: VisibilityUpdateIn,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AdminDocumentOut:
    doc = (
        await db.execute(select(Document).where(Document.id == document_id))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )
    doc.is_global = payload.is_global
    await db.flush()

    cnt = (
        await db.execute(
            select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
        )
    ).scalar_one() or 0
    return AdminDocumentOut(
        id=doc.id,
        user_id=doc.user_id,
        is_global=bool(doc.is_global),
        name=doc.name,
        file_type=doc.file_type,
        status=doc.status,
        chunk_count=cnt,
        created_at=doc.created_at,
    )


class BenchmarkModeOut(BaseModel):
    mode: str
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    answer_hit_rate_at_k: float
    answer_recall_at_k: float
    answer_mrr: float
    distractor_rate: float
    avg_latency_ms: float
    p95_latency_ms: float


class BenchmarkSliceOut(BaseModel):
    slice: str
    count: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    answer_recall_at_k: float
    distractor_rate: float
    avg_latency_ms: float


class RagEvalSummaryOut(BaseModel):
    evaluated_queries: int
    answerable_queries: int
    unanswerable_queries: int
    citation_precision: float
    citation_recall: float
    attribution_f1: float
    deflection_rate: float | None = None
    false_abstention_rate: float
    avg_faithfulness: float
    avg_raf_correctness: float | None = None
    avg_e2e_latency_ms: float


class BenchmarkReportOut(BaseModel):
    benchmark_id: str
    dataset: str
    evaluated_at: str
    total_dataset_questions: int
    sample_count: int
    unanswerable_count: int = 0
    indexed_passages: int
    top_k: int
    contextualized: bool = False
    embed_model: str
    embed_dimension: int
    reranker_model: str
    llm_model: str | None = None
    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_cost_usd: float
    embed_time_sec: float
    modes: list[BenchmarkModeOut]
    raw_modes: list[BenchmarkModeOut] | None = None
    rag_metrics: RagEvalSummaryOut | None = None
    slices_by_tag: list[BenchmarkSliceOut]
    slices_by_complexity: list[BenchmarkSliceOut]


class BenchmarkListResponse(BaseModel):
    reports: list[BenchmarkReportOut]


_EVAL_RESULTS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "eval_results"


@router.get(
    "/benchmarks",
    response_model=BenchmarkListResponse,
    summary="List saved offline benchmark reports (e.g. GaRAGe zero-cost runs)",
)
async def list_saved_benchmarks() -> BenchmarkListResponse:
    """Read persisted benchmark JSON reports from `backend/eval_results/`."""
    if not _EVAL_RESULTS_DIR.exists():
        return BenchmarkListResponse(reports=[])

    reports: list[BenchmarkReportOut] = []
    for path in sorted(_EVAL_RESULTS_DIR.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            reports.append(BenchmarkReportOut.model_validate(raw))
        except Exception:
            continue

    reports.sort(key=lambda r: r.evaluated_at, reverse=True)
    return BenchmarkListResponse(reports=reports)
