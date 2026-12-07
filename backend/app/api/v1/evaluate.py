"""
app/api/v1/evaluate.py — Benchmark & RAG evaluation endpoint.

POST /api/v1/evaluate
    Runs retrieval metrics (Hit@K, Recall@K, MRR, NDCG@K) and optional
    LLM-as-a-Judge generation metrics (faithfulness, relevance, correctness)
    over a provided set of evaluation samples.
"""
from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, require_admin
from app.api.v1.search import get_reranker
from app.evaluation.runner import EvalReport, EvalSample, RAGEvaluator
from app.generation.service import RetrievalMode

router = APIRouter(
    prefix="/evaluate",
    tags=["evaluation"],
    dependencies=[Depends(require_admin)],
)


class EvalSampleIn(BaseModel):
    query: str = Field(..., min_length=1)
    expected_chunk_ids: list[uuid.UUID] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    document_id: uuid.UUID | None = None


class EvaluateRequest(BaseModel):
    samples: list[EvalSampleIn] = Field(..., min_length=1)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    rerank: bool = True
    evaluate_generation: bool = False


class SampleEvalResultOut(BaseModel):
    query: str
    retrieved_count: int
    hit_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    retrieval_ms: float
    answer: str | None = None
    faithfulness: float | None = None
    answer_relevance: float | None = None
    answer_correctness: float | None = None
    generation_ms: float | None = None


class EvaluateResponse(BaseModel):
    mode: str
    reranked: bool
    top_k: int
    total_samples: int
    avg_hit_rate: float
    avg_recall_at_k: float
    mrr: float
    avg_ndcg_at_k: float
    avg_retrieval_ms: float
    avg_faithfulness: float | None = None
    avg_answer_relevance: float | None = None
    avg_answer_correctness: float | None = None
    avg_generation_ms: float | None = None
    results: list[SampleEvalResultOut]


class CompareRequest(BaseModel):
    samples: list[EvalSampleIn] = Field(..., min_length=1)
    modes: list[Literal["hybrid", "dense", "sparse"]] = Field(
        default_factory=lambda: ["dense", "sparse", "hybrid"]
    )
    top_k: int = Field(default=5, ge=1, le=50)
    rerank: bool = True


class CompareResponse(BaseModel):
    reports: dict[str, EvaluateResponse]


def _to_samples(items: list[EvalSampleIn]) -> list[EvalSample]:
    return [
        EvalSample(
            query=s.query,
            expected_chunk_ids=s.expected_chunk_ids,
            expected_substrings=s.expected_substrings,
            reference_answer=s.reference_answer,
            document_id=s.document_id,
        )
        for s in items
    ]


def _report_to_response(report: EvalReport) -> EvaluateResponse:
    return EvaluateResponse(
        mode=report.mode,
        reranked=report.reranked,
        top_k=report.top_k,
        total_samples=report.total_samples,
        avg_hit_rate=report.avg_hit_rate,
        avg_recall_at_k=report.avg_recall_at_k,
        mrr=report.mrr,
        avg_ndcg_at_k=report.avg_ndcg_at_k,
        avg_retrieval_ms=report.avg_retrieval_ms,
        avg_faithfulness=report.avg_faithfulness,
        avg_answer_relevance=report.avg_answer_relevance,
        avg_answer_correctness=report.avg_answer_correctness,
        avg_generation_ms=report.avg_generation_ms,
        results=[
            SampleEvalResultOut(
                query=r.query,
                retrieved_count=r.retrieved_count,
                hit_at_k=r.hit_at_k,
                recall_at_k=r.recall_at_k,
                mrr=r.mrr,
                ndcg_at_k=r.ndcg_at_k,
                retrieval_ms=r.retrieval_ms,
                answer=r.answer,
                faithfulness=r.faithfulness,
                answer_relevance=r.answer_relevance,
                answer_correctness=r.answer_correctness,
                generation_ms=r.generation_ms,
            )
            for r in report.results
        ],
    )


@router.post(
    "",
    response_model=EvaluateResponse,
    summary="Evaluate retrieval and optional RAG generation quality",
)
async def evaluate_rag(
    payload: EvaluateRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> EvaluateResponse:
    samples = _to_samples(payload.samples)
    evaluator = RAGEvaluator(session=db, reranker=get_reranker())
    report = await evaluator.evaluate(
        samples,
        mode=payload.mode,
        top_k=payload.top_k,
        rerank=payload.rerank,
        evaluate_generation=payload.evaluate_generation,
    )
    return _report_to_response(report)


@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Compare dense, sparse, and hybrid retrieval side-by-side",
)
async def compare_retrieval_modes(
    payload: CompareRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> CompareResponse:
    samples = _to_samples(payload.samples)
    evaluator = RAGEvaluator(session=db, reranker=get_reranker())
    target_modes: list[RetrievalMode] = list(payload.modes)
    reports = await evaluator.compare_modes(
        samples,
        modes=target_modes,
        top_k=payload.top_k,
        rerank=payload.rerank,
    )
    return CompareResponse(
        reports={mode: _report_to_response(rep) for mode, rep in reports.items()}
    )
