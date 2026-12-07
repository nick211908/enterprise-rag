"""
app/evaluation/runner.py — Dataset evaluation runner for retrieval & full RAG pipelines.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.evaluation.metrics import (
    hit_rate_at_k,
    judge_answer_correctness,
    judge_answer_relevance,
    judge_faithfulness,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.generation.service import RAGGenerator, RetrievalMode
from app.providers.base import LLMProvider
from app.providers.factory import get_llm_provider
from app.retrieval.base import BaseRetriever, RetrievalResult
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import SparseRetriever

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """Single evaluation test case."""

    query: str
    expected_chunk_ids: list[uuid.UUID] = field(default_factory=list)
    expected_substrings: list[str] = field(default_factory=list)
    reference_answer: str | None = None
    document_id: uuid.UUID | None = None


@dataclass
class SampleEvalResult:
    """Metrics recorded for one evaluation sample."""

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


@dataclass
class EvalReport:
    """Aggregated benchmark summary across all samples."""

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
    results: list[SampleEvalResult] = field(default_factory=list)


def load_eval_dataset(path: str | Path) -> list[EvalSample]:
    """Load a JSON list of evaluation samples from disk."""
    raw_items: list[dict[str, Any]] = json.loads(
        Path(path).read_text(encoding="utf-8")
    )
    samples: list[EvalSample] = []
    for item in raw_items:
        chunk_ids = [uuid.UUID(str(cid)) for cid in item.get("expected_chunk_ids", [])]
        doc_id_raw = item.get("document_id")
        samples.append(
            EvalSample(
                query=str(item["query"]),
                expected_chunk_ids=chunk_ids,
                expected_substrings=[str(s) for s in item.get("expected_substrings", [])],
                reference_answer=item.get("reference_answer"),
                document_id=uuid.UUID(str(doc_id_raw)) if doc_id_raw else None,
            )
        )
    return samples


def _resolve_relevant_ids(
    sample: EvalSample,
    retrieved: list[RetrievalResult],
) -> tuple[list[uuid.UUID], set[uuid.UUID]]:
    """
    Determine ground-truth relevant chunk IDs for `sample`.
    Combines explicit `expected_chunk_ids` with any retrieved chunks containing
    `expected_substrings` (case-insensitive) so eval works across re-chunking.
    """
    retrieved_ids = [r.chunk_id for r in retrieved]
    expected_ids: set[uuid.UUID] = set(sample.expected_chunk_ids)

    if sample.expected_substrings:
        needles = [s.lower() for s in sample.expected_substrings if s.strip()]
        for r in retrieved:
            haystack = (r.contextualized_text or r.content).lower()
            if any(needle in haystack for needle in needles):
                expected_ids.add(r.chunk_id)

    return retrieved_ids, expected_ids


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _optional_mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return (sum(present) / len(present)) if present else None


class RAGEvaluator:
    """
    Runs retrieval-only or full end-to-end RAG evaluation over a benchmark dataset.
    """

    def __init__(
        self,
        session: AsyncSession,
        llm: LLMProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
        retriever: BaseRetriever | None = None,
        generator: RAGGenerator | None = None,
    ) -> None:
        self.session = session
        self.llm = llm
        self.reranker = reranker or CrossEncoderReranker()
        self._custom_retriever = retriever
        self._custom_generator = generator

    def _get_llm(self) -> LLMProvider:
        if self.llm is None:
            self.llm = get_llm_provider()
        return self.llm

    def _get_retriever(self, mode: RetrievalMode) -> BaseRetriever:
        if self._custom_retriever is not None:
            return self._custom_retriever
        if mode == "dense":
            return DenseRetriever(session=self.session)
        if mode == "sparse":
            return SparseRetriever(session=self.session)
        return HybridRetriever(session=self.session)

    async def evaluate(
        self,
        samples: list[EvalSample],
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        rerank: bool = True,
        evaluate_generation: bool = False,
    ) -> EvalReport:
        """
        Evaluate retrieval (and optionally LLM-judged generation) over `samples`.
        """
        settings = get_settings()
        if not samples:
            return EvalReport(
                mode=mode,
                reranked=rerank,
                top_k=top_k,
                total_samples=0,
                avg_hit_rate=0.0,
                avg_recall_at_k=0.0,
                mrr=0.0,
                avg_ndcg_at_k=0.0,
                avg_retrieval_ms=0.0,
            )

        retriever = self._get_retriever(mode)
        sample_results: list[SampleEvalResult] = []

        for sample in samples:
            t0 = time.monotonic()
            candidate_k = max(top_k, settings.retrieval_top_k) if rerank else top_k
            candidates = await retriever.retrieve(
                query=sample.query,
                top_k=candidate_k,
                document_id=sample.document_id,
            )
            if rerank and candidates:
                retrieved = await self.reranker.rerank(
                    query=sample.query, candidates=candidates, top_n=top_k
                )
            else:
                retrieved = candidates[:top_k]
            retrieval_ms = (time.monotonic() - t0) * 1000

            retrieved_ids, expected_ids = _resolve_relevant_ids(sample, retrieved)
            hit = hit_rate_at_k(retrieved_ids, expected_ids, top_k)
            rec = recall_at_k(retrieved_ids, expected_ids, top_k)
            mrr_val = reciprocal_rank(retrieved_ids, expected_ids, top_k)
            ndcg = ndcg_at_k(retrieved_ids, expected_ids, top_k)

            # Adjust recall denominator when only expected_substrings were provided
            if (
                not sample.expected_chunk_ids
                and sample.expected_substrings
                and expected_ids
            ):
                rec = hit

            answer_text: str | None = None
            faithfulness: float | None = None
            relevance: float | None = None
            correctness: float | None = None
            gen_ms: float | None = None

            if evaluate_generation:
                llm = self._get_llm()
                generator = self._custom_generator or RAGGenerator(
                    session=self.session,
                    llm=llm,
                    reranker=self.reranker,
                    retriever=retriever,
                )
                t_gen = time.monotonic()
                q_res = await generator.generate_answer(
                    query=sample.query,
                    top_k=top_k,
                    document_id=sample.document_id,
                    mode=mode,
                    rerank=rerank,
                )
                gen_ms = (time.monotonic() - t_gen) * 1000
                answer_text = q_res.answer

                contexts = [c.contextualized_text or c.content for c in q_res.citations]
                f_score = await judge_faithfulness(llm, sample.query, answer_text, contexts)
                r_score = await judge_answer_relevance(llm, sample.query, answer_text)
                faithfulness = f_score.score
                relevance = r_score.score

                if sample.reference_answer:
                    c_score = await judge_answer_correctness(
                        llm, sample.query, sample.reference_answer, answer_text
                    )
                    correctness = c_score.score

            sample_results.append(
                SampleEvalResult(
                    query=sample.query,
                    retrieved_count=len(retrieved),
                    hit_at_k=hit,
                    recall_at_k=rec,
                    mrr=mrr_val,
                    ndcg_at_k=ndcg,
                    retrieval_ms=retrieval_ms,
                    answer=answer_text,
                    faithfulness=faithfulness,
                    answer_relevance=relevance,
                    answer_correctness=correctness,
                    generation_ms=gen_ms,
                )
            )

        return EvalReport(
            mode=mode,
            reranked=rerank,
            top_k=top_k,
            total_samples=len(sample_results),
            avg_hit_rate=_mean([r.hit_at_k for r in sample_results]),
            avg_recall_at_k=_mean([r.recall_at_k for r in sample_results]),
            mrr=_mean([r.mrr for r in sample_results]),
            avg_ndcg_at_k=_mean([r.ndcg_at_k for r in sample_results]),
            avg_retrieval_ms=_mean([r.retrieval_ms for r in sample_results]),
            avg_faithfulness=_optional_mean([r.faithfulness for r in sample_results]),
            avg_answer_relevance=_optional_mean([r.answer_relevance for r in sample_results]),
            avg_answer_correctness=_optional_mean(
                [r.answer_correctness for r in sample_results]
            ),
            avg_generation_ms=_optional_mean([r.generation_ms for r in sample_results]),
            results=sample_results,
        )

    async def compare_modes(
        self,
        samples: list[EvalSample],
        *,
        modes: list[RetrievalMode] | None = None,
        top_k: int = 5,
        rerank: bool = True,
    ) -> dict[str, EvalReport]:
        """Benchmark multiple retrieval strategies side-by-side on the same dataset."""
        target_modes: list[RetrievalMode] = modes or ["dense", "sparse", "hybrid"]
        reports: dict[str, EvalReport] = {}
        for mode in target_modes:
            reports[mode] = await self.evaluate(
                samples,
                mode=mode,
                top_k=top_k,
                rerank=rerank,
                evaluate_generation=False,
            )
        return reports
