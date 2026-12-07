"""
app/generation/service.py — Grounded RAG generation and SSE streaming service.
"""
from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.generation.prompts import NO_CONTEXT_ANSWER, build_rag_messages
from app.providers.base import GenerationResult, LLMProvider, TokenUsage
from app.providers.factory import get_llm_provider
from app.providers.openai_compatible import OpenAICompatibleLLMProvider
from app.retrieval.base import BaseRetriever, RetrievalResult
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import SparseRetriever

logger = get_logger(__name__)

RetrievalMode = Literal["hybrid", "dense", "sparse"]
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    """Source chunk metadata exposed alongside generated answers."""

    index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    contextualized_text: str | None
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "content": self.content,
            "contextualized_text": self.contextualized_text,
            "score": self.score,
            "metadata": self.metadata,
        }


@dataclass
class QueryResult:
    """Full non-streaming RAG query output."""

    answer: str
    citations: list[Citation]
    cited_indices: list[int]
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    ttft_ms: float | None = None
    latency_ms: float = 0.0


def extract_cited_indices(answer: str, max_index: int) -> list[int]:
    """Extract unique, ordered 1-based citation numbers referenced in `answer`."""
    if not answer or max_index <= 0:
        return []
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_PATTERN.findall(answer):
        idx = int(match)
        if 1 <= idx <= max_index and idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def _to_citations(results: list[RetrievalResult]) -> list[Citation]:
    return [
        Citation(
            index=idx,
            chunk_id=r.chunk_id,
            document_id=r.document_id,
            content=r.content,
            contextualized_text=r.contextualized_text,
            score=r.score,
            metadata=r.metadata,
        )
        for idx, r in enumerate(results, start=1)
    ]


class RAGGenerator:
    """
    End-to-end Contextual RAG orchestrator:
    retrieve -> optional rerank -> grounded prompt -> LLM generate/stream.
    """

    def __init__(
        self,
        session: AsyncSession,
        llm: LLMProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
        retriever: BaseRetriever | None = None,
    ) -> None:
        self.session = session
        self.llm = llm or get_llm_provider()
        self.reranker = reranker or CrossEncoderReranker()
        self._custom_retriever = retriever

    def _get_retriever(self, mode: RetrievalMode) -> BaseRetriever:
        if self._custom_retriever is not None:
            return self._custom_retriever
        if mode == "dense":
            return DenseRetriever(session=self.session)
        if mode == "sparse":
            return SparseRetriever(session=self.session)
        return HybridRetriever(session=self.session)

    async def retrieve_context(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ) -> list[RetrievalResult]:
        """Run retrieval (and optional cross-encoder reranking) for `query`."""
        settings = get_settings()
        final_k = top_k if top_k is not None else settings.reranker_top_n
        if not query or not query.strip() or final_k <= 0:
            return []

        retriever = self._get_retriever(mode)
        candidate_k = max(final_k, settings.retrieval_top_k) if rerank else final_k

        retrieve_kwargs: dict[str, Any] = {
            "query": query,
            "top_k": candidate_k,
            "document_id": document_id,
        }
        if owner_id is not None:
            retrieve_kwargs["owner_id"] = owner_id

        t_ret = time.monotonic()
        candidates = await retriever.retrieve(**retrieve_kwargs)
        retrieval_ms = (time.monotonic() - t_ret) * 1000
        if not candidates:
            logger.info(
                "retrieval_timing",
                mode=mode,
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=0.0,
                candidates=0,
                returned=0,
            )
            return []

        rerank_ms = 0.0
        if rerank and len(candidates) > 1:
            t_rerank = time.monotonic()
            final = await self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_n=final_k,
            )
            rerank_ms = (time.monotonic() - t_rerank) * 1000
        else:
            final = candidates[:final_k]

        logger.info(
            "retrieval_timing",
            mode=mode,
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            candidates=len(candidates),
            returned=len(final),
        )
        return final

    async def generate_answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> QueryResult:
        """Retrieve relevant context and generate a grounded answer with citations."""
        t0 = time.monotonic()
        results = await self.retrieve_context(
            query=query,
            top_k=top_k,
            document_id=document_id,
            owner_id=owner_id,
            mode=mode,
            rerank=rerank,
        )

        if not results:
            elapsed_ms = (time.monotonic() - t0) * 1000
            logger.info("rag_no_context_short_circuit", query=query)
            return QueryResult(
                answer=NO_CONTEXT_ANSWER,
                citations=[],
                cited_indices=[],
                model=self.llm.model_name,
                usage=TokenUsage(),
                ttft_ms=elapsed_ms,
                latency_ms=elapsed_ms,
            )

        citations = _to_citations(results)
        messages = build_rag_messages(query, results)
        gen_result = cast(
            GenerationResult,
            await self.llm.generate(
                messages,
                stream=False,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
        )

        cited_indices = extract_cited_indices(gen_result.answer, len(citations))
        total_ms = (time.monotonic() - t0) * 1000

        logger.info(
            "rag_generation_complete",
            model=gen_result.model,
            sources=len(citations),
            cited=len(cited_indices),
            latency_ms=round(total_ms, 2),
        )
        return QueryResult(
            answer=gen_result.answer,
            citations=citations,
            cited_indices=cited_indices,
            model=gen_result.model,
            usage=gen_result.usage,
            ttft_ms=total_ms,
            latency_ms=total_ms,
        )

    async def stream_from_context(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        start_time: float | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream SSE-ready events (`citations`, `token`, `done`) from pre-retrieved chunks.
        Splitting retrieval from streaming keeps the DB session free during token streaming.
        """
        t0 = start_time if start_time is not None else time.monotonic()
        citations = _to_citations(results)
        yield {
            "event": "citations",
            "data": [c.to_dict() for c in citations],
        }

        if not results:
            first_tok_ms = (time.monotonic() - t0) * 1000
            yield {"event": "token", "data": {"token": NO_CONTEXT_ANSWER}}
            total_ms = (time.monotonic() - t0) * 1000
            yield {
                "event": "done",
                "data": {
                    "model": self.llm.model_name,
                    "cited_indices": [],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                    "ttft_ms": first_tok_ms,
                    "latency_ms": total_ms,
                },
            }
            return

        messages = build_rag_messages(query, results)
        t_llm = time.monotonic()
        ttft_ms: float | None = None
        llm_ttfb_ms: float | None = None
        chunks: list[str] = []
        stream_usage = TokenUsage()

        if isinstance(self.llm, OpenAICompatibleLLMProvider):
            usage_stream = self.llm.stream_with_usage(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            async for delta, usage_part in usage_stream:
                if usage_part is not None:
                    stream_usage = usage_part
                if delta:
                    if llm_ttfb_ms is None:
                        now = time.monotonic()
                        llm_ttfb_ms = (now - t_llm) * 1000
                        ttft_ms = (now - t0) * 1000
                    chunks.append(delta)
                    yield {"event": "token", "data": {"token": delta}}
        else:
            token_stream = cast(
                AsyncIterator[str],
                await self.llm.generate(
                    messages,
                    stream=True,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ),
            )
            async for token in token_stream:
                if llm_ttfb_ms is None:
                    now = time.monotonic()
                    llm_ttfb_ms = (now - t_llm) * 1000
                    ttft_ms = (now - t0) * 1000
                chunks.append(token)
                yield {"event": "token", "data": {"token": token}}

        llm_total_ms = (time.monotonic() - t_llm) * 1000
        total_ms = (time.monotonic() - t0) * 1000
        resolved_ttft_ms = ttft_ms if ttft_ms is not None else total_ms
        full_answer = "".join(chunks)
        cited_indices = extract_cited_indices(full_answer, len(citations))

        logger.info(
            "rag_stream_complete",
            model=self.llm.model_name,
            sources=len(citations),
            cited=len(cited_indices),
            ttft_ms=round(resolved_ttft_ms, 2),
            llm_ttfb_ms=round(llm_ttfb_ms or llm_total_ms, 2),
            llm_total_ms=round(llm_total_ms, 2),
            total_ms=round(total_ms, 2),
            total_tokens=stream_usage.total_tokens,
        )
        yield {
            "event": "done",
            "data": {
                "model": self.llm.model_name,
                "cited_indices": cited_indices,
                "usage": {
                    "prompt_tokens": stream_usage.prompt_tokens,
                    "completion_tokens": stream_usage.completion_tokens,
                    "total_tokens": stream_usage.total_tokens,
                },
                "timings": {
                    "llm_ttfb_ms": round(llm_ttfb_ms or llm_total_ms, 2),
                    "llm_total_ms": round(llm_total_ms, 2),
                },
                "ttft_ms": resolved_ttft_ms,
                "latency_ms": total_ms,
            },
        }

    async def stream_answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[dict[str, Any]]:
        """Retrieve context and stream SSE events (`citations`, `token`, `done`)."""
        t0 = time.monotonic()
        results = await self.retrieve_context(
            query=query,
            top_k=top_k,
            document_id=document_id,
            owner_id=owner_id,
            mode=mode,
            rerank=rerank,
        )
        async for event in self.stream_from_context(
            query,
            results,
            temperature=temperature,
            max_tokens=max_tokens,
            start_time=t0,
        ):
            yield event
