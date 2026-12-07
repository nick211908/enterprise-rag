"""
tests/test_generation.py — Unit tests for prompts, RAGGenerator (non-streaming + SSE),
and POST /api/v1/query.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
)

from app.api.deps import get_current_user, get_db
from app.core.auth import AuthenticatedUser
from app.generation.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    NO_CONTEXT_ANSWER,
    build_rag_messages,
    format_context,
)
from app.generation.service import (
    Citation,
    QueryResult,
    RAGGenerator,
    extract_cited_indices,
)
from app.main import app
from app.providers.base import GenerationResult, TokenUsage
from app.retrieval.base import RetrievalResult


def _make_retrieval_result(
    content: str,
    *,
    ctx_text: str | None = None,
    score: float = 0.9,
    metadata: dict[str, object] | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        contextualized_text=ctx_text,
        score=score,
        metadata=metadata if metadata is not None else {"source": "q3_report.pdf", "page": 2},
    )


class TestPromptsAndCitations:
    def test_format_context_and_build_messages(self) -> None:
        r1 = _make_retrieval_result(
            "Revenue was $450M.",
            ctx_text="Acme Q3 Summary: Revenue was $450M.",
        )
        r2 = _make_retrieval_result("Gross margin reached 58%.", metadata={})

        formatted = format_context([r1, r2])
        assert "[1] (source=q3_report.pdf, page=2)" in formatted
        assert "Acme Q3 Summary: Revenue was $450M." in formatted
        assert "[2]\nGross margin reached 58%." in formatted

        messages = build_rag_messages("What was Q3 revenue?", [r1, r2])
        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[0].content == GROUNDED_SYSTEM_PROMPT
        assert messages[1].role == "user"
        assert "Question: What was Q3 revenue?" in messages[1].content

    def test_extract_cited_indices(self) -> None:
        assert extract_cited_indices("Acme grew 12% [2] due to cloud [1][2].", 2) == [2, 1]
        assert extract_cited_indices("Ignore out of bounds [99] and [0].", 3) == []
        assert extract_cited_indices("No citations here.", 5) == []


class TestRAGGenerator:
    @pytest.mark.asyncio
    async def test_no_context_short_circuits_without_calling_llm(self) -> None:
        session = AsyncMock()
        mock_llm = AsyncMock()
        mock_llm.model_name = "mock-llm"
        mock_retriever = AsyncMock()
        empty_results: list[RetrievalResult] = []
        mock_retriever.retrieve.return_value = empty_results

        generator = RAGGenerator(
            session=session,
            llm=mock_llm,
            reranker=AsyncMock(),
            retriever=mock_retriever,
        )

        result = await generator.generate_answer("Unknown question?")
        assert result.answer == NO_CONTEXT_ANSWER
        assert result.citations == []
        assert result.cited_indices == []
        assert result.model == "mock-llm"
        mock_llm.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_generate_answer_with_reranking_and_citations(self) -> None:
        session = AsyncMock()
        r1 = _make_retrieval_result("Cloud revenue was $185M.")
        r2 = _make_retrieval_result("Gross margin was 58%.")

        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = [r1, r2]

        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = [r2, r1]

        mock_llm = AsyncMock()
        mock_llm.model_name = "nemotron-bolt"
        mock_llm.generate.return_value = GenerationResult(
            answer="Gross margin was 58% [1] and cloud revenue reached $185M [2].",
            model="nemotron-bolt",
            usage=TokenUsage(prompt_tokens=120, completion_tokens=18, total_tokens=138),
            latency_ms=250.0,
        )

        generator = RAGGenerator(
            session=session,
            llm=mock_llm,
            reranker=mock_reranker,
            retriever=mock_retriever,
        )
        result = await generator.generate_answer("Summarize margins and cloud revenue", top_k=2)

        assert result.cited_indices == [1, 2]
        assert len(result.citations) == 2
        assert result.citations[0].index == 1
        assert result.citations[0].chunk_id == r2.chunk_id
        assert result.usage.total_tokens == 138
        mock_reranker.rerank.assert_awaited_once()
        mock_llm.generate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_stream_answer_with_context_and_empty_context(self) -> None:
        session = AsyncMock()
        r1 = _make_retrieval_result("Cloud grew 24%.")

        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = [r1]
        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = [r1]

        async def _fake_tokens() -> AsyncIterator[str]:
            for tok in ["Cloud ", "grew ", "24% [1]."]:
                yield tok

        mock_llm = MagicMock()
        mock_llm.model_name = "mock-stream-llm"
        mock_llm.generate = AsyncMock(return_value=_fake_tokens())

        generator = RAGGenerator(
            session=session,
            llm=mock_llm,
            reranker=mock_reranker,
            retriever=mock_retriever,
        )

        events = [evt async for evt in generator.stream_answer("How much did cloud grow?")]
        assert events[0]["event"] == "citations"
        assert len(events[0]["data"]) == 1
        token_events = [e["data"]["token"] for e in events if e["event"] == "token"]
        assert "".join(token_events) == "Cloud grew 24% [1]."
        assert events[-1]["event"] == "done"
        assert events[-1]["data"]["cited_indices"] == [1]
        assert events[-1]["data"]["ttft_ms"] >= 0.0
        assert events[-1]["data"]["ttft_ms"] <= events[-1]["data"]["latency_ms"]

        # Empty context stream
        empty_results: list[RetrievalResult] = []
        mock_retriever.retrieve.return_value = empty_results
        empty_events = [evt async for evt in generator.stream_answer("Missing topic")]
        assert empty_events[0] == {"event": "citations", "data": []}
        assert empty_events[1] == {"event": "token", "data": {"token": NO_CONTEXT_ANSWER}}
        assert empty_events[2]["event"] == "done"
        assert empty_events[2]["data"]["cited_indices"] == []


class TestQueryAPIRoute:
    def test_query_endpoint_json_and_validation(self) -> None:
        async def _override_db() -> AsyncIterator[AsyncMock]:
            mock_db = AsyncMock()
            mock_db.add = MagicMock()
            yield mock_db

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
            email="user@example.com",
            role="user",
        )
        try:
            cid = uuid.uuid4()
            did = uuid.uuid4()
            mock_gen = MagicMock()
            mock_gen.generate_answer = AsyncMock(
                return_value=QueryResult(
                    answer="Acme revenue was $450M [1].",
                    citations=[
                        Citation(
                            index=1,
                            chunk_id=cid,
                            document_id=did,
                            content="Revenue was $450M.",
                            contextualized_text="Q3: Revenue was $450M.",
                            score=0.92,
                            metadata={"page": 1},
                        )
                    ],
                    cited_indices=[1],
                    model="mock-llm",
                    usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                    latency_ms=123.4,
                )
            )

            with (
                patch("app.api.v1.query.RAGGenerator", return_value=mock_gen),
                patch("app.api.v1.query.record_query_log", new_callable=AsyncMock),
            ):
                client = TestClient(app)
                resp = client.post(
                    "/api/v1/query",
                    json={"query": "What was revenue?", "top_k": 3, "stream": False},
                )
                bad_resp = client.post("/api/v1/query", json={"query": ""})

            assert resp.status_code == 200
            data = resp.json()
            assert data["answer"] == "Acme revenue was $450M [1]."
            assert data["cited_indices"] == [1]
            assert data["usage"]["total_tokens"] == 60
            assert len(data["citations"]) == 1
            assert bad_resp.status_code == 422
        finally:
            app.dependency_overrides.clear()

    def test_query_endpoint_sse_streaming(self) -> None:
        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield AsyncMock()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
            email="user@example.com",
            role="user",
        )
        try:
            r1 = _make_retrieval_result("Revenue was $450M.")
            mock_gen = MagicMock()
            mock_gen.retrieve_context = AsyncMock(return_value=[r1])

            async def _fake_stream(
                *args: object, **kwargs: object
            ) -> AsyncIterator[dict[str, object]]:
                yield {"event": "citations", "data": [{"index": 1}]}
                yield {"event": "token", "data": {"token": "Revenue "}}
                yield {"event": "token", "data": {"token": "was $450M [1]."}}
                yield {"event": "done", "data": {"cited_indices": [1]}}

            mock_gen.stream_from_context = _fake_stream

            with (
                patch("app.api.v1.query.RAGGenerator", return_value=mock_gen),
                patch("app.api.v1.query.record_query_log", new_callable=AsyncMock),
            ):
                client = TestClient(app)
                resp = client.post(
                    "/api/v1/query",
                    json={"query": "Revenue?", "stream": True},
                )

            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = resp.text
            assert "event: citations" in body
            assert "event: token" in body
            assert "was $450M [1]." in body
            assert "event: done" in body
        finally:
            app.dependency_overrides.clear()
