"""
tests/test_retrieval_pipeline.py — Unit tests for SparseRetriever, HybridRetriever (RRF),
CrossEncoderReranker, and POST /api/v1/search.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
)

from app.api.deps import get_current_user, get_db
from app.core.auth import AuthenticatedUser
from app.db.models import Chunk
from app.main import app
from app.retrieval.base import RetrievalResult
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import SparseRetriever, extract_query_terms


def _make_chunk(content: str, ctx_text: str | None = None) -> Chunk:
    chunk = MagicMock(spec=Chunk)
    chunk.id = uuid.uuid4()
    chunk.document_id = uuid.uuid4()
    chunk.content = content
    chunk.contextualized_text = ctx_text
    chunk.metadata_ = {"source": "test.pdf"}
    return chunk


def _make_result(
    content: str,
    score: float = 0.5,
    chunk_id: uuid.UUID | None = None,
    ctx_text: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        contextualized_text=ctx_text,
        score=score,
        metadata={"page": 1},
    )


class TestSparseRetriever:
    @pytest.mark.asyncio
    async def test_sparse_empty_and_invalid_top_k(self) -> None:
        session = AsyncMock()
        retriever = SparseRetriever(session=session)

        assert await retriever.retrieve("") == []
        assert await retriever.retrieve("   ") == []
        assert await retriever.retrieve("revenue", top_k=0) == []
        session.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_sparse_retrieve_success_and_filter(self) -> None:
        chunk = _make_chunk("Acme Q3 revenue grew 12%.", "Q3 Earnings: Acme Q3 revenue grew 12%.")
        mock_result = MagicMock()
        mock_result.all.return_value = [(chunk, 0.42)]

        session = AsyncMock()
        session.execute.return_value = mock_result

        retriever = SparseRetriever(session=session)
        results = await retriever.retrieve(
            "Acme revenue", top_k=5, document_id=chunk.document_id
        )

        assert len(results) == 1
        assert results[0].chunk_id == chunk.id
        assert results[0].content == chunk.content
        assert pytest.approx(results[0].score, 0.001) == 0.42

        called_stmt = session.execute.call_args[0][0]
        sql = str(called_stmt)
        assert "to_tsquery" in sql
        assert "websearch_to_tsquery" in sql
        assert "ts_rank_cd" in sql
        assert "chunks.document_id =" in sql
        select_cols = sql.split("FROM")[0]
        assert "chunks.embedding" not in select_cols
        assert ", chunks.ts_content," not in select_cols
        assert "chunks.created_at" not in select_cols

    def test_extract_query_terms_strips_framing_words(self) -> None:
        terms = extract_query_terms(
            "What are the key implications of GDPR regulations on multinational operations?"
        )
        assert terms == ["gdpr", "regulations", "multinational", "operations"]
        # Fallback when all words are stopwords/framing
        assert extract_query_terms("to be or not to be") == ["to", "be", "or", "not"]

    @pytest.mark.asyncio
    async def test_sparse_bm25_rescore_boosts_rare_entities_and_headers(self) -> None:
        generic_repeated = _make_chunk(
            "System system system system enterprise architecture overview."
        )
        generic_repeated.metadata_ = {"filename": "notes.txt"}
        rare_match = _make_chunk(
            "GDPR enforcement requires strict data compliance for operations."
        )
        rare_match.metadata_ = {"filename": "gdpr_guide.pdf", "section": "Compliance"}
        other_sys = _make_chunk("Enterprise system deployment checklist.")
        other_sys.metadata_ = {"filename": "checklist.txt"}

        mock_result = MagicMock()
        mock_result.all.return_value = [
            (generic_repeated, 0.35),
            (other_sys, 0.25),
            (rare_match, 0.30),
        ]
        session = AsyncMock()
        session.execute.return_value = mock_result

        retriever = SparseRetriever(session=session)
        results = await retriever.retrieve("GDPR system compliance", top_k=3)

        assert len(results) == 3
        assert results[0].chunk_id == rare_match.id


class TestReciprocalRankFusionAndHybrid:
    def test_rrf_merges_and_boosts_overlapping_chunks(self) -> None:
        shared_id = uuid.uuid4()
        dense_only_id = uuid.uuid4()
        sparse_only_id = uuid.uuid4()

        dense = [
            _make_result("dense first", score=0.9, chunk_id=dense_only_id),
            _make_result("shared chunk", score=0.8, chunk_id=shared_id),
        ]
        sparse = [
            _make_result("shared chunk", score=0.7, chunk_id=shared_id),
            _make_result("sparse second", score=0.4, chunk_id=sparse_only_id),
        ]

        fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60)

        assert len(fused) == 3
        # shared_id is rank 2 in dense + rank 1 in sparse -> highest total RRF
        assert fused[0].chunk_id == shared_id
        expected_shared = (1.0 / 62) + (1.0 / 61)
        assert pytest.approx(fused[0].score, 1e-6) == expected_shared

    def test_rrf_respects_top_k_and_empty_lists(self) -> None:
        assert reciprocal_rank_fusion([]) == []

        items = [_make_result(f"c{i}") for i in range(5)]
        fused = reciprocal_rank_fusion([items], rrf_k=60, top_k=2)
        assert len(fused) == 2

    @pytest.mark.asyncio
    async def test_hybrid_retriever_combines_dense_and_sparse(self) -> None:
        shared_id = uuid.uuid4()
        doc_id = uuid.uuid4()

        dense_mock = AsyncMock()
        dense_mock.retrieve.return_value = [
            _make_result("shared", score=0.95, chunk_id=shared_id),
            _make_result("dense only", score=0.80),
        ]

        sparse_mock = AsyncMock()
        sparse_mock.retrieve.return_value = [
            _make_result("shared", score=0.60, chunk_id=shared_id),
            _make_result("sparse only", score=0.50),
        ]

        hybrid = HybridRetriever(
            dense_retriever=dense_mock,
            sparse_retriever=sparse_mock,
            rrf_k=60,
        )
        results = await hybrid.retrieve("query", top_k=3, document_id=doc_id)

        assert len(results) == 3
        assert results[0].chunk_id == shared_id
        dense_mock.retrieve.assert_awaited_once_with(
            query="query", top_k=3, document_id=doc_id
        )
        sparse_mock.retrieve.assert_awaited_once_with(
            query="query", top_k=3, document_id=doc_id
        )

    @pytest.mark.asyncio
    async def test_hybrid_retriever_uses_weighted_rrf_defaults(self) -> None:
        c_dense = _make_result("dense", score=0.9)
        c_sparse = _make_result("sparse", score=0.9)

        dense_mock = AsyncMock()
        dense_mock.retrieve.return_value = [c_dense]
        sparse_mock = AsyncMock()
        sparse_mock.retrieve.return_value = [c_sparse]

        hybrid = HybridRetriever(
            dense_retriever=dense_mock,
            sparse_retriever=sparse_mock,
            rrf_k=60,
        )
        results = await hybrid.retrieve("query", top_k=2)

        assert results[0].chunk_id == c_dense.chunk_id
        assert results[0].score > results[1].score


class TestCrossEncoderReranker:
    @pytest.mark.asyncio
    async def test_reranker_edge_cases(self) -> None:
        reranker = CrossEncoderReranker()
        assert await reranker.rerank("query", []) == []

        candidates = [_make_result("chunk 1", score=0.5)]
        assert await reranker.rerank("query", candidates, top_n=0) == []
        assert await reranker.rerank("   ", candidates, top_n=1) == candidates

    @pytest.mark.asyncio
    async def test_reranker_scores_and_sorts_without_mutating_inputs(self) -> None:
        c1 = _make_result("first", score=0.9, ctx_text="Context: first")
        c2 = _make_result("second", score=0.2, ctx_text="Context: second")
        c3 = _make_result("third", score=0.5)

        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1.2, 4.8, 2.5])

        reranker = CrossEncoderReranker(model_name="mock-reranker")
        reranker._model_instance = mock_model

        reranked = await reranker.rerank("test query", [c1, c2, c3], top_n=2)

        assert len(reranked) == 2
        assert reranked[0].chunk_id == c2.chunk_id
        assert pytest.approx(reranked[0].score, 0.001) == 4.8
        assert reranked[1].chunk_id == c3.chunk_id
        assert pytest.approx(reranked[1].score, 0.001) == 2.5

        # Originals remain unchanged
        assert c1.score == 0.9
        assert c2.score == 0.2

        # Verify contextualized_text was used when available
        called_pairs = mock_model.predict.call_args[0][0]
        assert called_pairs == [
            ("test query", "Context: first"),
            ("test query", "Context: second"),
            ("test query", "third"),
        ]


class TestSearchAPIRoute:
    def test_search_hybrid_with_rerank(self) -> None:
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
            r1 = _make_result("alpha", score=0.03)
            r2 = _make_result("beta", score=0.02)

            mock_hybrid = AsyncMock()
            mock_hybrid.retrieve.return_value = [r1, r2]

            mock_reranker = AsyncMock()
            mock_reranker.rerank.return_value = [
                RetrievalResult(
                    chunk_id=r2.chunk_id,
                    document_id=r2.document_id,
                    content=r2.content,
                    contextualized_text=r2.contextualized_text,
                    score=3.9,
                    metadata=r2.metadata,
                )
            ]

            with (
                patch("app.api.v1.search.HybridRetriever", return_value=mock_hybrid),
                patch("app.api.v1.search.get_reranker", return_value=mock_reranker),
            ):
                client = TestClient(app)
                resp = client.post(
                    "/api/v1/search",
                    json={"query": "beta topic", "top_k": 1, "mode": "hybrid", "rerank": True},
                )

            assert resp.status_code == 200
            data = resp.json()
            assert data["mode"] == "hybrid"
            assert data["reranked"] is True
            assert data["total"] == 1
            assert data["results"][0]["content"] == "beta"
            assert pytest.approx(data["results"][0]["score"], 0.001) == 3.9
        finally:
            app.dependency_overrides.clear()

    def test_search_dense_without_rerank_and_validation(self) -> None:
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
            r1 = _make_result("dense match", score=0.88)
            mock_dense = AsyncMock()
            mock_dense.retrieve.return_value = [r1]

            with patch("app.api.v1.search.DenseRetriever", return_value=mock_dense):
                client = TestClient(app)
                resp = client.post(
                    "/api/v1/search",
                    json={"query": "dense test", "top_k": 5, "mode": "dense", "rerank": False},
                )
                bad_resp = client.post("/api/v1/search", json={"query": ""})

            assert resp.status_code == 200
            body = resp.json()
            assert body["mode"] == "dense"
            assert body["reranked"] is False
            assert body["total"] == 1
            assert body["results"][0]["content"] == "dense match"
            assert bad_resp.status_code == 422
        finally:
            app.dependency_overrides.clear()
