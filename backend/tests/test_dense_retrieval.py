"""
tests/test_dense_retrieval.py — Unit tests for DenseRetriever.
"""
from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.db.models import Chunk
from app.retrieval.base import RetrievalResult
from app.retrieval.dense import DenseRetriever


@pytest.fixture
def mock_embedding_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.embed_query.return_value = [0.1, 0.2, 0.3, 0.4]
    return provider


@pytest.fixture
def sample_chunk() -> Chunk:
    chunk = MagicMock(spec=Chunk)
    chunk.id = uuid.uuid4()
    chunk.document_id = uuid.uuid4()
    chunk.content = "Acme Corp reported consolidated revenue of $450 million."
    chunk.contextualized_text = (
        "Acme Corp earnings report. Acme Corp reported consolidated revenue of $450 million."
    )
    chunk.metadata_ = {"section": "Executive Summary", "page": 1}
    chunk.embedding = [0.1, 0.2, 0.3, 0.4]
    return chunk


class TestDenseRetriever:
    @pytest.mark.asyncio
    async def test_retrieve_empty_query(self, mock_embedding_provider: AsyncMock) -> None:
        session = AsyncMock()
        retriever = DenseRetriever(session=session, embedding_provider=mock_embedding_provider)

        assert await retriever.retrieve("") == []
        assert await retriever.retrieve("   ") == []
        mock_embedding_provider.embed_query.assert_not_called()
        session.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_zero_or_negative_top_k(
        self, mock_embedding_provider: AsyncMock
    ) -> None:
        session = AsyncMock()
        retriever = DenseRetriever(session=session, embedding_provider=mock_embedding_provider)

        assert await retriever.retrieve("test query", top_k=0) == []
        assert await retriever.retrieve("test query", top_k=-5) == []
        mock_embedding_provider.embed_query.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_empty_embedding_vector(
        self, mock_embedding_provider: AsyncMock
    ) -> None:
        empty_vec: list[float] = []
        mock_embedding_provider.embed_query.return_value = empty_vec
        session = AsyncMock()
        retriever = DenseRetriever(session=session, embedding_provider=mock_embedding_provider)

        results = await retriever.retrieve("test query")
        assert results == []
        session.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_success(
        self, mock_embedding_provider: AsyncMock, sample_chunk: Chunk
    ) -> None:
        session = AsyncMock()
        # Mock database row return: tuple of (chunk, distance)
        mock_result = MagicMock()
        mock_result.all.return_value = [(sample_chunk, 0.15)]
        session.execute.return_value = mock_result

        retriever = DenseRetriever(session=session, embedding_provider=mock_embedding_provider)
        results = await retriever.retrieve("What was Acme revenue?", top_k=5)

        assert len(results) == 1
        res = results[0]
        assert isinstance(res, RetrievalResult)
        assert res.chunk_id == sample_chunk.id
        assert res.document_id == sample_chunk.document_id
        assert res.content == sample_chunk.content
        assert res.contextualized_text == sample_chunk.contextualized_text
        assert pytest.approx(res.score, 0.001) == 0.85  # 1.0 - 0.15
        assert res.metadata == {"section": "Executive Summary", "page": 1}

        mock_embedding_provider.embed_query.assert_awaited_once_with("What was Acme revenue?")
        session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retrieve_with_document_id_filter(
        self, mock_embedding_provider: AsyncMock, sample_chunk: Chunk
    ) -> None:
        session = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = [(sample_chunk, 0.05)]
        session.execute.return_value = mock_result

        retriever = DenseRetriever(session=session, embedding_provider=mock_embedding_provider)
        doc_id = sample_chunk.document_id
        results = await retriever.retrieve("revenue", top_k=3, document_id=doc_id)

        assert len(results) == 1
        assert results[0].document_id == doc_id
        assert pytest.approx(results[0].score, 0.001) == 0.95

        # Verify SQL statement contains the document_id, vector_dims, and load_only clauses
        called_stmt = session.execute.call_args[0][0]
        compiled_sql = str(called_stmt)
        assert "chunks.document_id =" in compiled_sql
        assert "vector_dims(chunks.embedding)" in compiled_sql
        select_cols = compiled_sql.split("FROM")[0]
        assert "chunks.embedding," not in select_cols
        assert "chunks.ts_content" not in select_cols
        assert "chunks.created_at" not in select_cols
