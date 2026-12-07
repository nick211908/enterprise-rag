"""
tests/test_evaluation.py — Unit tests for retrieval metrics, LLM judges,
RAGEvaluator, and POST /api/v1/evaluate.
"""
from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
)

from app.api.deps import get_db, require_admin
from app.core.auth import AuthenticatedUser
from app.evaluation.metrics import (
    hit_rate_at_k,
    judge_answer_correctness,
    judge_answer_relevance,
    judge_faithfulness,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.runner import EvalReport, EvalSample, RAGEvaluator, load_eval_dataset
from app.generation.service import Citation, QueryResult
from app.main import app
from app.providers.base import GenerationResult, TokenUsage
from app.retrieval.base import RetrievalResult


def _make_ret(content: str, chunk_id: uuid.UUID | None = None) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        contextualized_text=f"Doc Context: {content}",
        score=0.9,
        metadata={},
    )


class TestRetrievalMetrics:
    def test_hit_recall_mrr_ndcg(self) -> None:
        id1, id2, id3, id4 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        retrieved = [id1, id2, id3, id4]
        expected = {id2, id4}

        assert hit_rate_at_k(retrieved, expected, k=1) == 0.0
        assert hit_rate_at_k(retrieved, expected, k=2) == 1.0
        assert recall_at_k(retrieved, expected, k=2) == 0.5
        assert recall_at_k(retrieved, expected, k=4) == 1.0
        assert reciprocal_rank(retrieved, expected, k=4) == 0.5  # id2 at rank 2
        assert 0.0 < ndcg_at_k(retrieved, expected, k=4) < 1.0

        # Ideal order -> NDCG = 1.0
        assert pytest.approx(ndcg_at_k([id2, id4, id1], expected, k=3), 1e-6) == 1.0

        # Empty / invalid k guards
        empty_ids: list[uuid.UUID] = []
        assert hit_rate_at_k(empty_ids, expected, k=5) == 0.0
        assert recall_at_k(retrieved, set(), k=5) == 0.0
        assert reciprocal_rank(retrieved, expected, k=0) == 0.0
        assert ndcg_at_k(retrieved, expected, k=0) == 0.0


class TestLLMJudges:
    @pytest.mark.asyncio
    async def test_judges_parse_json_and_handle_malformed(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.generate.side_effect = [
            GenerationResult(
                answer='```json\n{"score": 0.95, "reason": "All claims supported"}\n```',
                model="judge-llm",
            ),
            GenerationResult(
                answer='{"score": 1.4, "reason": "Clamped to 1.0"}',
                model="judge-llm",
            ),
            GenerationResult(
                answer="Not valid JSON at all",
                model="judge-llm",
            ),
        ]

        f = await judge_faithfulness(mock_llm, "q", "ans", ["ctx"])
        assert f.score == 0.95
        assert "supported" in f.reason

        r = await judge_answer_relevance(mock_llm, "q", "ans")
        assert r.score == 1.0

        c = await judge_answer_correctness(mock_llm, "q", "ref", "ans")
        assert c.score == 0.0
        assert "non-JSON" in c.reason

    @pytest.mark.asyncio
    async def test_judges_recover_score_from_truncated_json(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.generate.return_value = GenerationResult(
            answer=(
                '```json\n{"score": 0.9, "reason": "The answer accurately captures key figures'
            ),
            model="judge-llm",
        )

        f = await judge_faithfulness(mock_llm, "q", "ans", ["ctx"])
        assert f.score == 0.9
        assert "accurately captures" in f.reason


class TestRAGEvaluator:
    @pytest.mark.asyncio
    async def test_evaluate_retrieval_with_ids_and_substrings(self, tmp_path: Path) -> None:
        target_id = uuid.uuid4()
        r_hit = _make_ret("Acme Corp Q3 revenue was $450 million.", chunk_id=target_id)
        r_other = _make_ret("Unrelated hardware paragraph.")

        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = [r_other, r_hit]

        dataset_file = tmp_path / "eval.json"
        dataset_file.write_text(
            json.dumps(
                [
                    {"query": "Q3 revenue", "expected_chunk_ids": [str(target_id)]},
                    {"query": "Dollar amount", "expected_substrings": ["$450 million"]},
                ]
            ),
            encoding="utf-8",
        )
        samples = load_eval_dataset(dataset_file)

        evaluator = RAGEvaluator(session=AsyncMock(), retriever=mock_retriever)
        report = await evaluator.evaluate(samples, mode="hybrid", top_k=5, rerank=False)

        assert report.total_samples == 2
        assert report.avg_hit_rate == 1.0
        assert report.avg_recall_at_k == 1.0
        assert report.mrr == 0.5  # target at rank 2 in both samples
        assert report.avg_faithfulness is None

    @pytest.mark.asyncio
    async def test_evaluate_end_to_end_with_generation_judges(self) -> None:
        cid = uuid.uuid4()
        r_hit = _make_ret("Cloud margin improved 350 bps.", chunk_id=cid)

        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = [r_hit]

        mock_gen = AsyncMock()
        mock_gen.generate_answer.return_value = QueryResult(
            answer="Cloud margin improved by 350 basis points [1].",
            citations=[
                Citation(
                    index=1,
                    chunk_id=cid,
                    document_id=uuid.uuid4(),
                    content="Cloud margin improved 350 bps.",
                    contextualized_text="Q3: Cloud margin improved 350 bps.",
                    score=0.95,
                    metadata={},
                )
            ],
            cited_indices=[1],
            model="mock-llm",
            usage=TokenUsage(total_tokens=40),
        )

        mock_llm = AsyncMock()
        mock_llm.generate.side_effect = [
            GenerationResult(answer='{"score": 1.0, "reason": "Grounded"}', model="m"),
            GenerationResult(answer='{"score": 0.9, "reason": "Direct"}', model="m"),
            GenerationResult(answer='{"score": 0.8, "reason": "Matches ref"}', model="m"),
        ]

        evaluator = RAGEvaluator(
            session=AsyncMock(),
            llm=mock_llm,
            retriever=mock_retriever,
            generator=mock_gen,
        )
        report = await evaluator.evaluate(
            [
                EvalSample(
                    query="How did cloud margins change?",
                    expected_chunk_ids=[cid],
                    reference_answer="Cloud margin increased 350 bps.",
                )
            ],
            top_k=3,
            rerank=False,
            evaluate_generation=True,
        )

        assert report.avg_hit_rate == 1.0
        assert report.avg_faithfulness == 1.0
        assert report.avg_answer_relevance == 0.9
        assert report.avg_answer_correctness == 0.8

    @pytest.mark.asyncio
    async def test_compare_modes(self) -> None:
        r1 = _make_ret("Match")
        mock_retriever = AsyncMock()
        mock_retriever.retrieve.return_value = [r1]

        evaluator = RAGEvaluator(session=AsyncMock(), retriever=mock_retriever)
        reports = await evaluator.compare_modes(
            [EvalSample(query="q", expected_chunk_ids=[r1.chunk_id])],
            rerank=False,
        )
        assert set(reports.keys()) == {"dense", "sparse", "hybrid"}
        assert all(rep.avg_hit_rate == 1.0 for rep in reports.values())


class TestEvaluateAPIRoute:
    def test_evaluate_endpoint(self) -> None:
        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield AsyncMock()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[require_admin] = lambda: AuthenticatedUser(
            id=uuid.UUID("99999999-9999-9999-9999-999999999999"),
            email="admin@example.com",
            role="admin",
        )
        try:
            mock_evaluator = MagicMock()
            mock_evaluator.evaluate = AsyncMock(
                return_value=EvalReport(
                    mode="hybrid",
                    reranked=True,
                    top_k=5,
                    total_samples=1,
                    avg_hit_rate=1.0,
                    avg_recall_at_k=1.0,
                    mrr=1.0,
                    avg_ndcg_at_k=1.0,
                    avg_retrieval_ms=12.5,
                )
            )

            with patch("app.api.v1.evaluate.RAGEvaluator", return_value=mock_evaluator):
                client = TestClient(app)
                resp = client.post(
                    "/api/v1/evaluate",
                    json={
                        "samples": [
                            {"query": "Acme revenue?", "expected_substrings": ["$450 million"]}
                        ],
                        "mode": "hybrid",
                        "top_k": 5,
                        "rerank": True,
                        "evaluate_generation": False,
                    },
                )
                bad_resp = client.post("/api/v1/evaluate", json={"samples": []})

            assert resp.status_code == 200
            data = resp.json()
            assert data["avg_hit_rate"] == 1.0
            assert data["mrr"] == 1.0
            assert bad_resp.status_code == 422
        finally:
            app.dependency_overrides.clear()
