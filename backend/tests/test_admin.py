"""
tests/test_admin.py — Unit tests for /health/ready, /admin/* telemetry endpoints,
and /evaluate/compare.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
)

from app.api.deps import get_db, require_admin
from app.core.auth import AuthenticatedUser
from app.db.models import Chunk, Document, QueryLog
from app.evaluation.runner import EvalReport
from app.main import app


def test_readiness_uses_configured_providers() -> None:
    mock_embed = AsyncMock()
    mock_embed.model_name = "mock-embed"
    mock_embed.health_check.return_value = True

    mock_llm = AsyncMock()
    mock_llm.model_name = "mock-llm"
    mock_llm.health_check.return_value = True

    mock_conn = AsyncMock()
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_conn
    mock_engine = MagicMock()
    mock_engine.connect.return_value = mock_cm

    with (
        patch("app.api.v1.health.get_engine", return_value=mock_engine),
        patch("app.api.v1.health.get_embedding_provider", return_value=mock_embed),
        patch("app.api.v1.health.get_llm_provider", return_value=mock_llm),
    ):
        client = TestClient(app)
        resp = client.get("/api/v1/health/ready")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["database"]["ok"] is True
    assert body["embed_provider"]["model"] == "mock-embed"
    assert body["llm_provider"]["model"] == "mock-llm"


class TestAdminEndpoints:
    def test_admin_metrics(self) -> None:
        mock_db = AsyncMock()

        r_docs = MagicMock()
        r_docs.scalar_one.return_value = 3

        r_chunks = MagicMock()
        r_chunks.one.return_value = (42, 40)

        r_jobs = MagicMock()
        r_jobs.all.return_value = [("done", 3), ("failed", 1)]

        r_logs = MagicMock()
        r_logs.one.return_value = (10, 1, 245.5, 1000, 300, 1300, 112.0)

        r_lats = MagicMock()
        r_lats.all.return_value = [(100.0, 50.0), (200.0, 110.0), (450.0, 190.0)]

        r_modes = MagicMock()
        r_modes.all.return_value = [("hybrid", 7), ("dense", 3)]

        mock_db.execute.side_effect = [r_docs, r_chunks, r_jobs, r_logs, r_lats, r_modes]

        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield mock_db

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[require_admin] = lambda: AuthenticatedUser(
            id=uuid.UUID("99999999-9999-9999-9999-999999999999"),
            email="admin@example.com",
            role="admin",
        )
        try:
            client = TestClient(app)
            resp = client.get("/api/v1/admin/metrics")
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        data = resp.json()
        assert data["total_documents"] == 3
        assert data["total_chunks"] == 42
        assert data["embedded_chunks"] == 40
        assert data["jobs"]["done"] == 3
        assert data["jobs"]["failed"] == 1
        assert data["total_queries"] == 10
        assert data["no_context_count"] == 1
        assert data["avg_ttft_ms"] == 112.0
        assert data["p95_ttft_ms"] == 190.0
        assert data["total_tokens"] == 1300
        assert data["mode_counts"]["hybrid"] == 7

    def test_admin_logs_and_chunk_inspector(self) -> None:
        doc_id = uuid.uuid4()
        log_row = MagicMock(spec=QueryLog)
        log_row.id = uuid.uuid4()
        log_row.endpoint = "query"
        log_row.query_text = "What was Q3 revenue?"
        log_row.mode = "hybrid"
        log_row.reranked = True
        log_row.streamed = True
        log_row.document_id = doc_id
        log_row.retrieved_count = 5
        log_row.cited_count = 2
        log_row.no_context = False
        log_row.model = "nemotron-bolt"
        log_row.prompt_tokens = 100
        log_row.completion_tokens = 25
        log_row.total_tokens = 125
        log_row.ttft_ms = 140.0
        log_row.latency_ms = 320.0
        log_row.created_at = datetime.now(UTC)

        r_log_count = MagicMock()
        r_log_count.scalar_one.return_value = 1
        r_log_rows = MagicMock()
        r_log_rows.scalars.return_value.all.return_value = [log_row]

        doc_row = MagicMock(spec=Document)
        doc_row.id = doc_id
        doc_row.name = "q3.pdf"

        chunk_row = MagicMock(spec=Chunk)
        chunk_row.id = uuid.uuid4()
        chunk_row.chunk_index = 0
        chunk_row.content = "Raw chunk"
        chunk_row.contextualized_text = "Context: Raw chunk"
        chunk_row.token_count = 12
        chunk_row.embedding = [0.1, 0.2]
        chunk_row.metadata_ = {"page": 1}

        r_doc = MagicMock()
        r_doc.scalar_one_or_none.return_value = doc_row
        r_chunk_count = MagicMock()
        r_chunk_count.scalar_one.return_value = 1
        r_chunk_rows = MagicMock()
        r_chunk_rows.scalars.return_value.all.return_value = [chunk_row]

        mock_db = AsyncMock()
        mock_db.execute.side_effect = [
            r_log_count,
            r_log_rows,
            r_doc,
            r_chunk_count,
            r_chunk_rows,
        ]

        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield mock_db

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[require_admin] = lambda: AuthenticatedUser(
            id=uuid.UUID("99999999-9999-9999-9999-999999999999"),
            email="admin@example.com",
            role="admin",
        )
        try:
            client = TestClient(app)
            logs_resp = client.get("/api/v1/admin/logs")
            chunks_resp = client.get(f"/api/v1/admin/documents/{doc_id}/chunks")
        finally:
            app.dependency_overrides.clear()

        assert logs_resp.status_code == 200
        assert logs_resp.json()["logs"][0]["query_text"] == "What was Q3 revenue?"

        assert chunks_resp.status_code == 200
        chunks_data = chunks_resp.json()
        assert chunks_data["document_name"] == "q3.pdf"
        assert chunks_data["chunks"][0]["has_embedding"] is True
        assert chunks_data["chunks"][0]["contextualized_text"] == "Context: Raw chunk"

    def test_evaluate_compare_endpoint(self) -> None:
        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield AsyncMock()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[require_admin] = lambda: AuthenticatedUser(
            id=uuid.UUID("99999999-9999-9999-9999-999999999999"),
            email="admin@example.com",
            role="admin",
        )
        try:
            mock_eval = MagicMock()
            mock_eval.compare_modes = AsyncMock(
                return_value={
                    "dense": EvalReport("dense", True, 5, 1, 1.0, 1.0, 0.5, 0.7, 15.0),
                    "hybrid": EvalReport("hybrid", True, 5, 1, 1.0, 1.0, 1.0, 1.0, 22.0),
                }
            )
            with patch("app.api.v1.evaluate.RAGEvaluator", return_value=mock_eval):
                client = TestClient(app)
                resp = client.post(
                    "/api/v1/evaluate/compare",
                    json={
                        "samples": [{"query": "revenue?", "expected_substrings": ["$450M"]}],
                        "modes": ["dense", "hybrid"],
                    },
                )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        compare_reports = resp.json()["reports"]
        assert compare_reports["dense"]["mrr"] == 0.5
        assert compare_reports["hybrid"]["mrr"] == 1.0

    def test_admin_benchmarks_endpoint(self, tmp_path: Path) -> None:
        import json

        sample_report = {
            "benchmark_id": "garage_zero_cost",
            "dataset": "AmazonScience/GaRAGe",
            "evaluated_at": "2026-12-07T08:00:00+00:00",
            "total_dataset_questions": 2366,
            "sample_count": 300,
            "indexed_passages": 4493,
            "top_k": 5,
            "embed_model": "all-MiniLM-L6-v2",
            "embed_dimension": 384,
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "llm_cost_usd": 0.0,
            "embed_time_sec": 45.2,
            "modes": [
                {
                    "mode": "hybrid+rerank",
                    "hit_rate_at_k": 0.9,
                    "recall_at_k": 0.72,
                    "mrr": 0.81,
                    "ndcg_at_k": 0.76,
                    "answer_hit_rate_at_k": 0.85,
                    "answer_recall_at_k": 0.68,
                    "answer_mrr": 0.77,
                    "distractor_rate": 0.25,
                    "avg_latency_ms": 95.0,
                    "p95_latency_ms": 140.0,
                }
            ],
            "slices_by_tag": [],
            "slices_by_complexity": [],
        }
        (tmp_path / "garage_zero_cost.json").write_text(
            json.dumps(sample_report), encoding="utf-8"
        )

        app.dependency_overrides[require_admin] = lambda: AuthenticatedUser(
            id=uuid.UUID("99999999-9999-9999-9999-999999999999"),
            email="admin@example.com",
            role="admin",
        )
        try:
            with patch("app.api.v1.admin._EVAL_RESULTS_DIR", tmp_path):
                client = TestClient(app)
                resp = client.get("/api/v1/admin/benchmarks")
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        reports = resp.json()["reports"]
        assert len(reports) == 1
        assert reports[0]["dataset"] == "AmazonScience/GaRAGe"
        assert reports[0]["llm_cost_usd"] == 0.0
