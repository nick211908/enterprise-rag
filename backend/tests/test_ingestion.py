"""
tests/test_ingestion.py — unit tests for the ingestion layer.

Tests the extractors and the ingest API route (mocked DB).
No real DB or Ollama needed — all external I/O is patched.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
)

from app.api.deps import get_current_user, get_db  # noqa: E402
from app.core.auth import AuthenticatedUser  # noqa: E402
from app.main import app  # noqa: E402

# ---------------------------------------------------------------------------
# Extractor unit tests (no I/O — operate on in-memory bytes)
# ---------------------------------------------------------------------------

class TestExtractors:
    def test_plain_text(self) -> None:
        from app.ingestion.extractors import extract
        result = extract(b"Hello world\nLine two", "txt")
        assert "Hello world" in result.raw_text
        assert "Line two" in result.raw_text

    def test_markdown(self) -> None:
        from app.ingestion.extractors import extract
        result = extract(b"# Title\n\nSome paragraph.", "md")
        assert "Title" in result.raw_text

    def test_html(self) -> None:
        from app.ingestion.extractors import extract
        html = b"<html><body><h1>Test</h1><p>Content here</p></body></html>"
        result = extract(html, "html")
        assert "Test" in result.raw_text
        assert "Content" in result.raw_text

    def test_unsupported_type_raises(self) -> None:
        from app.ingestion.extractors import extract
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract(b"data", "xyz")

    def test_extension_from_filename(self) -> None:
        from app.ingestion.extractors import extension_from_filename
        assert extension_from_filename("report.PDF") == "pdf"
        assert extension_from_filename("notes.md") == "md"
        assert extension_from_filename("no_ext") == ""


# ---------------------------------------------------------------------------
# Ingest API tests (mocked DB session)
# ---------------------------------------------------------------------------

@pytest.fixture()
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        email="user@example.com",
        role="user",
    )
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.clear()


class TestIngestEndpoint:
    def test_ingest_txt_returns_202(self, client: TestClient) -> None:
        """Upload a text file — expect 202 with job info."""
        mock_session = AsyncMock()
        mock_session.add = MagicMock()
        mock_session.commit = AsyncMock()

        async def override_get_db():  # type: ignore[no-untyped-def]
            yield mock_session

        with patch("app.api.v1.ingest._run_ingestion_in_own_session", new_callable=AsyncMock):
            app.dependency_overrides[get_db] = override_get_db
            response = client.post(
                "/api/v1/ingest",
                files={"files": ("test.txt", b"Hello RAG world", "text/plain")},
            )

        assert response.status_code == 202
        data = response.json()
        assert len(data["jobs"]) == 1
        assert data["jobs"][0]["filename"] == "test.txt"
        assert data["jobs"][0]["status"] == "pending"

    def test_ingest_unsupported_type_returns_415(self, client: TestClient) -> None:
        mock_session = AsyncMock()

        async def override_get_db():  # type: ignore[no-untyped-def]
            yield mock_session

        app.dependency_overrides[get_db] = override_get_db
        response = client.post(
            "/api/v1/ingest",
            files={"files": ("malware.exe", b"binary", "application/octet-stream")},
        )

        assert response.status_code == 415

    def test_ingest_no_files_returns_400(self, client: TestClient) -> None:
        response = client.post("/api/v1/ingest")
        assert response.status_code in (400, 422)


class TestRunIngestionService:
    @pytest.mark.asyncio
    async def test_run_ingestion_chunks_and_contextualizes(self) -> None:
        import uuid

        from app.db.models import Document, IngestionJob
        from app.ingestion.service import run_ingestion
        from tests.test_contextualizer import MockLLM

        doc_id = uuid.uuid4()
        job_id = uuid.uuid4()

        mock_doc = Document(
            id=doc_id,
            name="test.txt",
            file_type="txt",
            metadata_={},
            status="pending",
        )
        mock_job = IngestionJob(
            id=job_id,
            document_id=doc_id,
            status="pending",
        )

        mock_session = AsyncMock()

        def mock_execute(query: object) -> MagicMock:
            mock_res = MagicMock()
            q_str = str(query)
            if "ingestion_jobs" in q_str:
                mock_res.scalar_one.return_value = mock_job
            else:
                mock_res.scalar_one.return_value = mock_doc
            return mock_res

        mock_session.execute = AsyncMock(side_effect=mock_execute)
        mock_session.add_all = MagicMock()
        mock_session.commit = AsyncMock()

        mock_llm = MockLLM(response_text="Situating context for test document.")
        mock_embed = AsyncMock()
        mock_embed.embed = AsyncMock(return_value=MagicMock(embeddings=[[0.1] * 4096]))

        with patch("app.ingestion.service.save_file", new_callable=AsyncMock):
            await run_ingestion(
                document_id=doc_id,
                job_id=job_id,
                filename="test.txt",
                data=b"This is document content to be ingested and contextualized.",
                session=mock_session,
                llm=mock_llm,
                embedding_provider=mock_embed,
            )

        assert mock_doc.status == "indexed"
        assert mock_job.status == "done"
        assert mock_session.add_all.called
        added_chunks = mock_session.add_all.call_args[0][0]
        assert len(added_chunks) > 0
        assert "Situating context" in added_chunks[0].contextualized_text
        assert added_chunks[0].embedding == [0.1] * 4096

