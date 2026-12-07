"""
tests/test_health.py — smoke tests for the health check endpoints.

Uses FastAPI's TestClient (sync) and AsyncClient (async) to verify
the liveness endpoint returns 200 without needing a real DB or Ollama.
"""
from __future__ import annotations

# Override DATABASE_URL before importing the app so settings don't fail
import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable")

from app.db.engine import _clean_db_url, requires_ssl  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def test_db_url_normalization_and_conditional_ssl() -> None:
    assert (
        _clean_db_url("postgresql://u:p@localhost:5433/db?sslmode=disable")
        == "postgresql+asyncpg://u:p@localhost:5433/db"
    )
    assert requires_ssl("postgresql+asyncpg://u:p@localhost:5433/db") is False
    assert requires_ssl("postgresql+asyncpg://u:p@postgres:5432/db") is False
    assert requires_ssl("postgresql+asyncpg://u:p@127.0.0.1:5433/db") is False
    assert requires_ssl("postgresql+asyncpg://u:p@db.neon.tech/neondb") is True
    assert requires_ssl("postgresql+asyncpg://u:p@localhost:5433/db?sslmode=require") is True
    assert requires_ssl("postgresql+asyncpg://u:p@db.rds.amazonaws.com/db?sslmode=disable") is False


def test_liveness(client: TestClient) -> None:
    """GET /api/v1/health must always return 200."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_openapi_schema(client: TestClient) -> None:
    """OpenAPI schema must be accessible."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Contextual RAG"
