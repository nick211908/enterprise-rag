"""
app/api/v1/health.py — liveness and readiness health check endpoints.

GET /api/v1/health        → liveness  (is the process running?)
GET /api/v1/health/ready  → readiness (are DB, embed provider, and LLM provider up?)
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter
from pydantic import BaseModel

from app.core.config import get_settings
from app.db.engine import get_engine
from app.providers.factory import get_embedding_provider, get_llm_provider

router = APIRouter(prefix="/health", tags=["health"])


class LivenessResponse(BaseModel):
    status: str
    version: str


class DependencyStatus(BaseModel):
    ok: bool
    provider: str | None = None
    model: str | None = None
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: str  # "ready" | "degraded" | "not_ready"
    database: DependencyStatus
    embed_provider: DependencyStatus
    llm_provider: DependencyStatus


@router.get("", response_model=LivenessResponse, summary="Liveness probe")
async def liveness() -> LivenessResponse:
    """Always returns 200 if the process is alive."""
    settings = get_settings()
    return LivenessResponse(status="ok", version=settings.app_version)


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def readiness() -> ReadinessResponse:
    """
    Check Neon DB, active Embedding provider, and active LLM provider concurrently.
    Returns HTTP 200 even if degraded — callers should inspect the body.
    """
    db_status, embed_status, llm_status = await asyncio.gather(
        _check_db(),
        _check_embed(),
        _check_llm(),
        return_exceptions=False,
    )

    all_ok = db_status.ok and embed_status.ok and llm_status.ok
    overall = "ready" if all_ok else ("degraded" if db_status.ok else "not_ready")

    return ReadinessResponse(
        status=overall,
        database=db_status,
        embed_provider=embed_status,
        llm_provider=llm_status,
    )


async def _check_db() -> DependencyStatus:
    try:
        async with get_engine().connect() as conn:
            await conn.exec_driver_sql("SELECT 1")
        return DependencyStatus(ok=True, provider="neon-postgres")
    except Exception as exc:
        return DependencyStatus(ok=False, provider="neon-postgres", detail=str(exc))


async def _check_embed() -> DependencyStatus:
    settings = get_settings()
    try:
        provider = get_embedding_provider()
        ok = await provider.health_check()
        return DependencyStatus(
            ok=ok,
            provider=str(settings.embed_provider.value),
            model=provider.model_name,
            detail=None if ok else "embedding provider health check failed",
        )
    except Exception as exc:
        return DependencyStatus(
            ok=False,
            provider=str(settings.embed_provider.value),
            detail=str(exc),
        )


async def _check_llm() -> DependencyStatus:
    settings = get_settings()
    try:
        provider = get_llm_provider()
        ok = await provider.health_check()
        return DependencyStatus(
            ok=ok,
            provider=settings.llm_provider,
            model=provider.model_name,
            detail=None if ok else "LLM provider health check failed",
        )
    except Exception as exc:
        return DependencyStatus(
            ok=False,
            provider=settings.llm_provider,
            detail=str(exc),
        )
