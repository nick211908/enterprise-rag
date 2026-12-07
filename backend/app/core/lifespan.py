"""
app/core/lifespan.py — FastAPI lifespan context manager.

Handles ordered startup and shutdown of all shared resources:
  startup:  logging → DB engine → Ollama health check → LangSmith
  shutdown: DB engine disposal

FastAPI 0.93+ accepts a lifespan parameter on the app constructor.
"""
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.engine import dispose_engine, get_engine
from app.providers.factory import get_embedding_provider, get_llm_provider
from app.retrieval.reranker import CrossEncoderReranker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # ------------------------------------------------------------------ #
    # STARTUP                                                              #
    # ------------------------------------------------------------------ #
    configure_logging()
    logger = get_logger(__name__)
    settings = get_settings()

    logger.info(
        "startup_begin",
        app=settings.app_name,
        version=settings.app_version,
        env=settings.environment,
    )

    # 1. Warm up DB connection pool (validates Neon DB credentials early)
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.exec_driver_sql("SELECT 1")
        logger.info("db_connected", url_host=_mask_url(settings.database_url.get_secret_value()))
    except Exception as exc:
        logger.warning(
            "db_connection_failed",
            error=str(exc),
            hint="Server will start but DB-dependent routes will fail. Check DATABASE_URL in .env",
        )

    # 2. Verify Embedding provider is reachable
    embed_provider = get_embedding_provider()
    embed_ok = await embed_provider.health_check()
    if embed_ok:
        logger.info(
            "embed_provider_ready",
            provider=settings.embed_provider,
            model=embed_provider.model_name,
        )
    else:
        logger.warning(
            "embed_provider_unavailable",
            provider=settings.embed_provider,
            model=embed_provider.model_name,
            hint=f"Check {settings.embed_provider.upper()} API credentials / connection",
        )

    # 3. Verify LLM provider is reachable
    llm_provider = get_llm_provider()
    llm_ok = await llm_provider.health_check()
    if llm_ok:
        logger.info(
            "llm_provider_ready",
            provider=settings.llm_provider,
            model=llm_provider.model_name,
        )
    else:
        logger.warning(
            "llm_provider_unavailable",
            provider=settings.llm_provider,
            model=llm_provider.model_name,
            hint=f"Check {settings.llm_provider.upper()} API credentials / connection",
        )

    # 3b. Preload CrossEncoder reranker weights so the first query is warm
    try:
        reranker = CrossEncoderReranker()
        await reranker.warmup()
        logger.info("reranker_ready", model=reranker.model_name)
    except Exception as exc:
        logger.warning("reranker_warmup_failed", error=str(exc))

    # 4. Configure LangSmith tracing (optional — only if API key is set)
    if settings.langchain_tracing_v2 and settings.langchain_api_key:
        import os
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key.get_secret_value()
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        logger.info("langsmith_tracing_enabled", project=settings.langchain_project)
    else:
        logger.info("langsmith_tracing_disabled")

    logger.info("startup_complete")

    yield  # ← application runs here

    # ------------------------------------------------------------------ #
    # SHUTDOWN                                                             #
    # ------------------------------------------------------------------ #
    logger.info("shutdown_begin")
    await dispose_engine()
    logger.info("shutdown_complete")


def _mask_url(url: str) -> str:
    """Return the host portion of a DB URL for safe logging."""
    try:
        from urllib.parse import urlparse
        return urlparse(url).hostname or "unknown"
    except Exception:
        return "unknown"
