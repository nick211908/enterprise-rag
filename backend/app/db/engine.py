"""
app/db/engine.py — async SQLAlchemy engine + session factory for Neon DB.

Neon DB is a serverless PostgreSQL. We use:
- asyncpg driver (fast, native async)
- SQLAlchemy async engine for ORM / core queries
- Neon's built-in PgBouncer pooler via the pooled connection string

Always use `get_db_session()` as an async context manager in route handlers.
"""
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


_LOCAL_DB_HOSTS = {"localhost", "127.0.0.1", "::1", "postgres", "db"}


def requires_ssl(raw_url: str) -> bool:
    """
    Determine whether TLS should be enforced for `raw_url`.

    Respects explicit `sslmode` query params first; otherwise disables TLS
    for local/Docker hosts and enables it for remote Postgres providers (Neon/RDS).
    """
    from urllib.parse import parse_qs, urlparse  # noqa: PLC0415

    parsed = urlparse(raw_url.strip())
    sslmode_vals = parse_qs(parsed.query).get("sslmode", [])
    if sslmode_vals:
        mode = sslmode_vals[0].strip().lower()
        if mode in ("disable", "allow", "prefer"):
            return False
        if mode in ("require", "verify-ca", "verify-full"):
            return True

    host = (parsed.hostname or "").strip().lower()
    return not (host in _LOCAL_DB_HOSTS or host.endswith(".local"))


def _clean_db_url(url: str) -> str:
    """
    Normalize Postgres URLs for asyncpg.

    - Converts `postgres://` or `postgresql://` -> `postgresql+asyncpg://`
    - Strips libpq-only query params (`sslmode`, `channel_binding`) that
      asyncpg rejects; TLS is passed conditionally via `connect_args`.
    """
    from urllib.parse import parse_qs, urlencode, urlparse, urlunparse  # noqa: PLC0415

    parsed = urlparse(url.strip())
    scheme = parsed.scheme
    if scheme in ("postgres", "postgresql"):
        scheme = "postgresql+asyncpg"

    qs = {
        k: v
        for k, v in parse_qs(parsed.query).items()
        if k not in ("sslmode", "channel_binding")
    }
    cleaned = parsed._replace(scheme=scheme, query=urlencode(qs, doseq=True))
    return urlunparse(cleaned)


def build_engine() -> AsyncEngine:
    """Create the async engine (called once at startup)."""
    settings = get_settings()
    raw_url = settings.database_url.get_secret_value()
    db_url = _clean_db_url(raw_url)

    connect_args: dict[str, object] = {
        "server_settings": {
            "application_name": "contextual-rag-backend",
        },
    }
    if requires_ssl(raw_url):
        connect_args["ssl"] = "require"

    engine = create_async_engine(
        db_url,
        pool_size=settings.db_pool_min_size,
        max_overflow=settings.db_pool_max_size - settings.db_pool_min_size,
        pool_pre_ping=True,          # detect stale connections
        pool_recycle=300,            # recycle every 5 min
        echo=settings.debug,         # log SQL in debug mode
        connect_args=connect_args,
    )
    logger.info(
        "db_engine_created",
        pool_size=settings.db_pool_min_size,
        ssl=requires_ssl(raw_url),
    )
    return engine


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency-injectable async session with automatic rollback on error."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    """Gracefully close all pool connections (called at shutdown)."""
    global _engine
    if _engine is not None:
        await _engine.dispose()
        logger.info("db_engine_disposed")
        _engine = None
