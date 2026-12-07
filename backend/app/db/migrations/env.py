"""
Alembic env.py — configured for async SQLAlchemy + Neon DB.

Reads DATABASE_URL from environment (via pydantic-settings) so
migrations always target the same DB as the running application.
"""
from __future__ import annotations

import asyncio
import os
import sys
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine

# Make sure the app package is importable from the migrations folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from app.db.models import Base  # noqa: E402  # import after sys.path fix

# Alembic Config object (gives access to alembic.ini values)
config = context.config

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Metadata for autogenerate support
target_metadata = Base.metadata


def get_database_url() -> tuple[str, bool]:
    """Pull the URL from app settings and return `(asyncpg_url, use_ssl)`."""
    from app.core.config import get_settings
    from app.db.engine import _clean_db_url, requires_ssl

    raw_url = get_settings().database_url.get_secret_value()
    return _clean_db_url(raw_url), requires_ssl(raw_url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (no live DB connection)."""
    db_url, _ = get_database_url()
    context.configure(
        url=db_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: object) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)  # type: ignore[arg-type]
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations using the async engine."""
    db_url, use_ssl = get_database_url()
    connect_args: dict[str, object] = {"ssl": "require"} if use_ssl else {}
    engine = create_async_engine(
        db_url,
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
