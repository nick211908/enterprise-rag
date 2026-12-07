"""
app/api/deps.py — FastAPI dependency injection helpers (DB, Offline JWT Auth, RBAC).
"""
from __future__ import annotations

import contextlib
import uuid
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    AuthenticatedUser,
    build_authenticated_user,
    decode_access_token,
    lookup_user_role,
    resolve_clerk_user_state,
)
from app.core.config import get_settings
from app.db.engine import get_session_factory

_bearer_scheme = HTTPBearer(auto_error=False)
_SERVICE_ADMIN_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Yield a per-request async DB session.
    Commits on success, rolls back on exception, always closes.
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def verify_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Optional static API key guard when `API_KEY` is configured."""
    settings = get_settings()
    if not settings.api_key or not settings.api_key.get_secret_value():
        return
    if x_api_key != settings.api_key.get_secret_value():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )


async def get_current_user(
    db: Annotated[AsyncSession, Depends(get_db)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> AuthenticatedUser:
    """
    Authenticate caller via offline Bearer JWT (or configured machine X-API-Key).
    """
    settings = get_settings()

    if credentials and credentials.credentials:
        payload = decode_access_token(credentials.credentials)
        sub = payload.get("sub") or payload.get("id")
        db_role: str | None = None
        db_banned = False
        resolved_email: str | None = None
        resolved_name: str | None = None
        clerk_meta_role: str | None = None

        if sub and str(sub).startswith("user_"):
            (
                db_role,
                db_banned,
                resolved_email,
                resolved_name,
                clerk_meta_role,
            ) = await resolve_clerk_user_state(db, payload)
            if clerk_meta_role == "admin" and db_role != "admin":
                db_role = "admin"
        elif sub:
            with contextlib.suppress(ValueError):
                db_role, db_banned = await lookup_user_role(db, uuid.UUID(str(sub)))

        return build_authenticated_user(
            payload,
            db_role=db_role,
            db_banned=db_banned,
            resolved_email=resolved_email,
            resolved_name=resolved_name,
        )

    # Optional machine-to-machine API key fallback when explicitly configured
    if (
        settings.api_key
        and settings.api_key.get_secret_value()
        and x_api_key == settings.api_key.get_secret_value()
    ):
        return AuthenticatedUser(
            id=_SERVICE_ADMIN_ID,
            email="service-api-key@internal",
            name="Service Key",
            role="admin",
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required (Bearer token missing)",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_admin(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthenticatedUser:
    """Require `role == "admin"` for admin and evaluation endpoints."""
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return current_user
