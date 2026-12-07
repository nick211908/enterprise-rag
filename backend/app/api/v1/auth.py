"""
app/api/v1/auth.py — Offline local authentication & caller role introspection endpoints.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.core.auth import (
    AuthenticatedUser,
    create_access_token,
    hash_password,
    invalidate_role_cache,
    verify_password,
)
from app.core.config import get_settings
from app.db.models import User

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthMeResponse(BaseModel):
    id: uuid.UUID
    email: str
    name: str | None
    role: str
    is_admin: bool


class SignUpRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=6, max_length=256)
    name: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=1, max_length=256)


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthMeResponse


def _to_auth_me(user: AuthenticatedUser) -> AuthMeResponse:
    return AuthMeResponse(
        id=user.id,
        email=user.email,
        name=user.name,
        role=user.role,
        is_admin=user.is_admin,
    )


@router.post(
    "/signup",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register an offline local account",
)
async def signup(
    payload: SignUpRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AuthTokenResponse:
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Please enter a valid email address",
        )

    existing = await db.execute(select(User).where(func.lower(User.email) == email))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    settings = get_settings()
    admin_allowlist = {e.lower().strip() for e in settings.admin_emails if e.strip()}
    role = "admin" if email in admin_allowlist else "user"
    display_name = payload.name.strip() if payload.name and payload.name.strip() else None

    db_user = User(
        email=email,
        name=display_name or email.split("@")[0],
        password_hash=hash_password(payload.password),
        role=role,
        banned=False,
    )
    db.add(db_user)
    await db.flush()
    invalidate_role_cache(db_user.id)

    auth_user = AuthenticatedUser(
        id=db_user.id,
        email=db_user.email,
        name=db_user.name,
        role=db_user.role,
    )
    return AuthTokenResponse(
        access_token=create_access_token(auth_user),
        user=_to_auth_me(auth_user),
    )


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    summary="Sign in with offline local credentials",
)
async def login(
    payload: LoginRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AuthTokenResponse:
    email = payload.email.strip().lower()
    result = await db.execute(select(User).where(func.lower(User.email) == email))
    db_user = result.scalar_one_or_none()

    if db_user is None or not verify_password(payload.password, db_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    if db_user.banned:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is suspended",
        )

    settings = get_settings()
    admin_allowlist = {e.lower().strip() for e in settings.admin_emails if e.strip()}
    resolved_role = "admin" if email in admin_allowlist else (db_user.role or "user").lower()

    auth_user = AuthenticatedUser(
        id=db_user.id,
        email=db_user.email,
        name=db_user.name,
        role=resolved_role,
    )
    return AuthTokenResponse(
        access_token=create_access_token(auth_user),
        user=_to_auth_me(auth_user),
    )


@router.get("/me", response_model=AuthMeResponse, summary="Get authenticated user profile & role")
async def auth_me(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthMeResponse:
    """Return the caller's verified identity and resolved RBAC role."""
    return _to_auth_me(current_user)
