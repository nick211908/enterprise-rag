"""
app/core/auth.py — Clerk RS256 JWKS + local HS256 JWT authentication & RBAC.

Supports:
  1. Clerk RS256 session JWTs verified via cached JWKS (`CLERK_JWKS_URL` /
     `CLERK_ISSUER` / `CLERK_PUBLISHABLE_KEY`), with optional profile enrichment
     from Clerk Backend API (`CLERK_SECRET_KEY`) and lazy auto-provisioning into
     PostgreSQL `users`.
  2. Local HS256 JWTs for unit tests and optional offline fallback.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import jwt
from fastapi import HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Cache entry: (role, banned, email, name, expires_at)
_ROLE_CACHE: dict[uuid.UUID, tuple[str | None, bool, str | None, str | None, float]] = {}
_ROLE_CACHE_TTL_SEC = 60.0

# Cache Clerk Backend API profiles by Clerk `sub`: (email, name, role, banned, expires_at)
_CLERK_PROFILE_CACHE: dict[str, tuple[str | None, str | None, str | None, bool, float]] = {}
_CLERK_PROFILE_TTL_SEC = 300.0

_JWK_CLIENTS: dict[str, jwt.PyJWKClient] = {}
_JWT_ALGORITHM = "HS256"
_JWT_ISSUER = "contextual-rag-local"


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified caller identity resolved from Clerk/local JWT + database role."""

    id: uuid.UUID
    email: str
    name: str | None = None
    role: str = "user"

    @property
    def is_admin(self) -> bool:
        return self.role.lower() == "admin"


def resolve_user_uuid(sub: str) -> uuid.UUID:
    """
    Convert a token `sub` into a stable UUID.

    UUID strings parse directly; Clerk string IDs (e.g. `user_2abc...`) map
    deterministically via UUIDv5 so existing Postgres UUID ownership columns work
    without altering document/log foreign keys.
    """
    raw = (sub).strip()
    try:
        return uuid.UUID(raw)
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, f"clerk:{raw}")


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted scrypt."""
    salt = secrets.token_hex(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored `scrypt$salt$hex` hash."""
    if not stored_hash:
        return False
    try:
        scheme, salt, expected_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt.encode("utf-8"),
            n=2**14,
            r=8,
            p=1,
            dklen=32,
        )
        return hmac.compare_digest(derived.hex(), expected_hex)
    except Exception:
        return False


def create_access_token(user: AuthenticatedUser) -> str:
    """Issue a signed HS256 JWT for local auth / unit tests."""
    settings = get_settings()
    now = datetime.now(UTC)
    exp = now + timedelta(minutes=settings.auth_token_expire_minutes)
    payload: dict[str, Any] = {
        "sub": str(user.id),
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "iss": _JWT_ISSUER,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(
        payload,
        settings.auth_secret_key.get_secret_value(),
        algorithm=_JWT_ALGORITHM,
    )


def _get_jwk_client(jwks_url: str) -> jwt.PyJWKClient:
    client = _JWK_CLIENTS.get(jwks_url)
    if client is None:
        client = jwt.PyJWKClient(jwks_url, cache_jwk_set=True, lifespan=3600)
        _JWK_CLIENTS[jwks_url] = client
    return client


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify and decode either a Clerk RS256 JWKS token or a local HS256 JWT."""
    settings = get_settings()
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        logger.warning("jwt_header_parse_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    alg = str(header.get("alg") or "")

    try:
        if alg == _JWT_ALGORITHM:
            payload: dict[str, Any] = jwt.decode(
                token,
                settings.auth_secret_key.get_secret_value(),
                algorithms=[_JWT_ALGORITHM],
                issuer=_JWT_ISSUER,
                leeway=60,
            )
            return payload

        jwks_url = settings.resolved_clerk_jwks_url
        if not jwks_url:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Clerk JWKS URL is not configured on backend",
                headers={"WWW-Authenticate": "Bearer"},
            )
        signing_key = _get_jwk_client(jwks_url).get_signing_key_from_jwt(token)
        decode_kwargs: dict[str, Any] = {
            "algorithms": ["RS256"],
            "options": {"verify_aud": False},
            "leeway": 60,
        }
        if settings.resolved_clerk_issuer:
            decode_kwargs["issuer"] = settings.resolved_clerk_issuer

        clerk_payload: dict[str, Any] = jwt.decode(token, signing_key.key, **decode_kwargs)
        return clerk_payload
    except HTTPException:
        raise
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.PyJWTError as exc:
        logger.warning("jwt_decode_failed", alg=alg, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def invalidate_role_cache(user_id: uuid.UUID | None = None) -> None:
    """Clear cached role entries for one user or all users."""
    if user_id is None:
        _ROLE_CACHE.clear()
        _CLERK_PROFILE_CACHE.clear()
    else:
        _ROLE_CACHE.pop(user_id, None)


async def fetch_clerk_user_profile(
    clerk_user_id: str,
) -> tuple[str | None, str | None, str | None, bool]:
    """
    Fetch primary email, display name, public_metadata.role, and banned flag
    from Clerk Backend API when `CLERK_SECRET_KEY` is configured (cached 5 min).
    """
    now = time.monotonic()
    cached = _CLERK_PROFILE_CACHE.get(clerk_user_id)
    if cached is not None and cached[4] > now:
        return cached[0], cached[1], cached[2], cached[3]

    settings = get_settings()
    secret = (
        settings.clerk_secret_key.get_secret_value().strip()
        if settings.clerk_secret_key
        else ""
    )
    if not secret:
        return None, None, None, False

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"https://api.clerk.com/v1/users/{clerk_user_id}",
                headers={"Authorization": f"Bearer {secret}"},
            )
        if resp.status_code != 200:
            logger.warning("clerk_api_profile_failed", status=resp.status_code)
            return None, None, None, False
        data = resp.json()
        primary_id = data.get("primary_email_address_id")
        email: str | None = None
        for entry in data.get("email_addresses") or []:
            if entry.get("id") == primary_id and entry.get("email_address"):
                email = str(entry["email_address"]).strip().lower()
                break
        if not email and data.get("email_addresses"):
            first_addr = data["email_addresses"][0].get("email_address")
            if first_addr:
                email = str(first_addr).strip().lower()

        first = str(data.get("first_name") or "").strip()
        last = str(data.get("last_name") or "").strip()
        full_name = f"{first} {last}".strip() or None
        pub_meta = data.get("public_metadata") or {}
        meta_role = str(pub_meta.get("role")).lower() if pub_meta.get("role") else None
        banned = bool(data.get("banned", False) or data.get("locked", False))

        _CLERK_PROFILE_CACHE[clerk_user_id] = (
            email,
            full_name,
            meta_role,
            banned,
            now + _CLERK_PROFILE_TTL_SEC,
        )
        return email, full_name, meta_role, banned
    except Exception as exc:
        logger.warning("clerk_api_profile_error", error=str(exc))
        return None, None, None, False


async def lookup_user_role(
    db: AsyncSession, user_id: uuid.UUID
) -> tuple[str | None, bool]:
    """
    Query local `users` table for `role` and `banned` status with a 60s TTL cache.
    """
    now = time.monotonic()
    cached = _ROLE_CACHE.get(user_id)
    if cached is not None and cached[4] > now:
        return cached[0], cached[1]

    try:
        row = (
            await db.execute(
                text("SELECT role, banned FROM users WHERE id = :uid"),
                {"uid": user_id},
            )
        ).first()
        if row is None:
            return None, False
        db_role = str(row[0]) if row[0] is not None else None
        db_banned = bool(row[1]) if row[1] is not None else False
        _ROLE_CACHE[user_id] = (db_role, db_banned, None, None, now + _ROLE_CACHE_TTL_SEC)
        return db_role, db_banned
    except Exception:
        return None, False


async def resolve_clerk_user_state(
    db: AsyncSession,
    payload: dict[str, Any],
) -> tuple[str | None, bool, str | None, str | None, str | None]:
    """
    Resolve `(db_role, db_banned, email, name, clerk_meta_role)` for a Clerk JWT,
    lazily upserting the user in PostgreSQL `users` so `set_admin.py` and
    document ownership work identically for Clerk accounts.
    """
    sub = str(payload.get("sub") or "")
    user_uuid = resolve_user_uuid(sub)
    now = time.monotonic()

    cached = _ROLE_CACHE.get(user_uuid)
    if cached is not None and cached[4] > now:
        return cached[0], cached[1], cached[2], cached[3], None

    email = str(payload.get("email") or "").strip().lower() or None
    name = str(payload["name"]).strip() if payload.get("name") else None
    clerk_meta_role: str | None = None
    clerk_banned = False

    if not email and sub.startswith("user_"):
        c_email, c_name, c_role, c_banned = await fetch_clerk_user_profile(sub)
        email = c_email or email
        name = name or c_name
        clerk_meta_role = c_role
        clerk_banned = c_banned

    settings = get_settings()
    admin_allowlist = {e.lower().strip() for e in settings.admin_emails if e.strip()}

    try:
        row = (
            await db.execute(
                text(
                    "SELECT role, banned, email, name FROM users "
                    "WHERE id = :uid OR clerk_id = :cid"
                ),
                {"uid": user_uuid, "cid": sub},
            )
        ).first()
        if row is not None:
            db_role = str(row[0]) if row[0] is not None else None
            db_banned = bool(row[1]) if row[1] is not None else False
            db_email = str(row[2]) if row[2] is not None else None
            db_name = str(row[3]) if row[3] is not None else None
            if email and db_email and db_email.endswith("@clerk.local") and db_email != email:
                await db.execute(
                    text(
                        "UPDATE users SET email = :email, name = COALESCE(:name, name) "
                        "WHERE id = :uid"
                    ),
                    {"email": email, "name": name, "uid": user_uuid},
                )
                db_email = email
            resolved_email = email or db_email
            resolved_name = name or db_name
        else:
            initial_email = email or f"{sub}@clerk.local"
            initial_name = name or (initial_email.split("@")[0] if "@" in initial_email else sub)
            initial_role = (
                "admin"
                if (initial_email.lower() in admin_allowlist or clerk_meta_role == "admin")
                else "user"
            )
            await db.execute(
                text(
                    "INSERT INTO users (id, clerk_id, email, name, role, banned) "
                    "VALUES (:uid, :cid, :email, :name, :role, :banned) "
                    "ON CONFLICT (id) DO UPDATE SET "
                    "clerk_id = COALESCE(users.clerk_id, EXCLUDED.clerk_id)"
                ),
                {
                    "uid": user_uuid,
                    "cid": sub,
                    "email": initial_email,
                    "name": initial_name,
                    "role": initial_role,
                    "banned": clerk_banned,
                },
            )
            db_role = initial_role
            db_banned = clerk_banned
            resolved_email = initial_email
            resolved_name = initial_name

        _ROLE_CACHE[user_uuid] = (
            db_role,
            db_banned or clerk_banned,
            resolved_email,
            resolved_name,
            now + _ROLE_CACHE_TTL_SEC,
        )
        return db_role, db_banned or clerk_banned, resolved_email, resolved_name, clerk_meta_role
    except Exception as exc:
        logger.warning("clerk_user_sync_fallback", error=str(exc))
        return None, clerk_banned, email, name, clerk_meta_role


def build_authenticated_user(
    payload: dict[str, Any],
    *,
    db_role: str | None = None,
    db_banned: bool = False,
    resolved_email: str | None = None,
    resolved_name: str | None = None,
) -> AuthenticatedUser:
    """Construct AuthenticatedUser from verified JWT claims and optional DB role."""
    settings = get_settings()
    if db_banned or bool(payload.get("banned", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is suspended",
        )

    sub = payload.get("sub") or payload.get("id")
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing subject claim",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_uuid = resolve_user_uuid(str(sub))
    email = str(resolved_email or payload.get("email") or "").strip()
    name = (
        resolved_name
        if resolved_name is not None
        else (str(payload["name"]) if payload.get("name") else None)
    )

    pub_meta = payload.get("public_metadata")
    meta = payload.get("metadata")
    meta_role = None
    if isinstance(pub_meta, dict) and pub_meta.get("role"):
        meta_role = str(pub_meta["role"])
    elif isinstance(meta, dict) and meta.get("role"):
        meta_role = str(meta["role"])

    admin_allowlist = {e.lower().strip() for e in settings.admin_emails if e.strip()}
    token_role = str(payload.get("role") or meta_role or "user").lower()

    if (
        (email and email.lower() in admin_allowlist)
        or (db_role and db_role.lower() == "admin")
        or token_role == "admin"
    ):
        resolved_role = "admin"
    else:
        resolved_role = (db_role or token_role or "user").lower()

    return AuthenticatedUser(
        id=user_uuid,
        email=email,
        name=name,
        role=resolved_role,
    )
