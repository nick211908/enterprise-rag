"""
tests/test_auth_rbac.py — Tests for offline local JWT auth, password hashing,
RBAC enforcement, and per-user document/retrieval isolation.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
)

from app.api.deps import get_current_user, get_db
from app.core.auth import (
    AuthenticatedUser,
    build_authenticated_user,
    create_access_token,
    decode_access_token,
    hash_password,
    invalidate_role_cache,
    resolve_user_uuid,
    verify_password,
)
from app.core.config import Settings
from app.db.models import Chunk
from app.main import app
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever


class TestPasswordAndJWT:
    def test_password_hash_and_verify(self) -> None:
        hashed = hash_password("secret-pass-123")
        assert hashed.startswith("scrypt$")
        assert verify_password("secret-pass-123", hashed) is True
        assert verify_password("wrong-pass", hashed) is False

    def test_create_and_decode_access_token(self) -> None:
        uid = uuid.uuid4()
        user = AuthenticatedUser(
            id=uid,
            email="alice@example.com",
            name="Alice",
            role="admin",
        )
        token = create_access_token(user)
        payload = decode_access_token(token)
        assert payload["sub"] == str(uid)
        assert payload["email"] == "alice@example.com"
        assert payload["role"] == "admin"

    def test_clerk_publishable_key_resolution_and_rs256_jwks(self) -> None:
        # "clerk.example.com$" base64-encoded => Y2xlcmsuZXhhbXBsZS5jb20k
        s = Settings(
            database_url="postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
            clerk_publishable_key="pk_test_Y2xlcmsuZXhhbXBsZS5jb20k",
        )
        assert s.resolved_clerk_issuer == "https://clerk.example.com"
        assert s.resolved_clerk_jwks_url == "https://clerk.example.com/.well-known/jwks.json"

        priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub = priv.public_key()
        token = jwt.encode(
            {
                "sub": "user_2clerkTest123",
                "email": "clerkuser@example.com",
                "public_metadata": {"role": "admin"},
                "iss": "https://clerk.example.com",
                "exp": 9999999999,
            },
            priv,
            algorithm="RS256",
            headers={"kid": "kid-1"},
        )
        mock_jwk = MagicMock()
        mock_jwk.key = pub
        mock_client = MagicMock()
        mock_client.get_signing_key_from_jwt.return_value = mock_jwk

        with (
            patch("app.core.auth.get_settings", return_value=s),
            patch("app.core.auth._get_jwk_client", return_value=mock_client),
        ):
            payload = decode_access_token(token)
            user = build_authenticated_user(payload)

        assert payload["sub"] == "user_2clerkTest123"
        assert user.id == resolve_user_uuid("user_2clerkTest123")
        assert user.id == resolve_user_uuid("user_2clerkTest123")
        assert user.email == "clerkuser@example.com"
        assert user.is_admin is True


class TestRoleResolution:
    def test_build_authenticated_user_roles(self) -> None:
        uid = str(uuid.uuid4())
        user = build_authenticated_user(
            {"sub": uid, "email": "alice@example.com", "role": "user"}
        )
        assert user.id == uuid.UUID(uid)
        assert user.role == "user"
        assert user.is_admin is False

        admin = build_authenticated_user(
            {"sub": uid, "email": "boss@example.com", "role": "user"},
            db_role="admin",
        )
        assert admin.role == "admin"
        assert admin.is_admin is True


class TestRBACEnforcement:
    def test_unauthenticated_requests_rejected_401(self) -> None:
        app.dependency_overrides.clear()
        client = TestClient(app)
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/documents").status_code == 401
        assert client.get("/api/v1/admin/metrics").status_code == 401
        assert client.post("/api/v1/evaluate", json={"samples": []}).status_code == 401

    def test_regular_user_blocked_from_admin_and_evaluate(self) -> None:
        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield AsyncMock()

        regular_user = AuthenticatedUser(
            id=uuid.uuid4(),
            email="regular@example.com",
            name="Regular User",
            role="user",
        )
        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_current_user] = lambda: regular_user
        try:
            client = TestClient(app)
            me_resp = client.get("/api/v1/auth/me")
            assert me_resp.status_code == 200
            assert me_resp.json()["is_admin"] is False

            admin_resp = client.get("/api/v1/admin/metrics")
            assert admin_resp.status_code == 403

            eval_resp = client.post(
                "/api/v1/evaluate",
                json={"samples": [{"query": "test"}]},
            )
            assert eval_resp.status_code == 403
        finally:
            app.dependency_overrides.clear()

    def test_offline_bearer_jwt_verified_with_db_role_lookup(self) -> None:
        uid = uuid.uuid4()
        invalidate_role_cache()
        token = create_access_token(
            AuthenticatedUser(
                id=uid,
                email="admin@example.com",
                name="Admin User",
                role="user",
            )
        )

        mock_db = AsyncMock()
        r_role = MagicMock()
        r_role.first.return_value = ("admin", False)
        mock_db.execute.return_value = r_role

        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield mock_db

        app.dependency_overrides[get_db] = _override_db
        try:
            client = TestClient(app)
            resp = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["id"] == str(uid)
            assert data["role"] == "admin"
            assert data["is_admin"] is True

            # Second request within TTL uses cached role without querying DB again
            resp2 = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp2.status_code == 200
            assert mock_db.execute.call_count == 1
        finally:
            invalidate_role_cache()
            app.dependency_overrides.clear()

    def test_signup_and_login_flow(self) -> None:
        mock_db = AsyncMock()
        no_existing = MagicMock()
        no_existing.scalar_one_or_none.return_value = None

        def _add_side_effect(obj: object) -> None:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()  # type: ignore[attr-defined]

        mock_db.add = MagicMock(side_effect=_add_side_effect)
        mock_db.execute.return_value = no_existing

        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield mock_db

        app.dependency_overrides[get_db] = _override_db
        try:
            client = TestClient(app)
            signup_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "email": "newuser@example.com",
                    "password": "password123",
                    "name": "New User",
                },
            )
            assert signup_resp.status_code == 201
            signup_body = signup_resp.json()
            assert signup_body["token_type"] == "bearer"
            assert signup_body["user"]["email"] == "newuser@example.com"
            assert signup_body["user"]["role"] == "user"
            assert signup_body["access_token"]

            # Login verifies stored scrypt password hash
            created_user = mock_db.add.call_args[0][0]
            found_user = MagicMock()
            found_user.scalar_one_or_none.return_value = created_user
            mock_db.execute.return_value = found_user

            login_resp = client.post(
                "/api/v1/auth/login",
                json={"email": "newuser@example.com", "password": "password123"},
            )
            assert login_resp.status_code == 200
            assert login_resp.json()["user"]["email"] == "newuser@example.com"

            bad_login = client.post(
                "/api/v1/auth/login",
                json={"email": "newuser@example.com", "password": "wrong"},
            )
            assert bad_login.status_code == 401
        finally:
            invalidate_role_cache()
            app.dependency_overrides.clear()

    def test_clerk_rs256_token_auto_provisions_user_in_db(self) -> None:
        invalidate_role_cache()
        priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub = priv.public_key()
        clerk_sub = "user_2provision999"
        token = jwt.encode(
            {
                "sub": clerk_sub,
                "email": "clerknew@example.com",
                "name": "Clerk User",
                "iss": "https://clerk.example.com",
                "exp": 9999999999,
            },
            priv,
            algorithm="RS256",
            headers={"kid": "kid-1"},
        )
        s = Settings(
            database_url="postgresql+asyncpg://test:test@localhost/testdb?sslmode=disable",
            clerk_publishable_key="pk_test_Y2xlcmsuZXhhbXBsZS5jb20k",
        )
        mock_jwk = MagicMock()
        mock_jwk.key = pub
        mock_client = MagicMock()
        mock_client.get_signing_key_from_jwt.return_value = mock_jwk

        mock_db = AsyncMock()
        not_found = MagicMock()
        not_found.first.return_value = None
        mock_db.execute.return_value = not_found

        async def _override_db() -> AsyncIterator[AsyncMock]:
            yield mock_db

        app.dependency_overrides[get_db] = _override_db
        try:
            with (
                patch("app.core.auth.get_settings", return_value=s),
                patch("app.core.auth._get_jwk_client", return_value=mock_client),
            ):
                client = TestClient(app)
                resp = client.get(
                    "/api/v1/auth/me",
                    headers={"Authorization": f"Bearer {token}"},
                )
            assert resp.status_code == 200
            body = resp.json()
            assert body["id"] == str(resolve_user_uuid(clerk_sub))
            assert body["email"] == "clerknew@example.com"
            assert body["role"] == "user"
            # Expect SELECT lookup + INSERT upsert into users
            assert mock_db.execute.call_count == 2
        finally:
            invalidate_role_cache()
            app.dependency_overrides.clear()


class TestRetrievalOwnerIsolation:
    @pytest.mark.asyncio
    async def test_dense_and_sparse_scope_by_owner_id(self) -> None:
        owner_id = uuid.uuid4()
        session = AsyncMock()
        mock_result = MagicMock()
        empty_rows: list[tuple[Chunk, float]] = []
        mock_result.all.return_value = empty_rows
        session.execute.return_value = mock_result

        mock_embed = AsyncMock()
        mock_embed.embed_query.return_value = [0.1, 0.2, 0.3]

        dense = DenseRetriever(session=session, embedding_provider=mock_embed)
        await dense.retrieve("secret query", top_k=5, owner_id=owner_id)
        dense_sql = str(session.execute.call_args[0][0])
        assert "JOIN documents ON chunks.document_id = documents.id" in dense_sql
        assert "documents.user_id =" in dense_sql
        assert "documents.is_global IS true" in dense_sql

        sparse = SparseRetriever(session=session)
        await sparse.retrieve("secret query", top_k=5, owner_id=owner_id)
        sparse_sql = str(session.execute.call_args[0][0])
        assert "JOIN documents ON chunks.document_id = documents.id" in sparse_sql
        assert "documents.user_id =" in sparse_sql
        assert "documents.is_global IS true" in sparse_sql
