"""Tests for JWT authentication and RBAC."""

import uuid

import pytest
from jose import jwt as jose_jwt

from astraea.auth.jwt import create_access_token, create_refresh_token, decode_token
from astraea.auth.passwords import hash_password, verify_password
from astraea.auth.rbac import Role, has_role, ROLE_HIERARCHY
from astraea.config import settings


# ---------------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------------

class TestPasswords:
    def test_hash_and_verify(self):
        raw = "S3cureP@ssw0rd!"
        hashed = hash_password(raw)
        assert hashed != raw
        assert verify_password(raw, hashed) is True

    def test_wrong_password(self):
        hashed = hash_password("correct")
        assert verify_password("wrong", hashed) is False

    def test_hash_is_different_each_time(self):
        h1 = hash_password("same")
        h2 = hash_password("same")
        assert h1 != h2  # bcrypt salts differ


# ---------------------------------------------------------------------------
# JWT tokens
# ---------------------------------------------------------------------------

class TestJWT:
    def test_create_and_decode_access_token(self):
        user_id = str(uuid.uuid4())
        token = create_access_token({"sub": user_id})
        payload = decode_token(token)
        assert payload["sub"] == user_id
        assert payload["type"] == "access"

    def test_create_and_decode_refresh_token(self):
        user_id = str(uuid.uuid4())
        token = create_refresh_token({"sub": user_id})
        payload = decode_token(token)
        assert payload["sub"] == user_id
        assert payload["type"] == "refresh"

    def test_decode_invalid_token_raises(self):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            decode_token("not.a.valid.token")
        assert exc_info.value.status_code == 401

    def test_decode_token_without_sub_raises(self):
        from fastapi import HTTPException
        token = jose_jwt.encode(
            {"data": "no-sub", "type": "access"},
            settings.jwt_secret_key,
            algorithm=settings.jwt_algorithm,
        )
        with pytest.raises(HTTPException) as exc_info:
            decode_token(token)
        assert exc_info.value.status_code == 401


# ---------------------------------------------------------------------------
# RBAC
# ---------------------------------------------------------------------------

class TestRBAC:
    def test_role_hierarchy_order(self):
        assert ROLE_HIERARCHY[Role.ANALYST] < ROLE_HIERARCHY[Role.REVIEWER]
        assert ROLE_HIERARCHY[Role.REVIEWER] < ROLE_HIERARCHY[Role.ADMIN]
        assert ROLE_HIERARCHY[Role.ADMIN] < ROLE_HIERARCHY[Role.SUPERADMIN]

    def test_has_role_same_level(self):
        assert has_role(Role.ADMIN, Role.ADMIN) is True

    def test_has_role_higher(self):
        assert has_role(Role.SUPERADMIN, Role.ANALYST) is True

    def test_has_role_insufficient(self):
        assert has_role(Role.ANALYST, Role.ADMIN) is False

    def test_all_roles_in_hierarchy(self):
        for role in Role:
            assert role in ROLE_HIERARCHY
