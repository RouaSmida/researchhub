"""Passwords (bcrypt) and tokens (JWT, HS256), plus the auth dependencies used by every route.

- Access token: 15 minutes, sent as "Authorization: Bearer <token>" on every call.
- Refresh token: 7 days, only accepted by POST /auth/refresh to get a new pair.
Each token carries its type ("access" / "refresh"), so a refresh token cannot be used as an
access token. Roles: "researcher" (default) and "admin" (require_role("admin")).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import User
from backend.app.db.session import get_db

BCRYPT_ROUNDS = 12
BCRYPT_MAX_BYTES = 72   # bcrypt only reads 72 bytes; bcrypt >= 5 raises above that instead of truncating
bearer_scheme = HTTPBearer(auto_error=False, description="Access token from POST /api/v1/auth/login")


# ------------------------------------------------------------------ passwords
def hash_password(password: str) -> str:
    """bcrypt with a per-password random salt (12 rounds, ~0.2 s: slow on purpose)."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    encoded = password.encode("utf-8")
    if len(encoded) > BCRYPT_MAX_BYTES:   # could never have been registered
        return False
    return bcrypt.checkpw(encoded, password_hash.encode("ascii"))


# --------------------------------------------------------------------- tokens
def create_token(user: User, token_type: str) -> str:
    settings = get_settings()
    lifetime = (timedelta(minutes=settings.access_token_minutes) if token_type == "access"
                else timedelta(days=settings.refresh_token_days))
    now = datetime.now(timezone.utc)
    claims = {"sub": str(user.id), "role": user.role, "type": token_type, "iat": now, "exp": now + lifetime}
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)


def token_pair(user: User) -> dict:
    settings = get_settings()
    return {"access_token": create_token(user, "access"), "refresh_token": create_token(user, "refresh"),
            "token_type": "bearer", "expires_in": settings.access_token_minutes * 60}


def decode_token(token: str, expected_type: str) -> int:
    """Return the user id of a valid token of the expected type, else raise 401."""
    settings = get_settings()
    try:
        claims = jwt.decode(token, settings.jwt_secret.get_secret_value(), algorithms=[settings.jwt_algorithm],
                            options={"require": ["exp", "sub", "type"]})
    except jwt.ExpiredSignatureError:
        raise unauthorized("token expired")
    except jwt.InvalidTokenError:
        raise unauthorized("invalid token")
    if claims["type"] != expected_type:
        raise unauthorized(f"expected a {expected_type} token")
    return int(claims["sub"])


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


# --------------------------------------------------------------- dependencies
def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """The user behind the access token; 401 if the token is missing, invalid or expired."""
    if credentials is None:
        raise unauthorized("not authenticated")
    user = db.get(User, decode_token(credentials.credentials, "access"))
    if user is None:
        raise unauthorized("user no longer exists")
    return user


def require_role(role: str):
    """Dependency factory: 403 unless the current user has `role`."""

    def checker(user: Annotated[User, Depends(get_current_user)]) -> User:
        if user.role != role:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail=f"requires role {role!r}")
        return user

    return checker


CurrentUser = Annotated[User, Depends(get_current_user)]
AdminUser = Annotated[User, Depends(require_role("admin"))]
