"""POST /auth/register, /auth/login, /auth/refresh: accounts and JWT token pairs."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import func, select

from backend.app.api.deps import DbSession
from backend.app.api.schemas import LoginIn, RefreshIn, RegisterIn, TokenOut
from backend.app.core.limiter import SENSITIVE_LIMIT, limiter
from backend.app.core.security import decode_token, hash_password, token_pair, unauthorized, verify_password
from backend.app.db.models import User

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterIn, db: DbSession):
    """Create a researcher account (never admin) and log it in."""
    email = body.email.lower()
    if db.scalar(select(User.id).where(func.lower(User.email) == email)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="email already registered")
    user = User(email=email, password_hash=hash_password(body.password), role="researcher",
                name=body.name, institution=body.institution)
    db.add(user)
    db.commit()
    return token_pair(user)


@router.post("/login", response_model=TokenOut)
@limiter.limit(SENSITIVE_LIMIT)
def login(request: Request, body: LoginIn, db: DbSession):
    """Email + password -> access token (15 min) + refresh token (7 days). Limited to 10/minute."""
    user = db.scalar(select(User).where(func.lower(User.email) == body.email.lower()))
    # Same message whether the email or the password is wrong: no account enumeration.
    if user is None or not verify_password(body.password, user.password_hash):
        raise unauthorized("wrong email or password")
    return token_pair(user)


@router.post("/refresh", response_model=TokenOut)
def refresh(body: RefreshIn, db: DbSession):
    """A valid refresh token -> a new token pair."""
    user = db.get(User, decode_token(body.refresh_token, "refresh"))
    if user is None:
        raise unauthorized("user no longer exists")
    return token_pair(user)
