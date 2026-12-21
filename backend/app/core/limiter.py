"""Rate limits (slowapi): 60 requests/minute by default, 10/minute on /auth/login and /chat.

The key is the user id inside the bearer token when there is one (per-user limits), else the
client IP (login, register). The token is only read for the key here, not trusted for access.
"""

from __future__ import annotations

import jwt
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.requests import Request

from backend.app.core.config import get_settings


def user_or_ip(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        try:
            claims = jwt.decode(header[7:], options={"verify_signature": False})
            return f"user:{claims.get('sub')}"
        except jwt.InvalidTokenError:
            pass
    return f"ip:{get_remote_address(request)}"


settings = get_settings()
limiter = Limiter(key_func=user_or_ip, default_limits=[settings.rate_limit_default],
                  enabled=settings.rate_limit_enabled, headers_enabled=False)
SENSITIVE_LIMIT = settings.rate_limit_sensitive


def enforce_rate_limit(request: Request) -> None:
    """App-wide dependency: the default per-user limit on every route.

    slowapi's SlowAPIMiddleware finds the endpoint by scanning app.routes before routing, which no
    longer works with FastAPI >= 0.16x (included routers are wrapped). A dependency runs after
    routing, when scope["endpoint"] is known, and performs the same check the middleware would:
    routes with their own @limiter.limit use that limit, @limiter.exempt routes are skipped, and
    the decorator does not count the request twice. Exceeding a limit raises RateLimitExceeded (429).
    """
    if limiter.enabled:
        limiter._check_request_limit(request, request.scope.get("endpoint"), True)
