"""Per-endpoint latency: logged for every request and returned in the X-Response-Time header.

The route template (e.g. /api/v1/papers/{paper_id}) is used as the key, so latencies can be
aggregated per endpoint; the last LATENCY_WINDOW timings per endpoint are kept for /metrics/live.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

LATENCY_WINDOW = 1000
logger = logging.getLogger("researchhub.latency")
recent_latencies: dict[str, deque] = defaultdict(lambda: deque(maxlen=LATENCY_WINDOW))


def route_template(request: Request) -> str:
    """/api/v1/papers/{paper_id} rather than /api/v1/papers/42 (one key per endpoint).

    The matched route only knows its path inside its router (/papers/{paper_id}), so the router
    prefix is recovered from the concrete URL path.
    """
    path = request.url.path
    route = request.scope.get("route")
    if route is None:
        return path                      # 404s and other unmatched paths
    params = {name: str(value) for name, value in request.scope.get("path_params", {}).items()}
    concrete = route.path.format(**params)
    return path[: len(path) - len(concrete)] + route.path if path.endswith(concrete) else route.path


class LatencyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        milliseconds = (time.perf_counter() - started) * 1000
        endpoint = f"{request.method} {route_template(request)}"
        recent_latencies[endpoint].append(milliseconds)
        response.headers["X-Response-Time"] = f"{milliseconds:.1f}ms"
        logger.info("%s -> %d in %.1f ms", endpoint, response.status_code, milliseconds)
        return response
