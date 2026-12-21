"""Locust load test of the ResearchHub API: mixed, realistic traffic from logged-in demo researchers.

Traffic mix (task weights): recommendations 60%, paper detail 25%, search 15%.
- recommendations: the feed, mostly interest mode, sometimes diversity or discovery, k = 10.
- paper detail   : a random paper page (GET /papers/{id}).
- search         : one of a few common research queries (full-text search in PostgreSQL).
Each simulated user is one demo researcher (a CiteULike-a user with a library) and waits 0.5-1.5 s
between requests ("think time"), so 100 users send roughly 100 requests/second at most.

Tokens are signed locally with the API's secret (backend/app/core/security.py) instead of 100+
deliberately slow bcrypt logins, which would measure the password hash rather than the API.

The API must run with RATE_LIMIT_ENABLED=false for this test only (60 requests/minute per user would
otherwise turn most requests into 429). Run it through pipeline/benchmark.py, or by hand:
    RATE_LIMIT_ENABLED=false uvicorn backend.app.main:app --port 8011 --workers 4
    locust -f loadtest/locustfile.py --host http://localhost:8011 --headless -u 50 -r 10 -t 60s
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from locust import HttpUser, between, task

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `backend` importable

from backend.app.core.security import create_token  # noqa: E402
from backend.app.db.models import User  # noqa: E402

API = "/api/v1"
N_DEMO_USERS = 5_551
N_PAPERS = 16_980
MODES = ["interest"] * 6 + ["diversity"] * 2 + ["discovery"] * 2      # the default feed dominates
QUERIES = ["neural network", "gene expression", "social network analysis", "protein structure prediction",
           "machine learning", "evolution", "clustering", "bayesian inference", "phylogenetic tree",
           "information retrieval", "microarray", "collaborative filtering", "climate change", "cancer"]


class Researcher(HttpUser):
    """One logged-in demo researcher browsing the portal."""

    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        user_id = random.randrange(N_DEMO_USERS)
        token = create_token(User(id=user_id, role="researcher"), "access")
        self.client.headers.update({"Authorization": f"Bearer {token}"})

    @task(60)
    def recommendations(self) -> None:
        mode = random.choice(MODES)
        self.client.get(f"{API}/recommendations?mode={mode}&k=10", name=f"/recommendations [{mode}]")

    @task(25)
    def paper_detail(self) -> None:
        self.client.get(f"{API}/papers/{random.randrange(N_PAPERS)}", name="/papers/{id}")

    @task(15)
    def search(self) -> None:
        self.client.get(f"{API}/papers/search", params={"q": random.choice(QUERIES), "limit": 20}, name="/papers/search")
