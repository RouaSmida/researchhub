# ResearchHub API (backend)

FastAPI + PostgreSQL 16. The recommendation engine (`engine/`) is loaded once at startup and kept
in memory. All commands run from the **repository root**, inside WSL, with the project `.venv`.

This page is for development. To run the whole app in Docker, see the [main README](../README.md#quick-start-with-docker).

## 1. Install

```bash
uv pip install -r requirements/backend.lock.txt -r requirements/dev.txt
```

`backend.lock.txt` holds the exact versions of `backend.txt`; the Docker image and the CI install the same ones.

`.env` must contain the keys listed in `.env.example`: database, JWT and demo/admin accounts.
Generate secrets with `python -c "import secrets; print(secrets.token_urlsafe(64))"`.

## 2. Start the database

```bash
docker compose up -d db          # postgres:16, named volume pgdata, healthcheck
docker compose ps                # wait for "(healthy)"
```

- The database uses port 5433 on your machine. To change it, set `POSTGRES_PORT` in `.env` and use the same port in `DATABASE_URL` and `TEST_DATABASE_URL`.
- The first start also creates the `researchhub_test` database for the tests (`backend/db-init/`).
- If `docker` is not found inside WSL, turn on Docker Desktop → Settings → Resources → WSL integration, or call `docker.exe` instead.

## 3. Migrate and seed

```bash
.venv/bin/alembic -c backend/alembic.ini upgrade head     # 13 tables; rerun after pulling new migrations
.venv/bin/python pipeline/seed_db.py                      # ~15 s, safe to rerun
```

The seed loads:
- 16,980 papers;
- 5,551 demo accounts, `demo{user_id}@researchhub.local`, all with the password `DEMO_PASSWORD`;
- the admin account (`ADMIN_EMAIL` / `ADMIN_PASSWORD`);
- 204,986 frozen interactions with their split;
- the 12 + 60 topic taxonomy;
- 46,391 CiteULike-a tags and their 239,253 links to papers (display and search only).

The engine artifacts must exist first. They come from `pipeline/evaluate.py` and `pipeline/build_topics.py`.

## 4. Run

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/uvicorn backend.app.main:app --port 8001 --reload --reload-dir backend --reload-dir engine
```

- The frontend expects the API on port 8001. If the Docker version is running, stop its API first: `docker compose stop api web`.
- Swagger is at http://localhost:8001/docs. Call `POST /api/v1/auth/login`, click **Authorize**, then paste the `access_token`.
- Health check: `curl localhost:8001/api/v1/health`.

Every response carries an `X-Response-Time` header. Per-endpoint p50/p95 latency is visible to admins in `GET /api/v1/metrics/live`.

## 5. Test

```bash
.venv/bin/python -m pytest -q tests/backend      # needs the db container
.venv/bin/python -m pytest -q                    # everything (backend tests skip if the db is down)
.venv/bin/python -m pytest -q -m "not needs_artifacts"   # what the CI runs: no dataset, no models
```

The tests use `TEST_DATABASE_URL`, never the development database. Before running, they migrate it, seed it, and empty the portal tables.

To run everything in about two minutes, prepare the test database once, then run the independent parts in parallel:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
T=".venv/bin/python -m pytest -q"; API_SAFETY=tests/backend/test_never_recommend_library_api.py
$T tests --ignore=tests/backend --ignore=tests/test_never_recommend_library.py &
$T tests/backend --ignore=$API_SAFETY &
for s in 0 1 2 3; do $T tests/test_never_recommend_library.py -k shard$s & done; wait
for s in 0 1 2 3; do TEST_DATABASE_READY=1 $T $API_SAFETY -k shard$s & done; wait
```

## Layout

```
backend/app/
  main.py            app, middleware, engine lifespan, routers under /api/v1
  core/              config (.env), security (bcrypt, JWT, roles), limiter (slowapi), latency middleware
  db/                SQLAlchemy models, session, Alembic migrations
  services/          EngineService (artifacts loaded once), the user's library and preferences
  api/               auth, users (me, interests, library), papers, recommendations (+ explanations,
                     xai/compare, xai/papers), living (feedback, ratings, tags), taxonomy (+ trends), metrics, system
```
