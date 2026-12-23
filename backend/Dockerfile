# ResearchHub API image. Build context: the repository root (the API imports engine/).
#   docker compose build api
# Models and data are NOT in the image: docker-compose.yml mounts them read-only.

# --- Stage 1: install the locked Python packages into a virtual environment -------------------
FROM python:3.11-slim AS packages
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
# Recommendations only score saved vectors; torch is there for the Assistant's query encoder, which
# loads lazily on the first /chat question. UV_TORCH_BACKEND=cpu makes uv take the CPU-only build (no CUDA).
# Its weights are not in the image: they are read offline from artifacts/hf (pipeline/fetch_assistant_models.py).
ENV UV_TORCH_BACKEND=cpu UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN uv venv /opt/venv
COPY requirements/backend.lock.txt /tmp/backend.lock.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python -r /tmp/backend.lock.txt

# --- Stage 2: the image that runs, without uv and its cache -----------------------------------
FROM python:3.11-slim
# libgomp1 (OpenMP) is the one system library missing from the slim image: implicit (ALS) needs it.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --no-create-home researchhub
COPY --from=packages /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY engine/ engine/
COPY pipeline/seed_db.py pipeline/seed_db.py
COPY backend/ backend/
USER researchhub
EXPOSE 8000
# start-period: migrations and loading the engine come before the first answer.
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"]
CMD ["sh", "backend/start.sh"]
