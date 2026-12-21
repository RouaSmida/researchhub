# ResearchHub: project brief for Claude Code

Individual ML course project (IT430, Tunis Business School; individual work confirmed by the professor). Research paper recommender on CiteULike-a.
Full plan: docs/PLAN.md. Follow it; ask before deviating.

## Hard rules
- NEVER run git commit, git push, or any command that changes git history. I commit myself.
- Work only inside this repository. Never delete files in data/raw/.
- Build only the stage I ask for in the current prompt. Do not start the next stage.
- Python 3.11 in .venv, managed with uv inside WSL2 Ubuntu (`uv venv --python 3.11 .venv`, `uv pip install -r requirements/<part>.txt`); record every new package in the right requirements file.
- No secrets in code: read them from .env (git-ignored) and keep .env.example updated with empty values.
  .env holds OPENALEX_API_KEY and OPENALEX_EMAIL. Never print the key.

## How to work with me
- Before coding, give a 3-5 line plan of what you will create or change.
- After coding, run what you built (script, test, or server) and show me the output.
- End every stage with: files created/changed, how to run it, and 3 "why" points I can use to defend the choices in front of my professor.
- Keep code readable: docstrings on modules and main functions, clear names, no clever one-liners.

## Stack
pipeline/ and notebooks/: pandas, scikit-learn, implicit, sentence-transformers (SPECTER2), faiss-cpu
backend/: FastAPI, SQLAlchemy 2, PostgreSQL 16, JWT (python-jose), bcrypt
frontend/: Vite + React + TypeScript + Tailwind + shadcn/ui + TanStack Query + Framer Motion
Runs with docker compose (db, api, web).