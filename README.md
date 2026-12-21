# ResearchHub

[![CI](https://github.com/RouaSmida/researchhub/actions/workflows/ci.yml/badge.svg)](https://github.com/RouaSmida/researchhub/actions/workflows/ci.yml)

**Most recommenders tell you what to read. ResearchHub also tells you why, and what you're missing.**

ResearchHub recommends research papers and shows the evidence behind each one. You choose the balance between
papers close to your interests and papers outside them. It is built on CiteULike-a, a public dataset of 5,551
researchers and 16,980 papers, for the IT430 Machine Learning course at Tunis Business School.

![The feed: each recommended paper has numbered footnotes that explain it, and a bar that shows how much each method added to its score](docs/screenshots/theme_feed.png)

## Features

- **Five recommendation methods:** TF-IDF, SPECTER2 (a transformer trained on scientific papers), item-KNN, ALS matrix factorization, and a hybrid of the four.
- **Reasons for every paper:** shared keywords, similar papers in your library, researchers who saved the same papers. A bar shows how much each method added to the score.
- **Control over the feed:** Interest, Diversity and Discovery modes, an Explore slider, and topics you can boost or mute.
- **Bubble Meter:** how narrow or varied your reading is, compared with the researchers of the dataset.
- **XAI Lab:** the methods side by side for one researcher, with their overlap and their measured quality.
- **A start without history:** new users choose topics or describe their work, and get recommendations at once.
- **Portal:** accounts, paper search with filters, a personal library, votes and tags.

Still to come: publication years, authors and trends (from OpenAlex), an Insights page and a research assistant.

### Offline results

Validation split, NDCG@10 (higher is better). *Known papers* have been saved by other researchers; *new papers* have not,
so methods that learn from saves cannot rank them. All metrics are in [reports/metrics_val.csv](reports/metrics_val.csv).

| Method | Known papers | New papers |
| --- | --- | --- |
| Most popular | 0.008 | – |
| SPECTER2 | 0.059 | 0.290 |
| TF-IDF | 0.078 | 0.350 |
| item-KNN | 0.107 | – |
| ALS | 0.151 | – |
| **Hybrid** | **0.161** | **0.370** |

The two columns cannot be compared with each other: the new-paper test ranks 849 papers instead of the whole catalogue.

## Architecture

![Architecture: the browser talks to nginx, which forwards API calls to FastAPI; the API uses the in-memory engine and PostgreSQL; an offline pipeline builds the models](docs/figures/architecture.svg)

Everything slow (training, encoding text) runs once, offline. The API only scores saved vectors. Both use the same `engine/`
code, so the model that is evaluated is the model that is served.

## Quick start with Docker

**You need** Docker, and the contents of `data/` and `artifacts/`. These two folders are too big for git: copy them from a machine
that has them, or [build them](#reproduce-the-ml-pipeline).

1. Create the settings file, then fill in `POSTGRES_PASSWORD`, `JWT_SECRET`, `DEMO_PASSWORD` and `ADMIN_PASSWORD`:

   ```bash
   cp .env.example .env
   python3 -c "import secrets; print(secrets.token_urlsafe(48))"    # makes a random value
   ```

2. Start everything. The database tables are created automatically.

   ```bash
   docker compose up --build
   ```

3. The first time only, load the dataset from a second terminal (about 20 seconds):

   ```bash
   docker compose exec api python pipeline/seed_db.py
   ```

4. Open **http://localhost:8080** and log in as `demo503@researchhub.local` with your `DEMO_PASSWORD`. Every researcher of the dataset
   has such an account, from `demo0` to `demo5550`.

| Service | Address | Change the port in `.env` |
| --- | --- | --- |
| Web app | http://localhost:8080 | `WEB_PORT` |
| API documentation (Swagger) | http://localhost:8001/docs | `API_PORT` |
| PostgreSQL | localhost:5433 | `POSTGRES_PORT` |

`docker compose down` stops everything and keeps the data. Adding `-v` also **deletes the database**, including accounts and saved papers.

## Developer setup

You need [uv](https://docs.astral.sh/uv/), Node.js 22.22 or newer, and Docker for the database. On Windows, work inside WSL2.

**1. Python packages**

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements/backend.lock.txt -r requirements/dev.txt
```

**2. Database.** In `.env`, also fill in `DATABASE_URL` and `TEST_DATABASE_URL` with your password and port.

```bash
docker compose up -d db
.venv/bin/alembic -c backend/alembic.ini upgrade head
.venv/bin/python pipeline/seed_db.py
```

**3. Backend**, on port 8001. If the Docker version is running, stop its API first: `docker compose stop api web`.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/uvicorn backend.app.main:app --port 8001 --reload --reload-dir backend --reload-dir engine
```

**4. Frontend**, in a second terminal: http://localhost:5173

```bash
cd frontend
npm ci
npm run dev
```

**5. Checks.** The [CI](.github/workflows/ci.yml) runs these on every push, except the tests marked `needs_artifacts`, which need the dataset and the models.

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest                              # everything
.venv/bin/python -m pytest -m "not needs_artifacts"     # what the CI runs
cd frontend && npm run lint && npm test && npm run build
```

More detail: [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md).

## Reproduce the ML pipeline

Install the pipeline packages (CPU version of PyTorch). The `-c` option keeps the versions shared with the API identical, because
the API must read the models with the version of scikit-learn that saved them.

```bash
uv pip install --torch-backend cpu -r requirements/pipeline.txt -c requirements/backend.lock.txt
git clone https://github.com/js05212/citeulike-a data/raw/citeulike-a
```

Then run the steps in this order, from the repository root:

| Step | Command | Result |
| --- | --- | --- |
| 1. Load | `.venv/bin/python pipeline/load_raw.py` | Clean tables in `data/processed/` |
| 2. Split | `.venv/bin/python pipeline/split.py` | Train, validation, test and cold-start sets in `data/splits/` |
| 3. Enrich (optional) | `.venv/bin/python pipeline/enrich_openalex.py`, then again with `--finalize` | Years, authors and venues in `data/enriched/` |
| 4. Embeddings | `.venv/bin/python pipeline/build_embeddings.py` | SPECTER2 vectors and the FAISS index |
| 5. Topics | `.venv/bin/python pipeline/build_topics.py` | 60 topics in 12 groups |
| 6. Evaluate | `.venv/bin/python pipeline/evaluate.py` | Fitted models in `artifacts/`, metrics in `reports/` |

- **Step 3** needs a free [OpenAlex](https://openalex.org) API key in `.env`. Its free daily budget is limited, so a full run may need more than one day; the script continues where it stopped. The app works without this step.
- **Step 4** is the longest on a CPU. Try `--benchmark 200` first to estimate the time. It also continues after an interruption.
- **Same result every time:** the splits use seed 42, and a test checks that running the split again gives identical files. The test split is kept for one final evaluation.
- **For the report only:** `pipeline/flag_duplicates.py` lists possible duplicate papers, and `pipeline/build_bubble.py` computes the Bubble Meter of all researchers.

The notebooks [01_eda](notebooks/01_eda.ipynb) and [02_model_comparison](notebooks/02_model_comparison.ipynb) show the data and the results.

## Project structure

```
engine/          recommendation methods, hybrid, re-ranking, explanations, metrics (no web code)
pipeline/        offline scripts: load, split, enrich, encode, evaluate, seed the database
backend/         FastAPI app, database models and migrations, Dockerfile
frontend/        React app, nginx settings, Dockerfile
tests/           engine tests; tests/backend/ for the API
notebooks/       data exploration and model comparison
reports/         measured results
requirements/    Python packages for each part, and the locked versions
docs/            project plan, figures, screenshots
data/, artifacts/   dataset and fitted models (not in git)
docker-compose.yml  db, api and web
```

## Credits

**Data**
- [CiteULike-a](https://github.com/js05212/citeulike-a): H. Wang, B. Chen and W.-J. Li, *Collaborative Topic Regression with Social Regularization for Tag Recommendation*, IJCAI 2013. It extends the dataset of C. Wang and D. M. Blei (KDD 2011).
- [OpenAlex](https://openalex.org): open metadata about research papers.

**Models and methods**
- [SPECTER2](https://huggingface.co/allenai/specter2) (Allen Institute for AI), run with [Adapters](https://adapterhub.ml) and [PyTorch](https://pytorch.org).
- [implicit](https://github.com/benfred/implicit) for ALS, [scikit-learn](https://scikit-learn.org) for TF-IDF and k-means, [FAISS](https://github.com/facebookresearch/faiss) for similarity search, and [NumPy](https://numpy.org), [SciPy](https://scipy.org) and [pandas](https://pandas.pydata.org).

**Application**
- [FastAPI](https://fastapi.tiangolo.com), [SQLAlchemy](https://www.sqlalchemy.org), [Alembic](https://alembic.sqlalchemy.org), [PostgreSQL](https://www.postgresql.org).
- [React](https://react.dev), [Vite](https://vite.dev), [Tailwind CSS](https://tailwindcss.com), [shadcn/ui](https://ui.shadcn.com), [TanStack Query](https://tanstack.com/query), [Framer Motion](https://motion.dev), and the [EB Garamond](https://fonts.google.com/specimen/EB+Garamond) and [Inter](https://rsms.me/inter/) fonts.

## License

The code is under the [MIT License](LICENSE). The dataset, the models and the libraries keep their own licenses.
