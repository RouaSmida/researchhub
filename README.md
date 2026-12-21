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

Final test set, NDCG@10 with its 95% confidence interval (higher is better), measured once after every choice was
frozen on the validation split. *Known papers* have been saved by other researchers; *new papers* have not, so
methods that learn from saves cannot rank them.

| Method | Known papers | New papers |
| --- | --- | --- |
| Most popular | 0.013 [0.012, 0.015] | – |
| SPECTER2 | 0.082 [0.078, 0.086] | 0.298 [0.288, 0.308] |
| TF-IDF | 0.112 [0.107, 0.116] | 0.355 [0.344, 0.365] |
| item-KNN | 0.187 [0.180, 0.194] | – |
| ALS | 0.244 [0.237, 0.252] | – |
| **Hybrid** | **0.263 [0.255, 0.271]** | **0.383 [0.372, 0.394]** |

The hybrid beats every single method on the same users, and the difference is statistically significant (Wilcoxon and
paired bootstrap, Holm-corrected): +0.019 NDCG@10 [+0.016, +0.021] over ALS. The two columns cannot be compared with each
other: the new-paper test ranks 849 papers instead of the whole catalogue. Everything is in
[reports/metrics_test.csv](reports/metrics_test.csv), [reports/performance.json](reports/performance.json) and the
notebook [04_final_results](notebooks/04_final_results.ipynb).

**Speed:** a recommendation takes 46 ms at the median and under 90 ms at p99 over HTTP. With 4 API workers the service
handles about 90 requests per second at 100 simultaneous users (p95 440 ms).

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
| 5. Duplicates | `.venv/bin/python pipeline/flag_duplicates.py` | Duplicate papers; the confirmed ones are never recommended twice |
| 6. Topics | `.venv/bin/python pipeline/build_topics.py` | 60 topics in 12 groups |
| 7. Evaluate | `.venv/bin/python pipeline/evaluate.py` | Models tuned on the validation split in `artifacts/`, metrics in `reports/` |
| 8. Final test | `.venv/bin/python pipeline/evaluate.py --test` | One run on the test split: `reports/metrics_test.*` (locked by `reports/TEST_LOCK`) |
| 9. Performance | `.venv/bin/python pipeline/benchmark.py engine http loadtest memory scalability` | `reports/performance.json` (needs the database, and `requirements/loadtest.txt` for the load test) |

- **Step 3** needs a free [OpenAlex](https://openalex.org) API key in `.env`. Its free daily budget is limited, so a full run may need more than one day; the script continues where it stopped. The app works without this step.
- **Step 4** is the longest on a CPU. Try `--benchmark 200` first to estimate the time. It also continues after an interruption.
- **Step 4 after a text fix:** `--changed-only` encodes only the papers whose text changed.
- **Same result every time:** the splits use seed 42, and a test checks that running the split again gives identical files.
- **Step 8 runs once.** It refits the models on train + validation and scores the test split. A second run is refused unless you add `--force`, so the test set cannot become a second validation set. `--rehearsal` runs the same code on the validation split.
- **For the report only:** `pipeline/build_bubble.py` computes the Bubble Meter of all researchers.

The notebooks [01_eda](notebooks/01_eda.ipynb), [02_model_comparison](notebooks/02_model_comparison.ipynb) and [04_final_results](notebooks/04_final_results.ipynb) show the data, the validation results and the final results.

## Project structure

```
engine/          recommendation methods, hybrid, re-ranking, explanations, metrics (no web code)
pipeline/        offline scripts: load, split, enrich, encode, evaluate, seed the database
backend/         FastAPI app, database models and migrations, Dockerfile
frontend/        React app, nginx settings, Dockerfile
tests/           engine tests; tests/backend/ for the API
loadtest/        Locust load test of the API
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
