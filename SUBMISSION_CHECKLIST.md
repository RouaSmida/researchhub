# Submission checklist

This file maps every deliverable and every assessment criterion of [docs/assignment.pdf](docs/assignment.pdf) to where it is in the submission.

- **Pages** are the page numbers printed in [docs/report/ResearchHub_Report.pdf](docs/report/ResearchHub_Report.pdf). The PDF viewer shows them 3 higher, because of the cover, abstract and contents.
- **Report layout:** two columns, A4, 11 pt. `make report` measures the length from the PDF:
  - body (§1–§12): pages 1–15, i.e. 15 pages (limit 15);
  - references: pages 15–16;
  - appendices A–C: pages 17–19, i.e. 3 pages.
- **Figures:** 12 in the body, drawn for print by `make report-figures` and `npm run report:screenshots`; `make report` checks that no text in any figure prints below 7 pt.

## Before submitting

- [x] Drive folder linked in the report (Appendix A, p. 17) and in [README.md](README.md) (*Data and models*): https://drive.google.com/drive/folders/1bwNkHnQgcj-W2iAzXcVHCR0A95QeQsR6?usp=drive_link
- [x] `dist/researchhub_data_artifacts.zip` and the demo video `ResearchHub_Demo_RouaSmida.mp4` (9:46) uploaded to that Drive folder (rebuild the zip with `bash scripts/package_submission.sh`).
- [ ] Record the 4 demo parts ([docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md)). Run `make demo-reset` before each recording.
- [ ] Commit, and check that CI passes on GitHub.

## Deliverables (assignment §8)

| Deliverable | Where |
|---|---|
| **1. Project report** | [docs/report/ResearchHub_Report.pdf](docs/report/ResearchHub_Report.pdf). LaTeX source in [docs/report/latex/](docs/report/latex/); build with `make report`. |
| Introduction and problem definition | §1, p. 1 |
| Dataset description and EDA | §3, pp. 2–3 (Tables 2–4, Figures 1–3) |
| Preprocessing and feature engineering | §4, pp. 3–4 (Tables 5–6) |
| Recommendation algorithms and implementation | §5, p. 5 (complexity: Table 7) |
| Experimental protocol and metrics | §6, p. 5 |
| Results and comparative analysis | §7, pp. 6–9 (Tables 8–12, Figures 4–7; details in Appendix C, pp. 17–19) |
| Explainability and advanced strategies | §8, pp. 8–11 (Table 13, Figures 8, 9 and 11); §9, pp. 10–13 (Tables 14–17) |
| Limitations and potential improvements | §11, pp. 13–14 (*Limitations of the implemented system* vs *Future work (not implemented)*) |
| **2. Source code** | [github.com/RouaSmida/researchhub](https://github.com/RouaSmida/researchhub) |
| Data preprocessing scripts | [pipeline/load_raw.py](pipeline/load_raw.py), [pipeline/split.py](pipeline/split.py), [pipeline/enrich_openalex.py](pipeline/enrich_openalex.py), [pipeline/flag_duplicates.py](pipeline/flag_duplicates.py), [pipeline/build_embeddings.py](pipeline/build_embeddings.py) |
| ML model implementation | [engine/content_tfidf.py](engine/content_tfidf.py), [engine/content_semantic.py](engine/content_semantic.py), [engine/cf_itemknn.py](engine/cf_itemknn.py), [engine/cf_als.py](engine/cf_als.py), [engine/baselines.py](engine/baselines.py) |
| Recommendation engine | [engine/hybrid.py](engine/hybrid.py), [engine/reranker.py](engine/reranker.py), [engine/explainer.py](engine/explainer.py), [engine/profile.py](engine/profile.py); served by [backend/app/services/engine.py](backend/app/services/engine.py) |
| Evaluation scripts | [pipeline/evaluate.py](pipeline/evaluate.py) (with `--test`, locked by `reports/TEST_LOCK`), [pipeline/eval_profiles_coldstart.py](pipeline/eval_profiles_coldstart.py), [pipeline/evaluate_openalex.py](pipeline/evaluate_openalex.py), [pipeline/explain_example.py](pipeline/explain_example.py), [pipeline/benchmark.py](pipeline/benchmark.py), [engine/metrics.py](engine/metrics.py), [engine/stats.py](engine/stats.py); results in [reports/](reports/), notebooks in [notebooks/](notebooks/) |
| Application source code | [backend/](backend/) (FastAPI), [frontend/](frontend/) (React), [docker-compose.yml](docker-compose.yml) |
| Reproducibility | [README.md](README.md) (*Run the app*, *Reproduce the ML pipeline*, *Data and models*); report Appendix A, p. 17; data and models: `dist/researchhub_data_artifacts.zip` (146 MB) → Drive |
| **3. Functional demonstration** | [docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md): 4 parts, 10 minutes. Personas: `make demo-reset` ([pipeline/seed_demo.py](pipeline/seed_demo.py)). Rehearsal: `npm run demo:tour` ([frontend/e2e/demo_tour.mjs](frontend/e2e/demo_tour.mjs), 45 checks) |
| Different researcher profiles | Amira (established, 22 papers), Youssef (3 saves), Salma (cold start, 3 topics) |
| How interests are identified | Script Part 1 (steps 1.3–1.7): keywords, OpenAlex topics, SPECTER2 interest groups, Bubble Meter, boost and mute |
| How recommendations are generated | Script Part 2 (steps 2.1–2.3): method and mode selectors |
| How the approaches compare | Script Part 3 (steps 3.1–3.4): XAI Lab and the test table with CIs |
| How the system explains | Script Part 2 (steps 2.4–2.7): footnotes, contribution bar, highlighted keywords, margin notes, rating |
| At least two advanced strategies | Script Part 3 (3.5 Diversity with Explore, 3.6 Discovery, 3.7 Trend) and Part 4 (4.5–4.7 cold start and onboarding) |
| **4. Presentation** | Slide screenshots in [docs/slides_assets/](docs/slides_assets/) (9 images, 1600 × 1000; shot list in the demo script). The slides themselves are made separately. |

## Assessment criteria (assignment §9)

| Criterion (weight) | Where in the report | Where in the code and app |
|---|---|---|
| **Dataset exploration and preprocessing (10%)** | §3 pp. 2–3: files, size and sparsity, distribution over users, popularity, topics and keywords, missing values and duplicates. §4 pp. 3–4: cleaning, decisions on data issues (Table 5), OpenAlex enrichment, split protocol | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), [pipeline/load_raw.py](pipeline/load_raw.py), [pipeline/split.py](pipeline/split.py), [pipeline/flag_duplicates.py](pipeline/flag_duplicates.py), [tests/test_load_raw.py](tests/test_load_raw.py), [tests/test_split.py](tests/test_split.py); Insights → *Dataset overview* |
| **Implementation of recommendation algorithms (20%)** | §5 p. 5: baselines, content-based (TF-IDF; SPECTER2 multi-interest), collaborative (item-KNN; ALS), hybrid (two-stage), complexity (Table 7) | [engine/](engine/); previously saved papers are never recommended: [tests/test_never_recommend_library.py](tests/test_never_recommend_library.py), [tests/backend/test_never_recommend_library_api.py](tests/backend/test_never_recommend_library_api.py) |
| **Experimental design and model evaluation (20%)** | §6 p. 5: per-user holdout, tuning on validation only, one locked test run, P/R/NDCG/MAP@K and MRR at K = 10, coverage, ILD, novelty, serendipity, bootstrap CIs, Wilcoxon + Holm. §7 pp. 6–9: Tables 8–12, significance (Table 9), cold-start papers (Table 10), response time, throughput, memory, scalability (Figure 7). Appendix C pp. 17–19 | [pipeline/evaluate.py](pipeline/evaluate.py), [pipeline/benchmark.py](pipeline/benchmark.py), [reports/metrics_test.json](reports/metrics_test.json), [reports/performance.json](reports/performance.json), [notebooks/02_model_comparison.ipynb](notebooks/02_model_comparison.ipynb), [notebooks/04_final_results.ipynb](notebooks/04_final_results.ipynb), [tests/test_metrics.py](tests/test_metrics.py), [tests/test_stats.py](tests/test_stats.py) |
| **Explainability and advanced strategies (15%)** | §8 pp. 8–11: four-step workflow, 8 rules with firing rates (Table 13), truthfulness, example, XAI Lab. §9 pp. 10–13: interest, diversity, discovery, trend and cold start (Table 14); new-user cold start (Table 15); trends and backtest (Tables 16–17), stated as weak; Bubble Meter | [engine/explainer.py](engine/explainer.py), [engine/reranker.py](engine/reranker.py), [engine/trends.py](engine/trends.py), [tests/test_explainer.py](tests/test_explainer.py), [tests/test_reranker.py](tests/test_reranker.py); app: feed footnotes, paper page margin notes, XAI Lab, Discovery and Trend modes, onboarding |
| **System architecture and functional implementation (15%)** | §10 pp. 13–15: architecture (Figure 10), Research Map (Figure 12), data layer, security, frontend, living dataset, deployment and quality | [backend/app/](backend/app/), [frontend/src/](frontend/src/), [docker-compose.yml](docker-compose.yml), [.github/workflows/ci.yml](.github/workflows/ci.yml). Functional requirements §3.1–3.3: register and login, profile with editable interests, search with filters (title, author, keyword, topic, year), paper page, library |
| **Technical report and documentation (10%)** | The whole report: 15-page body with 12 print-ready figures, references pp. 15–16 (datasets, algorithms, papers, libraries, all cited in the text), appendices A (reproducibility), B (AI-assistance statement), C (detailed tables) | [README.md](README.md), [backend/README.md](backend/README.md), [frontend/README.md](frontend/README.md), docstrings, [docs/PLAN.md](docs/PLAN.md) |
| **Final presentation and demonstration (10%)** | — | [docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md), [docs/slides_assets/](docs/slides_assets/), `make demo-reset`, `npm run demo:tour` |

## General instructions (assignment §10)

| Instruction | Where |
|---|---|
| At least three approaches compared (content-based, collaborative, hybrid) | Five methods plus two baselines: §5, §7 (Table 8, p. 7) |
| Advanced strategies extend the core engine | §9, p. 10: "All five strategies are re-ranking modes on top of the hybrid; none replaces the core engine." |
| Every result comes from an actual experiment | Every number traces to [reports/](reports/) (written by the pipeline scripts). The test run is locked by `reports/TEST_LOCK`. |
| Implemented vs future work | §11, pp. 13–14; README *Features* and *Future work* |
| All external resources cited | References, pp. 15–16, cited in §2, §4–§6 and §10; README *Credits* |
| AI assistance declared | Report Appendix B, p. 17 |
| Readable, modular and reproducible code | Modules `engine/`, `pipeline/`, `backend/`, `frontend/`; CI runs lint, tests and build; README and Appendix A |
