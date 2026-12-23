# Submission checklist

This file maps every deliverable and every assessment criterion of [docs/assignment.pdf](docs/assignment.pdf) to where it is in the submission.

- **Pages** are the page numbers printed in [docs/report/ResearchHub_Report.pdf](docs/report/ResearchHub_Report.pdf). The PDF viewer shows them 3 higher, because of the cover, abstract and contents.
- **Report layout:** two columns, A4, 11 pt. `make report` measures the length from the PDF:
  - body (§1–§12): pages 1–15, i.e. 15 pages (limit 15);
  - references: pages 15–17;
  - appendices A–C: pages 18–20, i.e. 3 pages.
- **Figures:** 12 in the body, drawn for print by `make report-figures`, `python -m pipeline.agent_figure` and `npm run report:screenshots`; `make report` checks that no text in any figure prints below 7 pt.

## Before submitting

- [x] Drive folder linked in the report (Appendix A, p. 18) and in [README.md](README.md) (*Data and models*): https://drive.google.com/drive/folders/1bwNkHnQgcj-W2iAzXcVHCR0A95QeQsR6?usp=drive_link
- [x] Demo video re-recorded with the Assistant, word attribution and venue badge: `docs/demo/video/demo_full.mp4` and `demo_full_subtitled.mp4`, 9:45 (copied to `Downloads/demo_video/`).
- [ ] Upload the new video as `ResearchHub_Demo_RouaSmida.mp4` (9:45) to the Drive folder, replacing the 9:46 one.
- [ ] Rebuild the data zip (`bash scripts/package_submission.sh`; it now also carries `data/external/`, the CORE and SCImago files that are not in git; 149 MB, without the Hugging Face weights that `pipeline.fetch_assistant_models` downloads) and upload it to the Drive folder.
- [x] Final report and slides PDFs copied to `Downloads/submission/`.
- [ ] Author check of a sample of the Assistant's answers: done for 5 of 15 (R01, R03, R06, R10, R13, 5/5 agree); the 10 explain answers are still checked by the AI assistant only.
- [ ] Commit, and check that CI passes on GitHub.

## Deliverables (assignment §8)

| Deliverable | Where |
|---|---|
| **1. Project report** | [docs/report/ResearchHub_Report.pdf](docs/report/ResearchHub_Report.pdf). LaTeX source in [docs/report/latex/](docs/report/latex/); build with `make report`. |
| Introduction and problem definition | §1, p. 1 |
| Dataset description and EDA | §3, pp. 2–3 (Tables 2–3, Figures 1–3) |
| Preprocessing and feature engineering | §4, pp. 3–4 (Tables 4–5) |
| Recommendation algorithms and implementation | §5, pp. 4–5 (complexity: Table 6) |
| Experimental protocol and metrics | §6, p. 5 |
| Results and comparative analysis | §7, pp. 6–9 (Tables 7–11, Figures 4–7; details in Appendix C, pp. 18–20) |
| Explainability and advanced strategies | §8, pp. 9–11 (Tables 12–13, Figures 8–10 and 12): rules, XAI Lab, word attribution (§8.6), venue quality (§8.7), the Assistant (§8.8); §9, pp. 12–14 (Tables 14–17) |
| Limitations and potential improvements | §11, pp. 14–15 (*Limitations of the implemented system*, *Implemented since the plan*, *Future work (not implemented)*) |
| **2. Source code** | [github.com/RouaSmida/researchhub](https://github.com/RouaSmida/researchhub) |
| Data preprocessing scripts | [pipeline/load_raw.py](pipeline/load_raw.py), [pipeline/split.py](pipeline/split.py), [pipeline/enrich_openalex.py](pipeline/enrich_openalex.py), [pipeline/flag_duplicates.py](pipeline/flag_duplicates.py), [pipeline/build_embeddings.py](pipeline/build_embeddings.py) |
| ML model implementation | [engine/content_tfidf.py](engine/content_tfidf.py), [engine/content_semantic.py](engine/content_semantic.py), [engine/cf_itemknn.py](engine/cf_itemknn.py), [engine/cf_als.py](engine/cf_als.py), [engine/baselines.py](engine/baselines.py) |
| Recommendation engine | [engine/hybrid.py](engine/hybrid.py), [engine/reranker.py](engine/reranker.py), [engine/explainer.py](engine/explainer.py), [engine/profile.py](engine/profile.py); served by [backend/app/services/engine.py](backend/app/services/engine.py). Assistant: [engine/rag.py](engine/rag.py), [engine/agent.py](engine/agent.py), [engine/grounding.py](engine/grounding.py); attribution: [engine/attribution.py](engine/attribution.py); venue ranks: [engine/venues.py](engine/venues.py) |
| Evaluation scripts | [pipeline/evaluate.py](pipeline/evaluate.py) (with `--test`, locked by `reports/TEST_LOCK`), [pipeline/eval_profiles_coldstart.py](pipeline/eval_profiles_coldstart.py), [pipeline/evaluate_openalex.py](pipeline/evaluate_openalex.py), [pipeline/explain_example.py](pipeline/explain_example.py), [pipeline/benchmark.py](pipeline/benchmark.py), [pipeline/eval_assistant.py](pipeline/eval_assistant.py), [pipeline/eval_attribution.py](pipeline/eval_attribution.py), [pipeline/build_venue_ranks.py](pipeline/build_venue_ranks.py), [engine/metrics.py](engine/metrics.py), [engine/stats.py](engine/stats.py); results in [reports/](reports/), notebooks in [notebooks/](notebooks/) |
| Application source code | [backend/](backend/) (FastAPI), [frontend/](frontend/) (React), [docker-compose.yml](docker-compose.yml) |
| Reproducibility | [README.md](README.md) (*Run the app*, *Reproduce the ML pipeline*, *Data and models*); report Appendix A, p. 18; data and models: `dist/researchhub_data_artifacts.zip` → Drive |
| **3. Functional demonstration** | [docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md): title card and 4 parts, 9:45 (recorded by `npm run demo:record`, assembled by `scripts/demo_video.py`). Personas: `make demo-reset` ([pipeline/seed_demo.py](pipeline/seed_demo.py)). Rehearsal: `npm run demo:tour` ([frontend/e2e/demo_tour.mjs](frontend/e2e/demo_tour.mjs), 45 checks) |
| Different researcher profiles | Amira (established, 22 papers), Youssef (3 saves), Salma (cold start, 3 topics) |
| How interests are identified | Part 1, steps 1.3–1.7 and 1.11–1.12: keywords, OpenAlex topics, Bubble Meter, SPECTER2 interest groups, boost and mute |
| How recommendations are generated | Part 1, steps 1.8–1.10: four generators, method selector (Hybrid, ALS) |
| How the system explains | Part 2, steps 2.2–2.11: footnotes, contribution bar, margin notes, highlighted keywords, word attribution, venue badge, the Assistant ("why?" and a research question with sources) |
| How the approaches compare | Part 2, steps 2.12–2.18: XAI Lab (lists, drawer, overlap) and the test table with CIs |
| At least two advanced strategies | Part 3: Diversity with Explore (3.2–3.3, 3.6), Discovery (3.4–3.5), Trend (3.7), cold start and onboarding (3.8–3.13) |
| **4. Presentation** | [docs/slides/ResearchHub_Slides.pdf](docs/slides/ResearchHub_Slides.pdf): 15 numbered slides for 10 minutes (`make slides`, no overfull box); LaTeX source [docs/slides/ResearchHub_Slides.tex](docs/slides/ResearchHub_Slides.tex). Screenshots in [docs/slides/fig/](docs/slides/fig/) and [docs/slides_assets/](docs/slides_assets/). |

## Assessment criteria (assignment §9)

| Criterion (weight) | Where in the report | Where in the code and app |
|---|---|---|
| **Dataset exploration and preprocessing (10%)** | §3 pp. 2–3: files, size and sparsity, distribution over users, popularity, topics and keywords, missing values and duplicates. §4 pp. 3–4: cleaning, decisions on data issues (Table 4), OpenAlex enrichment, split protocol | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), [pipeline/load_raw.py](pipeline/load_raw.py), [pipeline/split.py](pipeline/split.py), [pipeline/flag_duplicates.py](pipeline/flag_duplicates.py), [tests/test_load_raw.py](tests/test_load_raw.py), [tests/test_split.py](tests/test_split.py); Insights → *Dataset overview* |
| **Implementation of recommendation algorithms (20%)** | §5 pp. 4–5: baselines, content-based (TF-IDF; SPECTER2 multi-interest), collaborative (item-KNN; ALS), hybrid (two-stage), complexity (Table 6) | [engine/](engine/); previously saved papers are never recommended: [tests/test_never_recommend_library.py](tests/test_never_recommend_library.py), [tests/backend/test_never_recommend_library_api.py](tests/backend/test_never_recommend_library_api.py) |
| **Experimental design and model evaluation (20%)** | §6 p. 5: per-user holdout, tuning on validation only, one locked test run, P/R/NDCG/MAP@K and MRR at K = 10, coverage, ILD, novelty, serendipity, bootstrap CIs, Wilcoxon + Holm. §7 pp. 6–9: Tables 7–11, significance (Table 8), cold-start papers (Table 9), response time, throughput, memory, scalability (Figure 7). Assistant retrieval on original and paraphrased questions (Table 13), attribution deletion test (§8.6). Appendix C pp. 18–20 | [pipeline/evaluate.py](pipeline/evaluate.py), [pipeline/benchmark.py](pipeline/benchmark.py), [reports/metrics_test.json](reports/metrics_test.json), [reports/performance.json](reports/performance.json), [notebooks/02_model_comparison.ipynb](notebooks/02_model_comparison.ipynb), [notebooks/04_final_results.ipynb](notebooks/04_final_results.ipynb), [tests/test_metrics.py](tests/test_metrics.py), [tests/test_stats.py](tests/test_stats.py) |
| **Explainability and advanced strategies (15%)** | §8 pp. 9–11: four-step workflow, rules with firing rates (Table 12), truthfulness, example, XAI Lab, Integrated Gradients word attribution with a deletion test (§8.6), venue quality (§8.7), the Assistant with its evaluation (§8.8, Table 13, Figure 10). §9 pp. 12–14: interest, diversity, discovery, trend and cold start (Table 14); new-user cold start (Table 15); trends and backtest (Tables 16–17), stated as weak; Bubble Meter | [engine/explainer.py](engine/explainer.py), [engine/reranker.py](engine/reranker.py), [engine/trends.py](engine/trends.py), [engine/attribution.py](engine/attribution.py), [engine/venues.py](engine/venues.py), [engine/agent.py](engine/agent.py), [tests/test_explainer.py](tests/test_explainer.py), [tests/test_reranker.py](tests/test_reranker.py), [tests/test_attribution.py](tests/test_attribution.py), [tests/test_venues.py](tests/test_venues.py); app: feed footnotes, paper page margin notes and word attribution, venue badges and filter, the Assistant, XAI Lab, Discovery and Trend modes, onboarding |
| **System architecture and functional implementation (15%)** | §10 pp. 14–15: architecture with the Assistant and the LLM API (Figure 11), data layer, security, frontend, living dataset, deployment and quality (267 tests) | [backend/app/](backend/app/), [frontend/src/](frontend/src/), [docker-compose.yml](docker-compose.yml), [.github/workflows/ci.yml](.github/workflows/ci.yml). Functional requirements §3.1–3.3: register and login, profile with editable interests, search with filters (title, author, keyword, topic, year), paper page, library |
| **Technical report and documentation (10%)** | The whole report: 15-page body with 12 print-ready figures, references pp. 15–17 (datasets, algorithms, papers, libraries, all cited in the text), appendices A (reproducibility), B (AI-assistance statement), C (detailed tables) | [README.md](README.md), [backend/README.md](backend/README.md), [frontend/README.md](frontend/README.md), docstrings, [docs/PLAN.md](docs/PLAN.md) |
| **Final presentation and demonstration (10%)** | — | [docs/slides/ResearchHub_Slides.pdf](docs/slides/ResearchHub_Slides.pdf) (15 slides), [docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md) (video 9:45), `make demo-reset`, `npm run demo:tour` |

## General instructions (assignment §10)

| Instruction | Where |
|---|---|
| At least three approaches compared (content-based, collaborative, hybrid) | Five methods plus two baselines: §5, §7 (Table 8, p. 7) |
| Advanced strategies extend the core engine | §9, p. 12: "All five strategies are re-ranking modes on top of the hybrid; none replaces the core engine." |
| Every result comes from an actual experiment | Every number traces to [reports/](reports/) (written by the pipeline scripts). The test run is locked by `reports/TEST_LOCK`. |
| Implemented vs future work | §11, pp. 14–15; README *Features* and *Future work* |
| All external resources cited | References, pp. 15–17, cited in §2, §4–§6, §8 and §10 (including Gemini, CORE and SCImago); [data/external/README.md](data/external/README.md); README *Credits* |
| AI assistance declared | Report Appendix B, p. 18; the Assistant evaluation states who checked what (§8.8) |
| Readable, modular and reproducible code | Modules `engine/`, `pipeline/`, `backend/`, `frontend/`; CI runs lint, tests and build; README and Appendix A |
