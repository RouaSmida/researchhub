# ResearchHub: An Explainable Hybrid Recommender for Research Papers

**Technical report — IT430 Machine Learning, Tunis Business School**
**Author:** Roua Smida · **Supervisor:** Pr. Montassar Ben Messaoud · **Date:** January 2027

> DRAFT CONVENTIONS (remove before submission)
> - `[[FILL: what to insert | from: file or command]]` → a value Claude Code must take from the repository. Never invent a value.
> - `[[FIGURE: path | caption]]` → insert the figure at this point with this caption.
> - `[[TABLE: what | from: file]]` → build the table from that file.
> - `[[TODO-6b: ...]]` → depends on stage 6b (OpenAlex metadata, taxonomy, trends, mode tests). Leave until 6b is done.
> - Target length: 15 pages including figures and tables. Page budget is given per section.
> - The project is individual: write "I", never "we".

---

## Abstract  *(≈ 0.3 page)*

Researchers face a growing volume of publications, and most recommendation tools tell them *what* to read without saying *why*, while keeping them inside the topics they already know. ResearchHub is a research paper recommender built on the CiteULike-a dataset ([[FILL: number of users | from: data/processed]] researchers, [[FILL: number of papers]] papers, [[FILL: number of user–paper interactions]] bookmarks). I implemented and compared content-based filtering (TF-IDF and SPECTER2 transformer embeddings), collaborative filtering (item-KNN and ALS matrix factorization) and a hybrid that combines them. On a held-out test set evaluated once, the hybrid reaches NDCG@10 = [[FILL: hybrid test NDCG@10 with 95% CI | from: reports/metrics_test.json]], a significant improvement of [[FILL: relative gain and CI over ALS | from: reports/metrics_test.json]] over the best single model. Every recommendation is explained with rule-based evidence, and five advanced strategies (interest, diversity, discovery, trend and cold-start) extend the core engine. The system is served through a secured FastAPI backend and a React interface, and responds in [[FILL: p50 latency /recommendations | from: reports/performance.json]] ms at the median.

**Keywords:** recommender systems · explainability · hybrid filtering · transformer embeddings · research discovery

---

## 1. Introduction and problem definition  *(≈ 1 page)*

### 1.1 Context
Scientific output keeps growing, and finding the right papers takes a large share of a researcher's time. Existing tools such as Google Scholar, Semantic Scholar or ResearchGate offer search and suggestions, but their recommendations are opaque: the researcher cannot see why a paper is proposed, and therefore cannot trust or correct it. They also tend to reinforce existing reading habits, while new ideas often come from reading outside one's own field.

### 1.2 Problem statement
Given the bookmarking history of a researcher, recommend a personalized Top-10 list of papers that (1) are relevant, (2) are explained with identifiable evidence, (3) never repeat papers already selected, and (4) can be steered towards diversity, discovery, emerging topics, or a new user with no history.

The interactions in CiteULike-a are implicit: a bookmark means interest, and the absence of a bookmark does not mean dislike. The task is therefore a **top-N ranking problem**, evaluated with ranking metrics (Precision@K, Recall@K, NDCG@K, MAP@K, MRR) rather than rating-error metrics such as RMSE.

### 1.3 Objectives and contributions
1. A documented exploration and cleaning of CiteULike-a, including issues not usually reported (text corruption, duplicate papers, tag leakage, undirected citations).
2. Five recommendation approaches implemented and compared: two content-based, two collaborative, one hybrid, plus two baselines.
3. A leakage-free evaluation protocol: frozen per-user split, tuning on validation only, a single locked test run, confidence intervals and significance tests.
4. Rule-based explanations following the four-step workflow, with measured firing rates, and a dedicated XAI interface comparing strategies.
5. Five advanced strategies built on top of the core engine.
6. A complete application (API, database, interface, containers, CI) with measured response time, throughput, memory and scalability.

### 1.4 Business perspective
Beyond the academic exercise, ResearchHub is framed as a product for the Tunisian research community: PhD students, supervisors and laboratories. Its value proposition is transparency (each suggestion justified) and openness (built on open data and open APIs, unlike closed platforms such as ResearchGate, which offers no public API). Suggested model: free for researchers, an institutional plan for universities (laboratory analytics, trend reports). Key indicators: save rate, explanation helpfulness, reading diversity (Bubble Meter) and weekly active researchers.

---

## 2. Related work and existing solutions  *(≈ 1 page)*

### 2.1 Existing platforms
[[TABLE: platform comparison — columns: Platform · What it does · What I took from it · What ResearchHub adds. Rows: Google Scholar, Semantic Scholar, ResearchGate, Connected Papers, arXiv-sanity, Elicit/Consensus, Mendeley | from: docs/PLAN.md section "Étude de l'existant"]]

The gap: none of them lets a researcher compare recommendation strategies with their explanations and control the trade-off between relevance and exploration.

### 2.2 Scientific background
- **Recommendation on CiteULike-a.** The dataset was introduced with Collaborative Topic Regression (Wang & Blei, 2011) and reused for Collaborative Deep Learning (Wang, Wang & Yeung, 2015). These works combine content and collaborative signals, which motivates the hybrid approach.
- **Implicit-feedback matrix factorization.** ALS with confidence weighting (Hu, Koren & Volinsky, 2008).
- **Item-based collaborative filtering.** Sarwar et al. (2001).
- **Scientific document embeddings.** SPECTER (Cohan et al., 2020) and SPECTER2 (Singh et al., 2022), transformers trained so that papers linked by citations are close in the vector space; built on SciBERT (Beltagy et al., 2019).
- **Diversity.** Maximal Marginal Relevance (Carbonell & Goldstein, 1998).
- **Two-stage architecture.** Candidate generation followed by ranking, as in large-scale industrial recommenders (Covington et al., 2016).
- **Open scholarly metadata.** OpenAlex (Priem et al., 2022).

### 2.3 What I reused
- From my previous project **TuniMaqam**: the JWT authentication with role-based access, the PostgreSQL/SQLAlchemy data-layer pattern and the Docker setup, ported from Flask to FastAPI.
- Open-source libraries (scikit-learn, implicit, Hugging Face transformers/adapters, FAISS, FastAPI, React) — full list in the references.
- Reference implementations consulted for metric definitions and baselines: Microsoft Recommenders, RecBole, Cornac (which ships a CiteULike-a loader).

---

## 3. Dataset description and exploratory analysis  *(≈ 1.5 pages)*

### 3.1 Files and structure
[[TABLE: files of CiteULike-a — file · content · format notes (count-prefixed lines, 0-indexed ids, doc.id 1-based in raw-data.csv, undirected citations) | from: pipeline/load_raw.py docstring and Stage 1 notes]]

### 3.2 Size and sparsity
[[TABLE: users, papers, interactions, tags, citations, density/sparsity, observed vs published | from: data/processed + notebooks/01_eda.ipynb]]

The citation count differs from the published 44,709: `citations.dat` lists each link in both directions with [[FILL: number of self-loops]] self-loops, giving [[FILL: distinct undirected links]] distinct undirected links.

### 3.3 Distribution of publications across users
[[FIGURE: docs/figures/eda_*library_size*.png | Library size per researcher (log scale)]]
[[FILL: median, max library size, share of users with ≤ 20 papers | from: notebook 01]]

### 3.4 Paper popularity
[[FIGURE: docs/figures/eda_*popularity*.png | Popularity long tail (log–log)]]
[[FILL: share of saves held by top 1% / 10% / 20% papers]] The tail is moderate because the dataset was pre-filtered; this is why novelty and coverage are reported next to accuracy.

### 3.5 Topics and keywords
[[FIGURE: docs/figures/eda_l_keywords_vs_tags.png | Most frequent TF-IDF keywords vs most frequent user tags]]
[[FILL: share of single-use tags, papers without tags, examples of near-duplicate tags]]

### 3.6 Missing values, duplicates and data quality
[[TABLE: missing values per field | from: notebook 01]]
Findings:
- **No year, author, venue or timestamp** in any file (confirmed). This blocks a temporal split and true trend analysis, and motivates enrichment (§4.3).
- **Corrupted text:** [[FILL: mojibake counts fixed by ftfy, HTML tags removed]].
- **Duplicates:** [[FILL: flagged pairs, confirmed pairs, duplicate interactions = 0 | from: reports / flag_duplicates.py output]]. Examples of true duplicates and of false alarms ("Part 1 / Part 2").
- **Tag leakage:** tags are aggregated over all users, including those who will hold the test interactions, and tag count correlates with popularity (Spearman [[FILL: value]]).

---

## 4. Preprocessing and feature engineering  *(≈ 1.5 pages)*

### 4.1 Text cleaning
ftfy for encoding errors (with a custom rule for mojibake hidden behind BibTeX escapes), removal of HTML tags and entities, brace markup removed. Paper ids never change, and a test checks that the split files stay byte-identical after cleaning. [[FILL: papers changed per step]]

### 4.2 Decisions on data issues
| Issue | Decision | Justification |
|---|---|---|
| Tags leak test information | Content models use title + abstract only; tags kept for display and one ablation | The files do not record which user gave each tag, so tags cannot be rebuilt from training data. Ablation: [[FILL: TF-IDF NDCG@10 with vs without tags]] |
| Undirected citations | Stored as undirected pairs; direction recovered from OpenAlex where possible | [[TODO-6b: number of links given a direction]] |
| Duplicate papers | Keep and flag; never recommend the confirmed twin of a saved paper | Merging would change ids and the frozen split; only [[FILL: share of held-out pairs affected]] |

### 4.3 Enrichment with OpenAlex
Each paper is matched to OpenAlex by title (batched title search, fuzzy matching with token_sort_ratio ≥ 90 or a strict subtitle rule), within the free daily budget of the API key. [[TODO-6b: final match rate by method, year range, authors, topics, retracted count]]

### 4.4 Split protocol
- Cold-start set: 5% of papers (seed 42), all their interactions held out.
- Remaining interactions, per user: 70% train / 10% validation / 20% test, with at least one validation and one test item per user.
[[TABLE: split summary — users, papers, interactions per split | from: data/splits + split.py output]]
Tests guarantee: no pair in two splits, no cold paper outside cold_test, every user in each split, identical files on rerun. A temporal split, preferred by the brief when timestamps exist, is impossible here because CiteULike-a has no save timestamps.

### 4.5 Text representations
- **TF-IDF:** title + abstract, unigrams and bigrams, English stop words, sublinear term frequency, [[FILL: vocabulary size]] terms.
- **SPECTER2:** title [SEP] abstract, WordPiece tokenization from the SciBERT vocabulary, truncation at 512 tokens ([[FILL: share of papers truncated]]), [CLS] vector of 768 dimensions with the proximity adapter. Encoding took [[FILL: minutes]] on CPU.
- **Anisotropy correction:** raw SPECTER2 vectors all point in a similar direction (two random papers have cosine [[FILL: mean random cosine]]). Mean-centring the vectors brings random pairs to ≈ 0, which makes similarity thresholds and diversity measures meaningful. The "similar paper" rule threshold (0.60) was calibrated on the data rather than taken from a textbook.

---

## 5. Recommendation algorithms  *(≈ 2 pages)*

All scorers share one interface (fit on train, score a user, recommend Top-K excluding seen papers) and live in one package (`engine/`) used by both the evaluation pipeline and the API.

### 5.1 Baselines
Random and MostPopular (popularity computed on train only).

### 5.2 Content-based filtering
- **TF-IDF + cosine.** User profile = mean of the TF-IDF vectors of the user's papers; candidates ranked by cosine similarity. Strength: exact matching of rare, niche vocabulary (gene names, acronyms). Limit: no notion of synonyms.
- **SPECTER2 + cosine, multi-interest profile.** k-means on the user's own embeddings (k = min(4, 1 + n/15)) gives several interest centroids; a paper's score is its best cosine to any centroid, so a researcher with two subjects is not averaged into neither. [[FILL: multi-interest vs mean profile NDCG@10 on VAL]]
- **Why SPECTER2 over BERT or RoBERTa:** general-purpose models are trained on non-scientific text and give weak sentence embeddings without fine-tuning; SciBERT has a scientific vocabulary but is not trained to compare documents; SPECTER2 adds citation-based contrastive training, which matches how researchers define "related".

### 5.3 Collaborative filtering
- **Item-KNN:** cosine similarity between papers over the user–paper matrix, pruned to the 100 nearest neighbours; a paper's score is the sum of its similarities to the user's papers.
- **ALS (implicit feedback):** [[FILL: chosen factors, alpha, regularization]]. The grid was extended until the optimum lay inside it; [[FILL: 384/512 factor gain]] showed diminishing returns.

### 5.4 Hybrid
Two-stage design: the four generators each propose their top 200 candidates; scores are min-max normalized per user and combined linearly, with weights tuned on validation by grid search for NDCG@10: [[FILL: final weights | from: artifacts/hybrid_weights.json]]. Each weighted component is kept and shown to the user as the contribution bar, so the hybrid is explainable by construction. For new users, TF-IDF, SPECTER2 and item-KNN work directly from a library, and ALS folds in the user by solving one least-squares problem against fixed item factors.

### 5.5 Computational complexity
[[TABLE: time and space complexity per operation, theory vs measured | from: docs/PLAN.md complexity table + reports/performance.json]]

---

## 6. Experimental protocol and evaluation metrics  *(≈ 1 page)*

- **Tuning on validation only** (ALS grid, hybrid weights, MMR λ, thresholds).
- **One final test run.** Every core model is refit with its chosen hyperparameters on train + validation and evaluated on test; candidates exclude the user's train and validation items. A lock file refuses a second run. A rehearsal on validation reproduced all [[FILL: number]] validation values exactly before the test run.
- **Metrics (K = 10, also 5 and 20):** Precision@K, Recall@K, NDCG@K, MAP@K, MRR, HitRate; catalog coverage; intra-list diversity (1 − mean pairwise centred cosine); novelty (mean −log2 popularity); serendipity (relevant items not in MostPopular's top 50 for that user). Short formulas: [[FILL: formulas for NDCG@K and MAP@K]]
- **Uncertainty:** 95% bootstrap confidence intervals over users (1,000 resamples).
- **Significance:** paired Wilcoxon signed-rank test and paired bootstrap on per-user NDCG@10, Holm correction for multiple comparisons, effect size (mean difference, rank-biserial correlation).
- **Cold start:** ranking restricted to the 849 cold papers.
- **System metrics:** response time (p50/p95/p99), throughput (Locust load test), memory (resident memory and artifact sizes), scalability (subsampling users and papers at 25/50/75/100%).

---

## 7. Results and comparative analysis  *(≈ 2.5 pages)*

### 7.1 Validation results and model selection
[[TABLE: VAL main table K=10 for all strategies | from: reports/metrics_val.csv]]

### 7.2 Final test results
[[TABLE: TEST main table with 95% CIs — NDCG@10, Recall@10, P@10, MAP@10, MRR, coverage, ILD, novelty, serendipity | from: reports/metrics_test.json]]
[[FIGURE: docs/figures/final_*main*.png | Test NDCG@10 with 95% confidence intervals]]

Reading: [[FILL: one paragraph — Hybrid best on every accuracy metric; ALS best single model; ItemKNN best coverage among CF; TF-IDF above SPECTER2 and why; higher test values than VAL explained by ~7 vs 3.5 held-out items per user]]

### 7.3 Significance
[[TABLE: Hybrid minus each strategy — mean difference, CI, Wilcoxon p (Holm), bootstrap p, rank-biserial, wins/ties/losses | from: reports/metrics_test.json]]
The gain over ALS is real but moderate ([[FILL: +x%, rank-biserial]]), which a bare p-value would hide.

### 7.4 Cold-start papers
[[TABLE: cold-start Recall@10 / NDCG@10 with CIs for Random, TF-IDF, SPECTER2, Hybrid]] Collaborative methods cannot score papers nobody has saved; the hybrid still beats each content model alone. Caveat: the cold_test interactions already appeared in a validation-stage table, although they were never used for tuning.

### 7.5 Where each approach is strongest
[[FIGURE: docs/figures/final_*segment*.png | NDCG@10 by library size and by item popularity]]
Collaborative filtering improves with larger libraries and leans towards popular papers; content-based filtering does the opposite. The hybrid gains most where ALS is weakest: [[FILL: gain on small libraries and on tail items]].

### 7.6 Accuracy vs diversity
[[FIGURE: docs/figures/model_mmr_tradeoff.png | MMR trade-off: NDCG@10 vs intra-list diversity and coverage]]
[[FILL: λ = 0.7 gains diversity and coverage at no accuracy cost; effect of the 3-per-topic cap]] [[TODO-6b: OpenAlex vs k-means topics comparison]]

### 7.7 System performance
[[TABLE: latency breakdown (scoring / re-ranking / explanation), HTTP p50/p95/p99 per mode | from: reports/performance.json]]
[[TABLE: throughput — 1 worker vs 4 workers vs Docker 4 workers at 10/50/100 users: req/s, p95, errors]]
The single-worker configuration collapses at 100 concurrent users (requests hold database connections while waiting for the CPU until the pool times out); four workers with a bounded connection budget serve [[FILL: req/s]] with no errors.
[[TABLE: memory — each artifact and process RSS]]
[[FIGURE: docs/figures/final_*scalab*.png | Scalability: scoring time and quality vs share of users and papers]]
Scoring time per user is independent of the number of users and grows linearly with the catalogue, as predicted. Quality tells a second story: with a quarter of the users, ALS drops from [[FILL]] to [[FILL]] NDCG@10, while TF-IDF stays stable. Collaborative filtering needs a community; content does not — the case for the hybrid.

### 7.8 Which approach is strongest, by criterion
| Criterion | Strongest | Why |
|---|---|---|
| Accuracy (warm users) | Hybrid | [[FILL]] |
| Best single model | ALS | [[FILL]] |
| New papers | Hybrid / TF-IDF | CF cannot score unseen items |
| Coverage | Hybrid / ItemKNN | [[FILL]] |
| Novelty | ItemKNN / TF-IDF | [[FILL]] |
| Speed | ItemKNN | [[FILL]] |

---

## 8. Explainability  *(≈ 1.5 pages)*

### 8.1 The four-step workflow
1. **Generate** recommendations with the chosen strategy and mode.
2. **Identify common characteristics** between each candidate and the user's library: shared TF-IDF keywords, nearest library paper in embedding space, co-saving researchers, citation links, shared authors, topic popularity among similar researchers, topic trend.
3. **Generate explanations** with predefined rules.
4. **Display** each paper with its sentences, its evidence and its contribution bar.

### 8.2 Rules and how often they fire
[[TABLE: rule · condition · example sentence · firing rate on 300 users × top-10 | from: explain_example.py output / reports]] [[TODO-6b: same_author, trending and directed-citation rates]]
Only [[FILL: share]] of recommendations receive no rule at all. The `similar_researchers_topic` rule fires on [[FILL]]% of recommendations but only [[FILL]]% of random unread papers, which shows it is selective rather than decorative.

### 8.3 Why the explanations are truthful
Every sentence comes from evidence computed on the user's own training library; the contribution bar is literally the terms of the hybrid score; no text is generated freely. ALS's latent factors cannot be put into words, so its sentence is presented as the closest observable evidence, not as the model's reasoning.

### 8.4 Example
[[FILL: user 503 — 3 library titles, then 2 recommendations with their sentences and contribution split | from: pipeline/explain_example.py --user 503]]
[[FIGURE: docs/screenshots/archive/theme_paper.png | Paper page: highlighted keywords and margin-note explanations]]

### 8.5 The XAI Lab
Five strategies side by side for the same researcher, overlap matrix (Jaccard), per-paper reasons per strategy and offline metrics. For researcher 503, the five lists hold [[FILL]] distinct papers, [[FILL]] found by a single method — the visual argument for a hybrid.
[[FIGURE: docs/screenshots/archive/theme_xai_lab.png | XAI Lab]]

---

## 9. Advanced recommendation strategies  *(≈ 1.5 pages)*

All five strategies are re-ranking modes on top of the hybrid; none replaces the core engine.

| Strategy | Method | Result |
|---|---|---|
| Interest-based | Hybrid score, with user-editable interests (add, boost, mute topics) | [[FILL]] |
| Diversity-aware | MMR (λ = 1 − explore) + max 3 papers per topic | [[FILL ILD / coverage gain]] |
| Discovery-based | Candidates in sibling topics of the user's interests (same parent, different topic) | [[FILL: share outside top topics, novelty]] |
| Trend-based | Hybrid + β · topic growth score | [[TODO-6b]] |
| Cold-start | Profile from chosen topics, a few chosen papers, or a free-text description; popular-in-topic fallback | [[FILL: cold-start results]] |

### 9.1 Trend-based recommendation and its limitation
CiteULike-a has no save timestamps, so "trending among users" and a temporal split are impossible. As the alternative, I use OpenAlex publication years as the temporal signal for topics: [[TODO-6b: year range used, trend score definition, top emerging subfields]]. The trend score is validated by a **backtest**: computed with years ≤ Y only, the topics it flags as emerging are checked against their actual growth in Y+1. [[TODO-6b: backtest precision vs random baseline]]

### 9.2 Bubble Meter
1 − normalized entropy of a library over research fields. [[FILL: distribution summary]] [[TODO-6b: recompute over OpenAlex fields]] Limit: it measures spread over a taxonomy, not true intellectual diversity, and depends on topic assignment quality.

---

## 10. System architecture and implementation  *(≈ 1.5 pages)*

[[FIGURE: docs/figures/architecture.svg | Component architecture: frontend, FastAPI gateway, two-stage engine, data layer]]

- **Data layer:** PostgreSQL ([[FILL: number of tables]] tables, Alembic migrations), with original CiteULike-a interactions and portal interactions in separate tables; model artifacts loaded once in memory at startup ([[FILL: load time]]).
- **API:** FastAPI, [[FILL: number]] REST endpoints documented with Swagger. The API runs the same `engine/` code that was evaluated; demo user 503 receives exactly the offline top-10.
- **Security:** bcrypt password hashing, 15-minute access and 7-day refresh JWTs with typed tokens, role-based access (admin routes return 403), per-user rate limiting (60/min, 10/min on login), Pydantic validation, parameterized queries, secrets only in `.env`, database bound to localhost. python-jose and passlib were replaced by PyJWT and bcrypt because of known vulnerabilities and incompatibilities.
- **Frontend:** React + TypeScript, typed API client generated from the OpenAPI schema; pages: onboarding, feed with strategy/mode/explore controls, paper page, search with filters, profile with editable interests and Bubble Meter, library, XAI Lab, Insights. "Annotated preprint" design: explanations as footnotes and margin notes; contrast and colour-blind checks measured.
- **Living dataset:** saves, votes, tags and explanation ratings are stored with timestamps, which adds the time dimension CiteULike-a lacks; downvoted papers are excluded immediately.
- **Deployment and quality:** Docker Compose (db, api with 4 workers and a connection budget check, web on nginx), GitHub Actions CI (lint, tests, build), [[FILL: total number of automated tests]] automated tests.

[[FIGURE: docs/screenshots/archive/theme_feed.png | Feed with explanations and contribution bars]]

---

## 11. Limitations and future work  *(≈ 0.5 page)*

**Limitations (of the implemented system)**
- No save timestamps: no temporal split; trends rely on publication years.
- Offline evaluation rewards staying inside known topics, so diversity and discovery look costly offline even when useful.
- SPECTER2 is used off the shelf, without fine-tuning on CiteULike-a.
- ALS explanations are approximations of a latent model.
- Duplicate detection is threshold-based and can miss or over-flag.
- Topic quality depends on OpenAlex coverage ([[TODO-6b: unmatched share]]).

**Future work (not implemented)**
- Learning-to-rank (LightGBM) with SHAP explanations; fine-tuning SPECTER2 on co-saved pairs; graph-based recommendation on citations.
- RAG assistant answering questions over abstracts with cited papers.
- Online A/B evaluation of explanation helpfulness using the collected ratings.
- Venue quality signals (CORE rankings), plagiarism and retraction-risk indicators; links to Tunisian laboratories and grant calls.

---

## 12. Conclusion  *(≈ 0.3 page)*
[[FILL: 1 paragraph — what was built, the main quantitative result, the key insight (CF needs a community, content handles new papers, the hybrid combines both), and the value of explanations and user control.]]

---

## References
- Wang, C., & Blei, D. M. (2011). Collaborative topic modeling for recommending scientific articles. *KDD*.
- Wang, H., Wang, N., & Yeung, D.-Y. (2015). Collaborative deep learning for recommender systems. *KDD*.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. *ICDM*.
- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. *WWW*.
- Beltagy, I., Lo, K., & Cohan, A. (2019). SciBERT: A pretrained language model for scientific text. *EMNLP*.
- Cohan, A., Feldman, S., Beltagy, I., Downey, D., & Weld, D. S. (2020). SPECTER: Document-level representation learning using citation-informed transformers. *ACL*.
- Singh, A., D'Arcy, M., Cohan, A., Downey, D., & Feldman, S. (2022). SciRepEval: A multi-format benchmark for scientific document representations. *arXiv:2211.13308* (SPECTER2).
- Carbonell, J., & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. *SIGIR*.
- Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *RecSys*.
- Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. *arXiv:2205.01833*.
- Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data* (FAISS).
- Software: scikit-learn, implicit, Hugging Face transformers and adapters, FAISS, ftfy, rapidfuzz, UMAP, FastAPI, SQLAlchemy, PostgreSQL, React, Vite, Tailwind CSS, Locust, Playwright. [[FILL: versions from requirements lock files]]

---

## Appendix A — Reproducibility
[[FILL: exact commands from README: environment, load_raw → split → enrich → embeddings → topics → evaluate → final test; docker compose up; where to download data and artifacts (Drive link)]]

## Appendix B — Use of AI assistance
This project was developed with the help of an AI assistant (Claude) for planning, code generation and documentation, as encouraged in the course. Every component was reviewed, run and tested by me: [[FILL: number]] automated tests, a single locked test-set run, and every reported number comes from the scripts in the repository. Design decisions (data handling, evaluation protocol, thresholds) are justified in this report from measured evidence.
