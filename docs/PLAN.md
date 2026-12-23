# ResearchHub — Final Architecture Plan

Dec 9, 2026 

## Spirit and pitch

ResearchHub is a research paper recommender that tells researchers what to read, why, and what they are missing. It is built on CiteULike-a for the IT430 Machine Learning project, with a deadline of 15 January 2027.

**One-line pitch:** *Most recommenders tell you what to read. ResearchHub also tells you why, and what you're missing.*

**The three problems it answers**

1. **Black box.** Scholar-style portals suggest papers without saying why, so researchers cannot trust or correct them.
2. **Filter bubble.** Recommenders show more of what you already read. Innovation comes from reading outside your bubble.
3. **Static data.** CiteULike-a is a frozen snapshot with no dates and no authors. A real platform has to keep learning from its users.

**The three pillars**

| Pillar | Promise | Proof in the demo |
| --- | --- | --- |
| Understand (glass box) | Every recommendation comes with its evidence | XAI Lab: one user, four strategies side by side, and why they disagree |
| Steer (user in control) | The researcher sets the balance of relevance, diversity, trend and discovery | Mode selector and sliders; the feed re-orders live |
| Grow (living dataset) | Every save, tag and vote enriches the dataset and adds the time dimension it lacked | Living-dataset counter; portal data kept separate from evaluation data |

**Signature feature: the Bubble Meter.** It measures how spread a user's library is across the topic taxonomy (Shannon entropy over research fields). Example: "your reading covers 2 of 19 fields; try Discovery mode." It is cheap to build and memorable, and it ties to the professor's own words.

**Industry framing:** the engine follows the two-stage design used by large-scale recommenders such as YouTube. Stage 1 is candidate generation, where several retrievers propose papers. Stage 2 fuses, re-ranks and explains them.

## Assignment alignment

`docs/assignment.pdf` is the official brief and takes priority over this plan. Status on 23 December 2026:
**done** = implemented and tested, **partial** = the part named is missing, **planned** = not built yet.

**Individual project.** The professor confirmed that ResearchHub is individual work: one student
covers every part of the brief, and no team or role split applies.

**Grading weights**

| Assessment dimension | Weight | Main evidence in the project |
| --- | --- | --- |
| Dataset exploration and preprocessing | 10% | `notebooks/01_eda.ipynb`, `pipeline/load_raw.py`, `pipeline/flag_duplicates.py` |
| Implementation of recommendation algorithms | 20% | `engine/` (TF-IDF, SPECTER2, item-KNN, ALS, hybrid) |
| Experimental design and model evaluation | 20% | `pipeline/split.py`, `pipeline/evaluate.py`, `notebooks/02_model_comparison.ipynb`, `reports/` |
| Explainability and advanced strategies | 15% | `engine/explainer.py`, `engine/reranker.py`, `/explanations`, `/xai/compare` |
| System architecture and functional implementation | 15% | `backend/`, PostgreSQL, `frontend/` |
| Technical report and documentation | 10% | Report, READMEs, this plan |
| Final presentation and demonstration | 10% | Slides and demo with several researcher profiles |

**Requirements**

| Brief | Requirement | Where it is covered | Status |
| --- | --- | --- | --- |
| 2 | Files, attributes, counts, distribution of papers across users | Notebook 01, sections a-g | done |
| 2 | Frequent topics and keywords | Notebook 01, sections d and l | done |
| 2 | Missing values, duplicates, quality issues; justified preprocessing | Notebook 01, sections h-k; `load_raw.py` (HTML cleanup), `flag_duplicates.py` (confirmed twins); OpenAlex coverage in `data/enriched/` | done |
| 3.1 | Register, log in, profile, stored papers | `/auth`, `/me`, `/library`; login, register, Library and Profile pages | done |
| 3.2 | Profile from selected papers: keywords, topics, semantic representation | `engine/profile.py`, `GET /me/interest-profile`; Profile page | done |
| 3.2 | Inspect and update interests | `/profile/interests`: add, boost, mute; Profile page | done |
| 3.3 | Search and browse, filters, publication information | `/papers/search` (text, tag, keyword, topic, year, type, venue type, author, exclude retracted), `/papers/{id}`; venue rank badges (CORE/SJR, 79% of papers) | done |
| 3.4 | Top-10 with content-based, collaborative and hybrid approaches, compared | `engine/`, notebook 02, `/recommendations`; side by side in the XAI Lab (`/xai`) | done |
| 3.4 | Previously selected papers never appear | `tests/test_never_recommend_library.py` and its API version | done |
| 3.5, 5 | Human-readable, rule-based explanation in 4 steps | `engine/explainer.py`: keywords, similar paper, community, similar researchers' topic, citation, shared author, venue rank; word attribution with Integrated Gradients (`engine/attribution.py`, deletion test 0.126 vs 0.010 random) | done |
| 4.1, 4.3, 4.4, 4.5 | Interest, discovery, cold-start, diversity (at least two required) | Modes of `engine/reranker.py`; onboarding and feed controls | done |
| 4.2 | Trend-based; explain the missing temporal information | `trend` mode; trend scores from OpenAlex publication years, with a backtest | done |
| 6 | Frontend, backend API, data layer | `frontend/`, `backend/`, PostgreSQL | done: every screen, including Insights and the Assistant (RAG + 5-tool agent, cited answers) |
| 7.1 | Precision, Recall, NDCG, MAP@K, MRR at the same K; per-user holdout (no timestamps) | `engine/metrics.py`, `pipeline/evaluate.py`, `pipeline/final_test.py`, `reports/metrics_test.*`, notebook 04 | done: validation, then one locked run on test with bootstrap intervals and significance tests |
| 7.2 | Coverage, intra-list diversity, novelty, response time | `reports/metrics_val.*`, `reports/metrics_test.*`, `reports/performance.json` (p50/p95/p99, engine stages), `/metrics/live` | done |
| 7.2 | Throughput, memory, scalability | `loadtest/locustfile.py`, `pipeline/benchmark.py`, `reports/performance.json`, notebook 04 | done |
| 8 | Report, source code, demonstration, presentation | `docs/report/ResearchHub_Report.pdf` (15-page body), `docs/slides/` (15 slides), demo video 9:45 on Drive | done |
| 10 | Cite datasets, libraries, algorithms; separate implemented from future work | Report references and §11 (implemented vs future work); `data/external/README.md` | done |

**Built beyond the brief (stages A and B).** Each item is tested and shown in the report (§8.6–8.8) and the demo video (Part 2).

| Feature | Result | Screenshots (`docs/screenshots/`) |
| --- | --- | --- |
| Assistant: BM25 + SPECTER2 (adhoc_query adapter) with RRF, Gemini agent with 5 tools, citation check | 0 uncited answers out of 40, 5/5 refusals, paraphrased R@8 hybrid 0.60 vs BM25 0.40, p50 4.2 s | `assistant_search.png`, `assistant_explain.png`, `assistant_paper.png` |
| Token attribution (Integrated Gradients, Captum) | Deleting the top-10 words lowers similarity by 0.126, random words by 0.010 (13×) | `attribution_paper.png`, `attribution_10428.png` |
| Venue quality (CORE 2026, SJR 2025) and retraction flag | 79% of papers ranked; 0 of 16,493 matched papers retracted | `venue_paper.png`, `venue_search.png`, `venue_feed_filter.png` |
| Fallback fonts for non-Latin venue names (Noto Sans JP/KR/Thai/Hebrew, Cyrillic serif) | No empty boxes | `fonts_6648.png`, `fonts_12605.png`, `fonts_2858.png` |

## Requirements map

Every requirement from the professor's ResearchHub document and from his oral instructions maps to a part of this plan. The document sets the minimum; the oral additions are where the top grade comes from.

**Official spec (ResearchHub document)**

| Requirement | Where it is covered |
| --- | --- |
| Module 1: user management (register, login, profiles) | API `/auth`, Portal sign-up and profile pages |
| Module 2: research profile (interests, selected papers) | Onboarding, Profile page, `/profile` and `/library` |
| Module 3: paper discovery (search, filter, explore) | Search with Ctrl+K palette, filters, paper page, Research Map |
| Module 4: personalized Top-10 | Two-stage engine, `/recommendations` |
| Module 5: explainability | Rule-based explainer, contribution bars, XAI Lab |
| Module 6: research trends, recent publications | OpenAlex years, trend scores, Insights dashboard, Trend mode |
| Content-based: TF-IDF / embeddings / cosine | Generators G1 (TF-IDF) and G2 (SPECTER2) |
| Collaborative: user-item matrix / KNN / MF | Generator G3 (item-KNN and ALS) |
| Hybrid | Hybrid scorer (weighted fusion tuned on validation) |
| Profiling: topics, keywords, semantic representation | Multi-interest embedding profile, TF-IDF keywords, taxonomy topics |
| 4-step explanation pipeline with predefined rules | Explainer layer 1, implemented step by step |
| Interest-, trend-, discovery-based, cold-start, diversity-aware | The five re-ranker modes |
| Precision@K, Recall@K, NDCG@K, MAP@K, MRR | Offline evaluation harness |
| Coverage, intra-list diversity, novelty | Offline evaluation harness |
| Response time, throughput, memory, scalability | Latency logs, Locust load test, subsampling experiment |
| Frontend, API, backend, data layer | The four-layer architecture |

**Oral additions (class notes)**

| Requirement | Where it is covered |
| --- | --- |
| At least 3 algorithms, from ML to DL to XAI | 5 algorithms: TF-IDF, SPECTER2, item-KNN, ALS, hybrid |
| Transformers, and why that model | SPECTER2 vs SciBERT vs TF-IDF comparison table |
| Explain tokenization, embedding, matching | Embedding pipeline section |
| Separate XAI interface, strategy comparison | XAI Lab |
| User chooses strategy and filters | Mode selector, sliders, filters |
| Taxonomy (a tree) for diversity and trends | OpenAlex domain, field, subfield, topic |
| Agentic AI, chatbot, RAG | Assistant with tool-calling agent and RAG over abstracts |
| Dashboard for data work and trends per year | Insights page |
| Time and space complexity | Complexity table in the evaluation section |
| Security, tokens on APIs | JWT, roles, rate limiting |
| Ready-made external APIs | OpenAlex, Crossref, LLM API |
| Enrich the dataset from user feedback | Living-dataset loop |
| Étude de l'existant, cite inspirations | Comparison table of 9 platforms and repos |
| Reuse from TuniMaqam | JWT and RBAC auth, PostgreSQL and SQLAlchemy layer, Docker setup |
| Business background, Tunisian community | ResearchHub Tunisie section of the report |
| Component diagrams, agents and orchestration (no class diagram) | Architecture and agent diagrams in the report |
| 15-page report, 10-minute video on Drive, GitHub | Deliverables section |
| Bonus: venue quality, retraction, plagiarism, grants, schools | Bonus tier; venue and retraction come free from OpenAlex |

## Dataset and data strategy

CiteULike-a holds 5,551 users, 16,980 papers, 204,986 user-paper pairs, 46,391 tags and 44,709 citations. The user-paper matrix is 99.78% empty, and every user has at least 10 papers. Citations come from Google Scholar. ([CATA++ paper](https://arxiv.org/pdf/2002.12277), [2025 survey](https://arxiv.org/pdf/2508.08828))

**Files:** `users.dat` (each user's library), `raw-data.csv` (title and abstract), `tags.dat` and `item-tag.dat`, `citations.dat`, `mult.dat` (bag of words).

**Citations are undirected.** `citations.dat` lists every link from both ends and contains 96 self-loops; after deduplication and dropping self-loops there are 44,661 undirected links (the published 44,709 counts self-loops as half-links). Direction (who cites whom) may be recovered from OpenAlex `referenced_works`.

**Four insights to state in the report**

1. **Implicit feedback.** There are only "saved" interactions, no ratings. That makes this a top-N ranking problem, which is why the spec lists Precision, Recall, NDCG, MAP and MRR, not RMSE.
2. **Missing fields.** As far as is known, the files have no publication year and no authors (to confirm on day 1). Module 6 (recent publications) and author-based explanations both need them. The fix is enrichment through the OpenAlex API, matched by title.
3. **Tag leakage.** `item-tag.dat` aggregates the tags of all users, including the tag a test user put on a test paper, and the data does not record which user gave each tag, so tags cannot be rebuilt from training interactions only. Decision: content models use title + abstract only; tags are used for display and for one with/without-tags ablation.
4. **Two evaluation scenarios.** Warm users are evaluated on held-out library items. Cold-start papers and simulated new users show why content and DL methods matter.

**Split protocol**

- Per user: 70% train, 10% validation, 20% test, random with seed 42, frozen to disk once.
- Cold-start set: 5% of papers removed from every training library.
- Validation is used for tuning (hybrid weights, MMR lambda); test is touched once, for the final table.
- Popularity, trend counts, CF models and user profiles are computed from training data only.
- Portal-generated interactions live in a separate table and never enter the offline split.

**OpenAlex enrichment** (since February 2026 OpenAlex requires a free API key, which comes with a free daily budget of about $1; the key and contact email live in `.env`)

| Field from OpenAlex | Used for |
| --- | --- |
| `publication_year` | Trends per year, recent-papers filter, Trend mode |
| `authorships` | "Same author" explanations, author pages |
| `primary_location.source` and `type` | Venue, journal vs conference vs book, venue badges |
| `cited_by_count` | Popularity feature, filters |
| `is_retracted` | Retraction badge and filter |
| `primary_topic` (domain, field, subfield, topic) | The taxonomy |

The match uses an exact title search first, then a fuzzy match (token ratio of at least 90). The match rate is reported, and unmatched papers keep a null year and are excluded from trend charts only. The script runs once (about 17,000 requests, roughly 30 to 60 minutes) and caches results to `data/enriched/openalex.parquet`.

## Architecture overview

ResearchHub is a modular monolith in four layers: React screens, one FastAPI gateway, a two-stage recommendation engine, and a data layer built offline.

&#91;embedded content: ResearchHub architecture · 4 layers, two-stage engine\]

Each request goes down the stack: the engine scores vectors already in memory, so no model is trained or encoded while a user waits. The assistant uses the same gateway and engine as the other screens, so its answers rest on the same evidence.

## Data layer

Heavy computation runs offline once; the online API only scores precomputed vectors, which keeps response time in milliseconds. The scoring code lives in one top-level `engine/` package that both the offline pipeline and the FastAPI backend import, so the model that is evaluated is exactly the model that is served.

**PostgreSQL tables**

| Table | Key columns | Notes |
| --- | --- | --- |
| `users` | id, email, password\_hash, role, name, institution, created\_at | Portal accounts; the 5,551 dataset users are imported as demo accounts |
| `papers` | id, title, abstract, year, venue, doc\_type, cited\_by, is\_retracted, openalex\_id, taxonomy\_topic\_id | From `raw-data.csv` plus OpenAlex |
| `authors`, `paper_authors` | author id, name; paper-author link | From OpenAlex |
| `taxonomy_nodes` | id, name, level (domain, field, subfield, topic), parent\_id | The tree |
| `interactions_original` | user\_id, paper\_id, split (train, val, test) | Frozen CiteULike-a data |
| `interactions_portal` | user\_id, paper\_id, action (save, remove, click), created\_at | Live data from the portal |
| `feedback` | user\_id, paper\_id, vote, reason, strategy, mode, created\_at | Thumbs up or down, "not interested because" |
| `explanation_ratings` | user\_id, paper\_id, helpful, created\_at | XAI quality data |
| `user_tags` | user\_id, paper\_id, tag, created\_at | Crowdsourced tags |
| `tags`, `paper_tags` | tag id, name; paper-tag link | CiteULike-a tags, for display and search only (never a model input: leakage) |
| `user_interests` | user\_id, taxonomy\_node\_id, weight | Onboarding and profile choices: weight > 0 adds or boosts a topic, weight < 0 mutes it |

**Model artifacts** (files under `artifacts/`, loaded into memory at API start)

- `tfidf_vectorizer.joblib` and `tfidf_matrix.npz` (sparse, 16,980 papers)
- `specter2_embeddings.npy` (16,980 x 768 float32, about 52 MB) and a FAISS index
- `itemknn_topk.npz` (top 100 neighbours per paper) and `als_model.npz`
- `taxonomy.json`, `trend_scores.json`, `popularity.json`
- `hybrid_weights.json` and `metrics_report.json` (read by the dashboard)

**Offline pipeline** (Python scripts, run in order with one `make pipeline` command)

1. `load_raw.py`: parse the CiteULike-a files into clean tables.
2. `enrich_openalex.py`: fetch metadata and the taxonomy, cache to parquet.
3. `split.py`: build and freeze the train, validation, test and cold-start sets.
4. `build_content.py`: TF-IDF matrix and SPECTER2 embeddings.
5. `build_cf.py`: item-KNN neighbours and ALS factors from training data.
6. `build_trends.py`: topic growth per year and trend scores.
7. `tune_hybrid.py`: grid search of fusion weights and MMR lambda on validation.
8. `evaluate.py`: every metric for every strategy and mode on test, written to `metrics_report.json`.
9. `seed_db.py`: load papers, users, taxonomy and interactions into PostgreSQL.

## Recommendation engine

The engine runs in two stages: three generators each propose about 200 candidates, then a hybrid scorer fuses them and a re-ranker applies the user's mode and filters to return the top 10.

**Stage 1: candidate generators**

| Id | Strategy | Family | Model | What it captures |
| --- | --- | --- | --- | --- |
| G1 | Content-based | Classic ML | TF-IDF (unigrams and bigrams, English stop words, max 50,000 features) + cosine | Shared vocabulary; transparent baseline |
| G2 | Content-based | Deep learning | SPECTER2 transformer embeddings + cosine | Semantic relatedness, even with different words |
| G3a | Collaborative | Classic ML | Item-KNN (cosine on the user-item matrix, top 100 neighbours) | "Researchers who saved X also saved Y" |
| G3b | Collaborative | ML (latent factors) | ALS matrix factorization for implicit feedback (`implicit` library, 64 factors) | Hidden taste patterns across the whole community |
| Bonus | Graph | ML | Personalized PageRank on the citation graph | Citation paths |

**Why SPECTER2 (the model-choice argument)**

- BERT and RoBERTa are trained on general text (Wikipedia, books, news), and their sentence embeddings are weak without fine-tuning.
- SciBERT is BERT pretrained on scientific papers, so its vocabulary fits papers better, but it was not trained to compare documents.
- SPECTER and SPECTER2 start from SciBERT and add training on citations: papers that cite each other are pulled together in the vector space. That matches how researchers define "related".
- The proof is a results table: TF-IDF vs SciBERT (mean pooling) vs SPECTER2 on the same split.

**Embedding pipeline (explain step by step in the report)**

1. Input text: title + \[SEP\] + abstract.
2. Tokenization: WordPiece splits words into sub-word tokens from the scientific vocabulary; the input is truncated to 512 tokens.
3. Encoding: 12 transformer layers turn the tokens into contextual vectors; the \[CLS\] vector (768 dimensions) represents the paper.
4. Normalization: vectors are L2-normalized so the dot product equals cosine similarity.
5. Indexing: all 16,980 vectors are stored in a FAISS inner-product index.
6. User profile: k-means on the user's own library embeddings gives 1 to 4 interest centroids (multi-interest profile), so a researcher with two subjects is not averaged into neither.
7. Matching: each centroid retrieves its nearest papers; results are merged and already-saved papers removed.

**Stage 2a: hybrid scorer**

Each candidate gets normalized scores from G1, G2 and G3 (min-max per user). The hybrid score is a weighted sum: `score = w1*tfidf + w2*specter + w3*cf`, with the weights tuned on validation by grid search for NDCG@10. Each weighted part is shown to the user as that paper's contribution bar, so the hybrid is explainable by construction. A LightGBM learning-to-rank model with SHAP is the bonus upgrade.

**Stage 2b: re-ranker (the five modes from the spec)**

| Mode | How it re-ranks |
| --- | --- |
| Interest-based | Hybrid score as is |
| Trend-based | Adds a boost for papers whose taxonomy topic is growing (trend score) and allows a recent-years filter |
| Discovery-based | Favours papers in sibling taxonomy branches of the user's interests that still score high on relevance (serendipity) |
| Cold-start | Builds the profile from chosen taxonomy topics and free text, embedded with SPECTER2; falls back to trending papers in those topics |
| Diversity-aware | MMR: each next pick is penalized for similarity to papers already picked, plus a cap of 3 papers per subfield |

The UI exposes the mode selector, a Focus to Explore slider (MMR lambda), a trend slider, and filters: year range, document type, venue, exclude retracted.

**How semantics drives trends:** trends are computed on semantic topics (taxonomy nodes and embedding clusters), not raw tags. "deep-learning", "neural-networks" and "dnn" count as one rising trend instead of three weak ones.

## Explainability

Explanations come in three layers: the spec's rule pipeline, a score-contribution bar, and one LLM sentence limited to the rule evidence so it cannot invent reasons.

**Layer 1: the spec's 4-step rule pipeline**

1. Generate recommendations (stage 1 and 2 above).
2. Extract common characteristics between the paper and the user's library: shared top TF-IDF keywords, most similar library paper, shared authors, citation links, CF neighbours, topic trend.
3. Apply predefined rules to turn each piece of evidence into a sentence.
4. Display each paper with its explanation chips and a detail panel.

| Rule | Fires when | Sentence shown |
| --- | --- | --- |
| Keywords | At least 2 shared top keywords | "Shares the keywords *topic model*, *LDA* with 3 papers in your library" |
| Similar abstract | SPECTER2 cosine above 0.80 with a library paper | "Very close to *\[your paper\]* (similarity 0.87)" |
| Same author | An author appears in the user's library | "By *\[author\]*, whom you have read 4 times" |
| Citation | Cites or is cited by a library paper | "Cited by *\[your paper\]*" |
| Community | Item-KNN neighbour of library papers | "8 researchers with libraries like yours saved it" |
| Similar researchers' topic | The paper's topic is among the 5 main topics of the user's 50 nearest researchers | "Addresses *\[topic\]*, a topic frequently explored by researchers with similar reading histories" |
| Trend | Topic trend score in the top 10% | "Its topic grew 40% over the last 3 years" |
| Discovery | Picked by Discovery mode | "Outside your usual fields, but close to *\[your topic\]*" |

**Layer 2: contribution bar.** The hybrid score's weighted parts (keywords, semantic, community, trend) are drawn as a stacked bar per paper. With the LightGBM upgrade, SHAP values replace them.

**Layer 3: grounded LLM sentence.** The LLM receives only the Layer 1 evidence as JSON and writes one or two natural sentences. The prompt forbids any reason not in the evidence.

**Bonus: token attribution.** Integrated Gradients (Captum) on the transformer highlights which words of the abstract drove the similarity. This is the "deep learning used for explainability" point.

**XAI Lab (separate interface)**

- Pick any user; see the top 10 of TF-IDF, SPECTER2, CF and Hybrid in four columns.
- Hover a paper to highlight it in every column where it appears; overlap is measured with Jaccard similarity.
- Click a paper to see each strategy's explanation for it, side by side.
- A radar chart compares the strategies for that user: precision, NDCG, diversity, novelty, coverage.
- Mode playground: change the mode and sliders and watch the list re-rank with the reasons updating.

## Taxonomy, trends and Bubble Meter

The taxonomy is a four-level tree taken from OpenAlex (domain, field, subfield, topic). It drives diversity, discovery, trends and the Bubble Meter.

**Taxonomy**

- Top-down: each paper gets its OpenAlex primary topic, which carries its subfield, field and domain. That gives a ready-made, documented tree.
- Bottom-up check (bonus): BERTopic clusters on the SPECTER2 embeddings, named by the LLM, aligned with the OpenAlex nodes to show agreement.
- Taxonomy vs ontology: a taxonomy has only "is-a" links in a tree; an ontology adds typed relations (written by, published in, cites) and reasoning. One report paragraph, drawing on the Oasis Intelligence OWL project, shows the difference. No ontology is built.

**Where the taxonomy is used**

| Use | How |
| --- | --- |
| Diversity | MMR plus a cap of 3 papers per subfield |
| Discovery | Candidates from sibling subfields of the user's interests |
| Trends | Growth computed per topic and subfield |
| Cold-start | Onboarding lets users pick fields and subfields |
| Bubble Meter | Entropy of the user's library across fields |

**Trend computation**

1. Count papers per taxonomy topic per publication year (OpenAlex years).
2. Add saves per topic from training interactions.
3. Trend score = slope of a linear fit over the last 5 years of the dataset, divided by the topic's mean (relative growth).
4. Emerging topics = top 10% by trend score with at least 20 papers.

Limitation to state openly: years are publication years, not saving times, because CiteULike-a has no timestamps. The portal's own timestamped interactions fix this going forward.

**Bubble Meter**

- Bubble score = 1 minus the normalized Shannon entropy of the user's library across taxonomy fields.
- Computed on the parent level of the current topic provider (k-means groups now, OpenAlex fields later) by `engine/profile.py`.
- 0 means reading spread evenly across many fields; 1 means a single field.
- The profile page shows the gauge and a prompt: "your reading covers 2 of 19 fields; try Discovery mode."

## Assistant: agent and RAG

The assistant is a tool-calling agent whose tools are the engine's own services, so every answer it gives is grounded in the same data and cites paper ids.

**Agent tools**

| Tool | Does |
| --- | --- |
| `search_papers(query, filters)` | Hybrid retrieval over titles and abstracts |
| `recommend(mode, filters)` | Calls the engine for the current user |
| `explain(paper_id)` | Returns the rule evidence for a paper |
| `get_trends(topic)` | Returns growth figures for a taxonomy node |
| `taxonomy_lookup(text)` | Maps free text to taxonomy nodes (used for cold-start profiling) |

Orchestration: a simple tool-calling loop (the LLM picks a tool, the backend runs it, the result goes back, at most 4 steps). LangGraph is the optional upgrade and shows up as the agent orchestration diagram in the report.

**RAG pipeline**

1. Chunking: one abstract equals one chunk, since abstracts are short (title prepended).
2. Embedding: the same SPECTER2 vectors as the recommender, so there is no second index to maintain.
3. Retrieval: BM25 (keyword) and dense (vector) results merged with reciprocal rank fusion, top 20.
4. Re-ranking (bonus): a cross-encoder keeps the best 5.
5. Generation: the LLM answers only from those 5 abstracts and cites them as \[paper id\], shown as clickable chips.
6. Evaluation: about 30 hand-written questions scored for faithfulness and answer relevance (RAGAS or a manual rubric).

**Cold-start through conversation:** a new user writes "I work on Arabic NLP and medical imaging". The agent calls `taxonomy_lookup`, proposes matching fields, and on confirmation saves them as `user_interests`. That creates the user's first profile.

**LLM choice:** a free hosted API (Groq or Gemini free tier) for speed, with local Ollama as a fallback. The report justifies the choice by cost (zero), latency (under 2 seconds), and privacy (only public abstracts are sent).

## API design and security

The backend is one FastAPI application (a modular monolith) exposing a versioned REST API under `/api/v1`, documented automatically in Swagger at `/docs`.

**Endpoints**

| Method and path | Module | Auth | Purpose |
| --- | --- | --- | --- |
| `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh` | 1 | Public | Accounts, JWT access and refresh tokens |
| `GET /me`, `PATCH /me` | 1 | User | Profile details |
| `GET /me/interest-profile` | 2 | User | Keywords, topics, interest clusters, Bubble Meter |
| `GET /profile/interests`, `PUT /profile/interests`, `PUT` or `DELETE /profile/interests/{node_id}` | 2 | User | Add, boost, mute or forget topics |
| `GET /library`, `POST /library/{paper_id}`, `DELETE /library/{paper_id}` | 2 | User | Saved papers |
| `GET /papers/search?q=&year_from=&year_to=&type=&field=&tag=&keyword=` | 3 | User | Search and filters |
| `GET /papers/{id}`, `GET /papers/{id}/similar` | 3 | User | Paper page |
| `GET /recommendations?strategy=&mode=&explore=&trend=&year_from=&exclude_retracted=` | 4 | User | Top-10 with explanation chips |
| `GET /explanations/{paper_id}?strategy=` | 5 | User | Full evidence, contribution bar, LLM sentence |
| `GET /xai/compare?user_id=` | 5 | Admin or self | All strategies side by side, overlap |
| `GET /trends?level=&top=`, `GET /taxonomy` | 6 | User | Trend series and tree |
| `POST /feedback`, `POST /explanations/{id}/rating`, `POST /tags` | Living dataset | User | Votes, explanation ratings, tags |
| `POST /papers/import` (DOI) | Living dataset | User | Adds a paper via Crossref or OpenAlex |
| `POST /chat` | Assistant | User | Agent conversation |
| `GET /metrics/offline`, `GET /metrics/live` | Evaluation | Admin | Dashboard data |
| `GET /health` | Ops | Public | Liveness check |

**Security**

- JWT: 15-minute access token and 7-day refresh token, signed with HS256 and a secret from `.env`.
- Roles: `researcher` and `admin` (RBAC dependency on each route).
- Passwords hashed with bcrypt; never returned by the API.
- Libraries: PyJWT and the `bcrypt` package directly. python-jose and passlib were planned, but both are barely
  maintained (passlib errors with recent bcrypt releases, python-jose had two CVEs in 2024); the two maintained
  libraries cover exactly what is needed: HS256 tokens with expiry, and salted password hashes.
- Rate limiting with `slowapi`: 60 requests per minute per user, 10 per minute on `/chat` and `/auth/login`.
- CORS restricted to the frontend origin; Pydantic validation on every input; parameterized SQL through SQLAlchemy.
- Secrets only in `.env` (with a committed `.env.example`); the LLM key never reaches the browser.

**Reuse statement for the report:** "J'ai récupéré de mon projet TuniMaqam le module d'authentification JWT avec contrôle d'accès par rôles, le modèle de couche de données PostgreSQL et SQLAlchemy, et la configuration Docker." TuniMaqam was Flask; the auth logic is ported to FastAPI dependencies.

## Frontend

The professor stressed that the frontend must be solid, so it gets 2.5 days of the sprint, a fixed design before coding, and a reusable component kit.

**Design direction: "Annotated preprint", a LaTeX preprint with the notes of a lab notebook**

- EB Garamond for titles and reading text; Inter for controls, tables and numbers.
- White sheets on faint graph paper, journal blue for links and actions, ink red for explanations, and a real dark mode.
- Generous spacing, thin borders, almost no shadows; no generic admin template.
- Inspiration cited in the report: Semantic Scholar (paper cards), Connected Papers (graph view), Elicit (assistant over papers), Linear (polish and speed).

**Stack**

| Need | Choice | Why |
| --- | --- | --- |
| Base | Vite + React + TypeScript | Already known; fast dev server |
| Styling and components | Tailwind CSS + shadcn/ui | Polished, accessible components that AI tools generate well |
| Server data | TanStack Query | Caching, loading and error states handled cleanly |
| Routing | React Router | Protected routes |
| Animation | Framer Motion | Animated re-ordering of the feed |
| Charts | Recharts; Plotly WebGL for the 17k-point map | Simple charts plus a fast scatter |
| Search palette | cmdk | Ctrl+K search anywhere |
| API types | openapi-typescript from FastAPI's OpenAPI schema | A typed client generated from the backend |
| Toasts | sonner | Action feedback |

**Screens and their demo moment**

| Screen | Contents | Demo moment |
| --- | --- | --- |
| Landing and sign-in | Pitch, sign-in, sign-up | First impression |
| Onboarding | Pick fields on the taxonomy, or describe research to the assistant | Cold start live: first recommendations appear instantly |
| Feed | Paper cards with why-chips, mode selector, Focus to Explore slider, trend slider, filters | Moving the slider makes the cards animate into their new order |
| Paper page | Abstract with matched keywords highlighted, contribution bar, LLM sentence, similar papers, citation mini-graph, vote buttons | The "why" laid out |
| Search | Search box, filters, results | Ctrl+K palette |
| Library and profile | Saved papers, interests, interest radar, Bubble Meter, "your contributions" counter | The Bubble Meter |
| XAI Lab | Four strategy columns, cross-highlighting, explanation per strategy, radar chart | Seeing why strategies disagree |
| Insights | Dataset EDA, trends per year, taxonomy sunburst, Research Map (UMAP of all papers), offline metrics, live counters | The Research Map with the user's library and recommendations highlighted |
| Assistant | Side drawer chat with cited paper chips | Grounded answers |

**Quality checklist (what makes it look solid)**

- [ ] Skeleton loaders on every list and chart
- [ ] Empty states with a next action ("No papers yet: pick topics to start")
- [ ] Error states with a retry button
- [ ] Toasts on save, vote and tag actions
- [ ] Protected routes with silent JWT refresh
- [ ] Responsive down to tablet width; dark mode toggle
- [ ] Keyboard navigation and visible focus states
- [ ] Lighthouse report (performance and accessibility) in the report
- [ ] One Playwright end-to-end test: login, get recommendations, open an explanation

**Build order:** design tokens and layout shell, then the component kit (PaperCard, WhyChip, ModeSelector, ExploreSlider, ContributionBar, StatTile, EmptyState), then pages assembled from the kit.

## Living dataset

Every user action is stored with a timestamp, so the portal turns a static snapshot into a growing dataset and adds the time dimension CiteULike-a lacks.

| User action | Stored in | What it adds |
| --- | --- | --- |
| Save or remove a paper | `interactions_portal` | New positive interactions, with time |
| Thumbs up or down, "not interested because" | `feedback` | Explicit negative feedback, which the original data never had |
| Add a tag | `user_tags` | Crowdsourced labels |
| Rate an explanation | `explanation_ratings` | A measure of XAI quality |
| Import a paper by DOI | `papers` (via Crossref or OpenAlex) | New items, embedded at once, recommendable through content methods |
| Click and dwell time | `interactions_portal` | Implicit interest signals |
| Choose interests | `user_interests` | Explicit profile data |

**Rules**

- Portal data stays separate from the frozen offline split, so evaluation numbers remain honest and free of leakage.
- A retraining script (`make retrain`) merges portal saves into the CF training data and rebuilds artifacts; downvoted papers are excluded from that user's future lists immediately.
- The Insights page shows live counters: new interactions, tags, imported papers, explanation ratings.

**Pitch line:** "CiteULike-a is a frozen snapshot. ResearchHub turns it into a living dataset that grows with every researcher who uses it."

## Evaluation and performance

One evaluation harness scores every strategy and every mode on the same frozen test split, at K = 5, 10 and 20, and writes the results the dashboard displays.

**Quality metrics**

| Metric | Question it answers |
| --- | --- |
| Precision@K | What share of the top K was relevant? |
| Recall@K | What share of the user's held-out papers was found? (standard on CiteULike) |
| NDCG@K | Were relevant papers ranked near the top? |
| MAP@K | Average precision across relevant positions |
| MRR | How high was the first relevant paper? |
| Catalog coverage | What share of the 16,980 papers is ever recommended? |
| Intra-list diversity | 1 minus mean pairwise cosine inside each top 10 |
| Novelty | Mean self-information (minus log of popularity) of recommended papers |
| Serendipity (extra) | Relevant papers that a popularity baseline would not have shown |

Extra results that will stand out: an accuracy-vs-diversity curve as the MMR lambda moves from 1 to 0.5, a cold-start table (content vs CF on new papers), and the tag-leakage ablation.

**Final test protocol (run once)**

1. Everything is chosen on VAL, then frozen: ALS parameters (`reports/metrics_val.json`, `als_best`), hybrid weights (`artifacts/hybrid_weights.json`), MMR lambda, k-means topics; the other models have fixed settings.
2. Every core model is refitted on **train + val** with those choices and evaluated on **test**. The user's train and val papers, and their confirmed twins, are excluded from the candidates; cold papers are not candidates in the warm scenario. The refit happens in memory only: the portal keeps serving the train-only artifacts, so the served models are the ones measured on VAL.
3. Warm table: Random, MostPopular, TF-IDF, SPECTER2, ItemKNN, ALS, Hybrid (interest mode), at K = 10 (main), 5 and 20. Cold start on `cold_test`: Random, TF-IDF, SPECTER2, Hybrid, ranking only the 849 cold papers.
4. 95% bootstrap intervals over users (1,000 resamples, seed 42, the same resamples for every strategy). Coverage is not a mean over users, so its interval is shifted to centre on the full-data value.
5. Significance: Hybrid vs each single strategy on per-user NDCG@10, Wilcoxon signed-rank and paired bootstrap, Holm-corrected over the 6 comparisons; effect size = mean difference with its interval, and the rank-biserial correlation.
6. Segments: NDCG@10 by library-size quartile, and on the head (20% most-saved warm papers) vs the tail of the held-out papers, for ALS, TF-IDF and the Hybrid.
7. `python pipeline/evaluate.py --test` writes `reports/TEST_LOCK` (UTC time, git commit) before it reads the test split and refuses to run again without `--force`; forced runs are appended to the lock. `--rehearsal` runs the same code fitted on train and scored on val, and must reproduce the VAL table first.

**Confirmed duplicates.** A flagged pair is confirmed when the normalised titles match (token_sort_ratio >= 90) and the centred SPECTER2 cosine is >= 0.95 (20 pairs). The twin of a paper in the user's library is never recommended, in every strategy, mode and in the API, and offline. A held-out paper that is the twin of a train paper stays relevant, so it is a miss for every strategy alike.

**System metrics**

| Metric | How it is measured |
| --- | --- |
| Response time | p50/p95/p99 of `/recommendations` (interest, diversity, discovery; 200 calls each) and of the engine alone, split into scoring, re-ranking and explanation (`pipeline/benchmark.py engine http`) |
| Throughput | Locust (`loadtest/locustfile.py`): 60% recommendations, 25% paper pages, 15% search; 10/50/100 users; 1 and 4 uvicorn workers; requests/second and p95. The rate limit is off only through `RATE_LIMIT_ENABLED=false` in the benchmark API's own environment |
| Memory | Resident memory of the API at startup and under load; in-memory size of each artifact (`benchmark.py memory`) |
| Scalability | 25/50/75/100% of the users, then of the papers (nested subsets, re-indexed): fit time, scoring latency, model memory, VAL NDCG@10, and the fitted log-log exponent next to the complexity table below |

**Complexity (N = 16,980 papers, d = 768, k = latent factors, C = candidates, K = 10)**

| Operation | Time | Space | Note |
| --- | --- | --- | --- |
| SPECTER2 encoding (offline) | O(N x L^2) per layer, L = 512 tokens | O(N x d), about 52 MB | Done once |
| Brute-force cosine | O(N x d) per query, about 13 million operations | O(N x d) | A few milliseconds |
| FAISS search | Sub-linear per query | Index overhead | Ready for growth |
| TF-IDF scoring | O(nnz of the user vector x postings) | Sparse matrix | Fast |
| Item-KNN scoring | O(library size x 100) | O(N x 100) after pruning; O(N^2) unpruned | Pruning matters |
| ALS training | O(iterations x (nnz x k^2 + (users + items) x k^3)) | O((users + items) x k) | Offline |
| ALS scoring | O(N x k) per user |  |  |
| Hybrid fusion | O(C) | O(C) | C about 600 |
| MMR re-rank | O(K x C) | O(C) |  |

The report puts each theoretical cost next to the measured latency.

## Tech stack and repository structure

The whole project lives in one GitHub repository and starts with one command: `docker compose up`.

| Layer | Technologies |
| --- | --- |
| ML and data | Python 3.11, pandas, scikit-learn, `implicit`, sentence-transformers or `adapters` (SPECTER2), FAISS, numpy, pyarrow |
| Backend | FastAPI, SQLAlchemy 2, Alembic, Pydantic (pydantic-settings), PyJWT, bcrypt, slowapi, psycopg 3, httpx |
| Database | PostgreSQL 16 |
| LLM and agent | Groq or Gemini API (free tier), optional Ollama; optional LangGraph |
| Frontend | Vite, React, TypeScript, Tailwind, shadcn/ui, TanStack Query, Framer Motion, Recharts, Plotly, cmdk |
| Ops | Docker Compose, GitHub Actions (lint and tests on push), Makefile, Locust, Playwright |

```
researchhub/
├── README.md               # pitch, screenshots, quick start, architecture image
├── docker-compose.yml      # db + api + web; in development only db (uvicorn and Vite run locally)
├── .github/workflows/ci.yml # lint, engine tests, frontend checks and build on every push
├── Makefile                # pipeline, retrain, test, loadtest
├── .env.example
├── data/
│   ├── raw/                # CiteULike-a files (git-ignored, download script)
│   ├── enriched/           # OpenAlex cache
│   └── splits/             # frozen train / val / test / cold-start
├── artifacts/              # embeddings, models, taxonomy, metrics_report.json
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_comparison.ipynb
├── engine/                 # shared pure-Python engine (no web code), used by pipeline/ and backend/
│   ├── base.py             # Recommender interface: fit(train), score(user), recommend(user, k)
│   ├── baselines.py        # Random, MostPopular
│   ├── content_tfidf.py    # G1 TF-IDF
│   ├── content_semantic.py # G2 SPECTER2 (+ FAISS index)
│   ├── cf_itemknn.py       # G3a item-KNN
│   ├── cf_als.py           # G3b ALS
│   ├── metrics.py          # offline metrics
│   ├── hybrid.py           # stage 2a: candidate union, min-max, tuned weights, contribution bar
│   ├── topics.py           # pluggable topic tree (k-means now, OpenAlex via RESEARCHHUB_TOPIC_SOURCE)
│   ├── reranker.py         # stage 2b: the 5 modes, filters, trend provider
│   ├── profile.py          # interest profile of a library, Bubble Meter
│   ├── explainer.py        # rule-based 4-step explanation pipeline
│   └── compare.py          # strategy lists + Jaccard overlap for the XAI Lab
├── pipeline/               # scripts that run the engine offline: load_raw, enrich_openalex, split,
│                           # build_embeddings, build_topics, flag_duplicates, build_bubble, evaluate,
│                           # explain_example, seed_db
├── reports/                # metrics_val.json / .csv (offline results read by the dashboard)
├── tests/                  # pytest: split, metrics, reranker, explainer, library scoring
│   └── backend/            # API tests (TestClient) on a separate test database
├── backend/
│   └── app/
│       ├── main.py
│       ├── core/           # config, security (JWT, RBAC), rate limits
│       ├── db/             # models, session, Alembic migrations
│       ├── api/            # auth, profile, papers, recommendations, xai, trends, feedback, chat, metrics
│       ├── services/       # EngineService (artifacts loaded once at startup) and the user's library
│       └── agent/          # tools, rag, llm client
├── frontend/
│   └── src/
│       ├── components/     # PaperCard, WhyChip, ModeSelector, ...
│       ├── pages/          # Onboarding, Feed, Paper, Search, Profile, XaiLab, Insights
│       ├── api/            # generated typed client
│       └── lib/
├── loadtest/locustfile.py
└── docs/                   # report PDF, diagrams, screenshots, why-cards
```

## Build sprint

The project is built in one AI-assisted sprint of 7 days, plus 2 days for the report and video, all finished before exams start on 6 January. The submission deadline (15 January) is the last exam day, so nothing can be left for that week.

| Day | Build | Done when |
| --- | --- | --- |
| 1 | Repo skeleton, data loading, EDA notebook, split, OpenAlex enrichment started in the background | Split frozen; EDA confirms missing years, authors and the tag leakage |
| 2 | TF-IDF, SPECTER2 embeddings, item-KNN, ALS, evaluation harness | First metrics table for 4 strategies |
| 3 | Hybrid tuning, re-ranker (5 modes), taxonomy and trends, Bubble Meter, rule explainer | Every mode evaluated; explanations generated for any user |
| 4 | FastAPI, auth ported from TuniMaqam, PostgreSQL seed, all endpoints, latency logging | Swagger shows every endpoint working with real data |
| 5 | Frontend shell, design tokens, component kit, onboarding, feed with sliders | Live feed re-orders when the slider moves |
| 6 | Paper page, search, profile, XAI Lab, Insights dashboard | All screens connected to the API |
| 7 | Assistant (agent + RAG), Docker Compose, README, tests, Locust and scalability runs, bug fixes | `docker compose up` runs everything on a clean machine |
| +1 | 15-page report drafted from the repo, diagrams, screenshots | Report PDF in `docs/` |
| +2 | 10-minute demo video, Drive upload, final GitHub push | Link and repository ready to send |

**Scope tiers**

| Tier | Content |
| --- | --- |
| Must | All 6 modules, 5 algorithms, 5 modes, rule explanations and contribution bars, every spec metric, JWT API, Portal, XAI Lab, Insights, Docker, report, video |
| Should | OpenAlex enrichment (needed by Module 6, so it runs on day 1), taxonomy, Bubble Meter, assistant with RAG, feedback loop, Locust and scalability tests |
| Bonus | SHAP with LightGBM, citation-graph strategy, token attribution, venue and retraction badges, BERTopic check, LangGraph |
| Future work (report only) | Ontology, plagiarism detection, labs and grants portal, LightGCN, scheduled retraining, Redis cache |

**Working method:** build with Claude Code stage by stage, paste output and errors back for explanation, and commit at the end of each stage. Each evening produces the day's why-cards (see Deliverables).

## Deliverables

Four things are sent by 15 January: the GitHub repository, a 15-page technical report, a 10-minute demo video on Drive, and the defense preparation behind them.

**Report outline (15 pages)**

| Section | Pages |
| --- | --- |
| 1. Context, business problem, ResearchHub Tunisie | 1 |
| 2. Étude de l'existant and what was reused | 1.5 |
| 3. Dataset, EDA, enrichment and leakage | 1.5 |
| 4. Architecture: component diagram and agent orchestration diagram | 1.5 |
| 5. Recommendation strategies and model choices | 2 |
| 6. Embedding pipeline: tokenization, encoding, matching | 1 |
| 7. Advanced modes, taxonomy and trends | 1.5 |
| 8. Explainability and XAI Lab | 1.5 |
| 9. Assistant: agent and RAG | 0.5 |
| 10. Results: quality metrics, trade-off curve, cold start | 1.5 |
| 11. Performance and complexity | 1 |
| 12. Living dataset, security, frontend | 0.5 |
| 13. Limits, future work, sources | 0.5 |

**Demo video (10 minutes)**

| Time | Segment |
| --- | --- |
| 0:00 to 1:00 | Problem and pitch |
| 1:00 to 2:00 | Architecture diagram |
| 2:00 to 3:30 | Sign-up, onboarding, cold-start recommendations |
| 3:30 to 5:00 | Feed: modes, sliders, filters, cards re-ordering |
| 5:00 to 6:00 | Paper page and its explanation |
| 6:00 to 7:30 | XAI Lab: four strategies compared |
| 7:30 to 8:30 | Insights: trends, Research Map, Bubble Meter, metrics |
| 8:30 to 9:30 | Assistant with cited answers |
| 9:30 to 10:00 | Living dataset counter and closing line |

**GitHub:** clear README (pitch, screenshot, architecture image, quick start), meaningful commit history, `.env.example`, data download script, no secrets or raw data committed, the report PDF and diagrams in `docs/`.

**Defense kit:** after each build day, a short why-card per decision: the choice, the alternative rejected, the professor's likely question and the answer. About 40 cards by the end. From 15 to 18 January, revision is the report plus the cards, then a run-through of the demo.

Likely questions to prepare:

- Why Recall and NDCG and not RMSE?
- Where could data leak, and how did you prevent it?
- Why SPECTER2 and not BERT?
- How does the hybrid weigh each strategy, and how did you choose the weights?
- What does a trend mean in a dataset with no dates?
- How is an explanation guaranteed to be truthful?
- What did you take from existing work, and what is yours?
- What happens when the dataset grows ten times?

## Étude de l'existant and business angle

No existing platform lets a researcher compare recommendation strategies with their explanations and control the trade-offs; that is ResearchHub's gap to fill, with a Tunisian community angle on top.

| Platform or source | What it does | What ResearchHub takes | What ResearchHub adds |
| --- | --- | --- | --- |
| Google Scholar | Search, citation counts, alerts | Search and citation display | Explanations and user control |
| Semantic Scholar | Research feeds, TLDRs, SPECTER embeddings | Paper card layout; the SPECTER model family | Strategy comparison, modes |
| ResearchGate | Profiles, social network of researchers | Profile and community ideas | Recommendation transparency |
| Connected Papers | Citation graph of related papers | Graph view on the paper page | Personalization |
| arXiv-sanity (Karpathy) | TF-IDF recommendations | The TF-IDF baseline approach | Hybrid and DL |
| Elicit and Consensus | LLM answers over papers | Assistant with cited answers | Grounding in the recommender's own evidence |
| Mendeley | Library-based suggestions | The library-first profile | Discovery and diversity modes |
| Microsoft Recommenders, RecBole, Cornac (GitHub) | Reference implementations | Metric definitions, baselines; Cornac ships a CiteULike-a loader | A full product around the models |
| Kaggle recommender notebooks | Worked examples | Evaluation patterns | Explainability layer |

The report credits each source explicitly, as the professor asked ("I got this from here and there").

**Business angle: ResearchHub Tunisie**

- Value proposition: help Tunisian PhD students and researchers find the right papers, see why, and step outside their field.
- Users: PhD students, supervisors, research labs, universities.
- Community: researcher matching ("researchers like you") and communities per taxonomy field.
- Model: free for researchers; paid institutional plan for universities (lab analytics, trend reports).
- KPIs: save rate, explanation helpfulness, reading diversity (Bubble Meter), weekly active researchers.
- Bonus idea: link trending fields to open grant calls (Tunisia is associated with Horizon Europe) and to Tunisian labs working in each field.

## Risks and mitigations

The biggest risk is time: everything must be finished before 6 January, so each risk has a fallback that keeps the Must tier intact.

| Risk | Fallback |
| --- | --- |
| OpenAlex match rate is low | Report the rate; use the matched subset for trends; keep TF-IDF keywords and BERTopic clusters as the topic source |
| SPECTER2 encoding is slow on a laptop CPU | Run it once in Google Colab (free GPU) and download the `.npy` file; or use all-MiniLM-L6-v2 and say why |
| Low absolute metric values | Normal on a 99.78% sparse dataset; compare strategies relative to a popularity baseline and to published CiteULike-a results |
| LLM API limits or outage | Rule-based explanations still work alone; the assistant shows a clear "unavailable" state; Ollama fallback |
| Frontend takes longer than planned | Build the Feed, Paper page and XAI Lab first; Insights can reuse charts from the EDA notebook |
| Docker issues on the demo machine | Record the video from a working run; keep a local `make dev` path |
| Questions on AI-written code | Why-cards every day; reread before 18 January; never ship a part you cannot explain |
| Sprint slips past 5 January | Cut from the Bonus tier first, then the assistant; never cut evaluation or explanations |
