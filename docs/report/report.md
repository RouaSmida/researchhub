# ResearchHub: An Explainable Hybrid Recommender for Research Papers

**Technical report — IT430 Machine Learning, Tunis Business School**
**Author:** Roua Smida · **Supervisor:** Pr. Montassar Ben Messaoud · **Date:** January 2027

---

## Abstract

Researchers face a growing volume of publications, and most recommendation tools tell them *what* to read without saying *why*, while keeping them inside the topics they already know. ResearchHub is a research paper recommender built on the CiteULike-a dataset (5,551 researchers, 16,980 papers, 204,986 bookmarks). I implemented and compared content-based filtering (TF-IDF and SPECTER2 transformer embeddings), collaborative filtering (item-KNN and ALS matrix factorization) and a hybrid that combines them. On a held-out test set evaluated once, the hybrid reaches NDCG@10 = 0.263 (95% CI 0.255–0.271), a significant improvement of +8% (+0.019 NDCG@10, 95% CI +0.016 to +0.021) over the best single model. Every recommendation is explained with rule-based evidence, and five advanced strategies (interest, diversity, discovery, trend and cold-start) extend the core engine. The system is served through a secured FastAPI backend and a React interface, and responds in 46 ms at the median.

**Keywords:** recommender systems · explainability · hybrid filtering · transformer embeddings · research discovery

---

## 1. Introduction and problem definition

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

## 2. Related work and existing solutions

### 2.1 Existing platforms
**Table 1.** Existing platforms and what ResearchHub takes from and adds to them

| Platform | What it does | What I took from it | What ResearchHub adds |
|---|---|---|---|
| Google Scholar | Search, citation counts, alerts | Search and citation display | Explanations and user control |
| Semantic Scholar | Research feeds, TLDRs, SPECTER embeddings | Paper card layout; the SPECTER model family | Strategy comparison, modes |
| ResearchGate | Profiles, social network of researchers | Profile and community ideas | Recommendation transparency |
| Connected Papers | Citation graph of related papers | Related papers through citation links (a list on the paper page) | Personalization |
| arXiv-sanity (Karpathy) | TF-IDF recommendations | The TF-IDF baseline approach | Hybrid and DL |
| Elicit and Consensus | LLM answers over papers | The idea of answers grounded in cited papers (planned assistant, §11) | Grounding in the recommender's own evidence |
| Mendeley | Library-based suggestions | The library-first profile | Discovery and diversity modes |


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

## 3. Dataset description and exploratory analysis

### 3.1 Files and structure
**Table 2.** Files of CiteULike-a (all .dat files: ASCII, CRLF line endings, no final newline)

| File | Content | Format notes |
|---|---|---|
| users.dat | The library of each user (line i = user i) | First number = count, then that many 0-based paper ids |
| raw-data.csv | Title and abstract of each paper | Columns doc.id, title, citeulike.id, raw.title, raw.abstract; doc.id is 1-based (paper_id = doc.id − 1); overlong NUL bytes, invalid bytes and mojibake |
| tags.dat | Tag vocabulary | One tag per line; tag_id = 0-based line number |
| item-tag.dat | Tags of each paper | Count-prefixed, 0-based tag ids; aggregated over all users |
| citations.dat | Citation links of each paper | Count-prefixed; symmetric (each link listed from both ends), 96 self-loops, so links are undirected |
| mult.dat, vocabulary.dat | Bag of words per paper, word list | Not used: I build my own text features from raw titles and abstracts |


### 3.2 Size and sparsity
**Table 3.** Size and sparsity of CiteULike-a, observed after loading vs published

| Quantity | Observed | Published |
|---|---|---|
| Users | 5,551 | 5,551 |
| Papers | 16,980 | 16,980 |
| User–paper interactions | 204,986 | 204,986 |
| Tags (vocabulary) | 46,391 | 46,391 |
| Item–tag assignments | 239,253 | – |
| Citation links | 44,661 undirected links | 44,709 |
| Matrix cells (users × papers) | 94,255,980 | – |
| Density / sparsity | 0.2175% / 99.78% | – |
| Mean papers per user / users per paper | 36.9 / 12.1 | – |


The citation count differs from the published 44,709: `citations.dat` lists each link in both directions with 96 self-loops, giving 44,661 distinct undirected links.

### 3.3 Distribution of publications across users
![Figure 1. Library size per researcher (log scale)](../figures/eda_b_library_size_per_user.png)

*Figure 1. Library size per researcher (log scale)*

The median library holds 22 papers and the largest 403 (the minimum is 10, a filter applied by the dataset authors); 46.5% of researchers have 20 papers or fewer.

### 3.4 Paper popularity
![Figure 2. Popularity long tail (log–log)](../figures/eda_c_paper_popularity_long_tail.png)

*Figure 2. Popularity long tail (log–log)*

The top 1% of papers (170) hold 7.4% of all saves, the top 10% (1,698) hold 31.0% and the top 20% (3,396) hold 45.3%; the median paper has 9 readers and the most saved one 321. The tail is moderate because the dataset was pre-filtered; this is why novelty and coverage are reported next to accuracy.

### 3.5 Topics and keywords
![Figure 3. Most frequent TF-IDF keywords vs most frequent user tags](../figures/eda_l_keywords_vs_tags.png)

*Figure 3. Most frequent TF-IDF keywords vs most frequent user tags*

58.8% of the 46,390 tags in use appear on a single paper, 3,461 papers (20.4%) have no tag at all, and near-duplicate tags such as *network* / *networks* and *genome* / *genomics* are separate entries. Only 9 of the 25 most frequent keywords are also among the 25 most frequent tags.

### 3.6 Missing values, duplicates and data quality
**Table 4.** Missing values per field (16,980 papers)

| Field | Papers missing | % missing |
|---|---|---|
| Title | 0 | 0.00 |
| Abstract | 0 | 0.00 |
| Tags (at least one) | 3,461 | 20.38 |
| Citations (at least one link) | 5,299 | 31.21 |
| Readers (at least one) | 0 | 0.00 |
| Year, authors, venue, document type | 16,980 | 100.00 (absent from CiteULike-a) |
| OpenAlex match (§4.3) | 487 | 2.87 |
| Publication year (OpenAlex) | 508 | 2.99 |
| Authors (OpenAlex) | 606 | 3.57 |
| Venue and venue type (OpenAlex) | 1,032 | 6.08 |
| Document type (OpenAlex) | 487 | 2.87 |
| Subfield (OpenAlex) | 496 | 2.92 |
| DOI (OpenAlex) | 1,571 | 9.25 |
| References (OpenAlex) | 1,901 | 11.20 |

Findings:
- **No year, author, venue or timestamp** in any file (confirmed). This blocks a temporal split and true trend analysis, and motivates enrichment (§4.3).
- **Corrupted text:** 40,984 overlong NUL byte pairs were removed from `raw-data.csv`, ftfy repaired the encoding of 1,160 papers, and HTML tags or entities were removed from 848 papers.
- **Duplicates:** 69 pairs covering 138 papers are flagged (8 with the same title, 27 with the same abstract, 58 near-duplicates with centred SPECTER2 cosine ≥ 0.95; a pair can carry several signals). 20 pairs (40 papers) are confirmed (title token_sort_ratio ≥ 90 and cosine ≥ 0.95). There are 0 duplicate user–paper interactions. A true duplicate: "A scalable content-addressable network" / "A Scalable Content Addressable Network" (title ratio 100, cosine 0.978, confirmed). False alarms: "Measuring online information seeking context, Part 1" / "Part 2" (cosine 0.958, title ratio 73, not confirmed), and papers 1280 and 10537, two different papers that carry the same abstract by mistake (title ratio 42). 
- **Tag leakage:** tags are aggregated over all users, including those who will hold the test interactions, and tag count correlates with popularity (Spearman 0.20).

---

## 4. Preprocessing and feature engineering

### 4.1 Text cleaning
ftfy for encoding errors (with a custom rule for mojibake hidden behind BibTeX escapes), removal of HTML tags and entities, brace markup removed. Paper ids never change, and a test checks that the split files stay byte-identical after cleaning. Papers changed per step (title or abstract; a paper can be changed by several steps): invalid bytes removed 70, ftfy encoding repair 1,160, BibTeX brace markup 2,322, HTML tags and entities 848, whitespace normalisation 2,965.

### 4.2 Decisions on data issues
**Table 5.** Decisions on data issues

| Issue | Decision | Justification |
|---|---|---|
| Tags leak test information | Content models use title + abstract only; tags kept for display and one ablation | The files do not record which user gave each tag, so tags cannot be rebuilt from training data. Ablation: validation NDCG@10 0.0975 with tags vs 0.0776 without, a gain that is optimistic by construction |
| Undirected citations | Stored as undirected pairs; direction recovered from OpenAlex where possible | OpenAlex references give 119,039 directed links between dataset papers. 38,239 of the 44,661 CiteULike-a links (85.6%) get a direction (138 point both ways) and 80,546 pairs are new; explanations use the union and say *cites* or *cited by* when the direction is known |
| Duplicate papers | Keep and flag; never recommend the confirmed twin of a saved paper | Merging would change ids and the frozen split; only 2 of 19,600 validation pairs (0.01%) and 11 of 38,959 test pairs (0.03%) are the twin of a paper the user already has |

### 4.3 Enrichment with OpenAlex
Each paper is matched to OpenAlex by title (batched title search, fuzzy matching with token_sort_ratio ≥ 90 or a strict subtitle rule), within the free daily budget of the API key. A second pass retried the 498 titles still unmatched (11 recovered). Final result: 16,493 of 16,980 papers matched (97.1%): 15,698 by the main fuzzy rule, 36 by the subtitle rule and 759 by a per-title fallback search; 487 (2.9%) stay unmatched. Matched papers bring a publication year (16,472 papers; 1748–2026, median 2005), authors (16,374 papers, 41,122 distinct OpenAlex authors), a venue (15,948), a document type (articles 10,852, conference papers 2,375, reviews 1,659, books 877) and a primary topic (16,484) in the OpenAlex taxonomy; the data covers 4 domains, 24 fields, 197 subfields and 1,189 topics. No paper is retracted. 41 OpenAlex works are matched by more than one CiteULike-a paper, in line with the duplicates of §3.6.

**Topics.** A paper's topic is its OpenAlex subfield (197) and the topic's parent is the field (24). The 496 papers without an OpenAlex topic take the most common subfield of their 10 nearest centred-SPECTER2 neighbours (marked *inferred*; this rule recovers the true subfield of 77.1% of papers that have one, leave-one-out). OpenAlex is the default topic provider; the k-means topics (60 topics in 12 groups, built on SPECTER2) remain selectable. `seed_db.py` loads all of this into PostgreSQL (Alembic migration, idempotent): metadata columns, the authors with their order, the domain → field → subfield → topic tree and the directed citations.

### 4.4 Split protocol
- Cold-start set: 5% of papers (seed 42), all their interactions held out.
- Remaining interactions, per user: 70% train / 10% validation / 20% test, with at least one validation and one test item per user.
**Table 6.** Split summary

| Split | Interactions | Users | Distinct papers |
|---|---|---|---|
| Train | 136,167 | 5,551 | 16,041 |
| Validation | 19,600 | 5,551 | 10,111 |
| Test | 38,959 | 5,551 | 13,553 |
| Cold test (849 cold papers) | 10,260 | 3,856 | 849 |
| Total | 204,986 | 5,551 | 16,980 |

Tests guarantee: no pair in two splits, no cold paper outside cold_test, every user in train, validation and test, identical files on rerun. A temporal split, preferred by the brief when timestamps exist, is impossible here because CiteULike-a has no save timestamps.

### 4.5 Text representations
- **TF-IDF:** title + abstract, unigrams and bigrams, English stop words, sublinear term frequency, 50,000 terms (the max_features cap; min_df = 2).
- **SPECTER2:** title [SEP] abstract, WordPiece tokenization from the SciBERT vocabulary, truncation at 512 tokens (420 papers, 2.5%, exceed 512 tokens), [CLS] vector of 768 dimensions with the proximity adapter. Encoding all 16,980 papers took about 40 minutes on CPU (the script's benchmark had projected 38 minutes); it runs once, offline.
- **Anisotropy correction:** raw SPECTER2 vectors all point in a similar direction (two random papers have cosine 0.816 on average, over 19,999 random pairs). Mean-centring the vectors brings random pairs to ≈ 0 (0.001), which makes similarity thresholds and diversity measures meaningful. The "similar paper" rule threshold (0.60) was calibrated on the data rather than taken from a textbook.

---

## 5. Recommendation algorithms

All scorers share one interface (fit on train, score a user, recommend Top-K excluding seen papers) and live in one package (`engine/`) used by both the evaluation pipeline and the API.

### 5.1 Baselines
Random and MostPopular (popularity computed on train only).

### 5.2 Content-based filtering
- **TF-IDF + cosine.** User profile = mean of the TF-IDF vectors of the user's papers; candidates ranked by cosine similarity. Strength: exact matching of rare, niche vocabulary (gene names, acronyms). Limit: no notion of synonyms.
- **SPECTER2 + cosine, multi-interest profile.** k-means on the user's own embeddings (k = min(4, 1 + n/15)) gives several interest centroids; a paper's score is its best cosine to any centroid, so a researcher with two subjects is not averaged into neither. On validation, the multi-interest profile beats a plain mean profile: NDCG@10 0.059 vs 0.053, Recall@10 0.093 vs 0.087, ILD 0.074 vs 0.071 over all 5,551 users. The gain is concentrated where the two profiles actually differ, the 2,803 users with at least 15 train papers (below 15 the multi-interest profile is the mean): NDCG@10 0.056 vs 0.046 (+22%), Recall@10 0.070 vs 0.058, ILD 0.077 vs 0.070.
- **Why SPECTER2 over BERT or RoBERTa:** general-purpose models are trained on non-scientific text and give weak sentence embeddings without fine-tuning; SciBERT has a scientific vocabulary but is not trained to compare documents; SPECTER2 adds citation-based contrastive training, which matches how researchers define "related".

### 5.3 Collaborative filtering
- **Item-KNN:** cosine similarity between papers over the user–paper matrix, pruned to the 100 nearest neighbours; a paper's score is the sum of its similarities to the user's papers.
- **ALS (implicit feedback):** 256 factors, alpha = 80, regularization = 0.01, 20 iterations. Because 256 factors was the largest value of the grid, I extended it to 384 and 512 factors, which added only +0.0036 and +0.0025 NDCG@10 (below the 0.005 threshold I set): diminishing returns, so the smaller model is kept. Alpha and regularization remain at the edge of the grid.

### 5.4 Hybrid
Two-stage design: the four generators each propose their top 200 candidates; scores are min-max normalized per user and combined linearly, with weights tuned on validation by grid search for NDCG@10: TF-IDF 0.1, SPECTER2 0.1, item-KNN 0.1, ALS 0.7. Each weighted component is kept and shown to the user as the contribution bar, so the hybrid is explainable by construction. For new users, TF-IDF, SPECTER2 and item-KNN work directly from a library, and ALS folds in the user by solving one least-squares problem against fixed item factors.

### 5.5 Computational complexity
**Table 7.** Complexity per operation (N = 16,980 papers, d = 768, k = 256 factors, K = 10): theory from the plan, measured on the full data, and the fitted exponent b (cost ∝ size^b) when papers / users grow

| Operation | Time (theory) | Space (theory) | Measured | Exponent b (papers / users) |
|---|---|---|---|---|
| SPECTER2 encoding (offline) | O(N × L²) per layer, L = 512 | O(N × d): 49.7 MB | ≈ 40 min on CPU, once (projected 38 min) | – |
| SPECTER2 scoring (brute-force cosine) | O(N × d) per query | O(N × d) | 7.8 ms / user | 1.24 / 0.08 |
| FAISS search | Sub-linear per query | Index 49.7 MB | Not benchmarked (used for similar papers) | – |
| TF-IDF scoring | O(nnz of user vector × postings) | Sparse: 90.1 MB | 1.9 ms / user | 1.10 / 0.12 |
| Item-KNN fit | Sparse item–item product, O(N²) in the worst case | O(N × 100) after pruning | 0.33 s | 1.61 / 0.57 |
| Item-KNN scoring | O(library × 100) | 11.5 MB | 0.27 ms / user | 0.19 / 0.07 |
| ALS training | O(it × (nnz × k² + (U + N) × k³)) | O((U + N) × k): 22.0 MB | 2.2 s (all cores) | 0.44 / 0.15 |
| ALS scoring | O(N × k) per user | – | 1.2 ms / user | 1.07 / 0.05 |
| Hybrid (4 generators + fusion O(C)) | O(C) for the fusion | O(C) | 10.5 ms / user | 1.06 / 0.02 |
| MMR re-rank | O(K × C) | O(C) | 0.7 ms (p50, diversity mode) | – |


---

## 6. Experimental protocol and evaluation metrics

- **Tuning on validation only** (ALS grid, hybrid weights, MMR λ, thresholds).
- **One final test run.** Every core model is refit with its chosen hyperparameters on train + validation and evaluated on test; candidates exclude the user's train and validation items. A lock file refuses a second run. A rehearsal on validation reproduced all 238 validation values exactly before the test run.
- **Metrics (K = 10, also 5 and 20):** Precision@K, Recall@K, NDCG@K, MAP@K, MRR, HitRate; catalog coverage; intra-list diversity (1 − mean pairwise cosine of the raw SPECTER2 vectors); novelty (mean −log2 popularity); serendipity (relevant items not in MostPopular's top 50 for that user). Short formulas, per user with relevant set R and rel_r = 1 if the paper at rank r is in R: NDCG@K = DCG@K / IDCG@K with DCG@K = Σ_{r≤K} rel_r / log2(r + 1) and IDCG@K the DCG of a perfect ranking of min(|R|, K) relevant papers; MAP@K = (1 / min(|R|, K)) Σ_{r≤K} P@r · rel_r. Both are averaged over users.
- **Uncertainty:** 95% bootstrap confidence intervals over users (1,000 resamples).
- **Significance:** paired Wilcoxon signed-rank test and paired bootstrap on per-user NDCG@10, Holm correction for multiple comparisons, effect size (mean difference, rank-biserial correlation).
- **Cold start:** ranking restricted to the 849 cold papers.
- **System metrics:** response time (p50/p95/p99), throughput (Locust load test), memory (resident memory and artifact sizes), scalability (subsampling users and papers at 25/50/75/100%).

---

## 7. Results and comparative analysis

### 7.1 Validation results and model selection
Every choice (hyper-parameters, hybrid weights, λ) was made on validation, where the hybrid is also the best strategy (NDCG@10 0.161 vs 0.151 for ALS). The full validation table, with all ten metrics, is Table 18 in Appendix C.


### 7.2 Final test results
**Table 8.** Final test results, warm users, K = 10, over 5,551 users (models refitted on train + validation; all ten metrics with intervals in Table 19, Appendix C)

| Strategy | NDCG@10 [95% CI] | R@10 [95% CI] | MAP@10 | Coverage | Novelty |
|---|---|---|---|---|---|
| Random | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.000 | 0.968 | 9.32 |
| MostPopular | 0.013 [0.012, 0.015] | 0.013 [0.011, 0.015] | 0.006 | 0.001 | 5.15 |
| TF-IDF | 0.112 [0.107, 0.116] | 0.129 [0.124, 0.134] | 0.061 | 0.570 | 9.07 |
| SPECTER2 | 0.082 [0.078, 0.086] | 0.097 [0.092, 0.102] | 0.042 | 0.386 | 8.87 |
| Item-KNN | 0.187 [0.180, 0.194] | 0.180 [0.174, 0.187] | 0.126 | 0.675 | 9.14 |
| ALS | 0.244 [0.237, 0.252] | 0.244 [0.236, 0.251] | 0.167 | 0.696 | 8.46 |
| **Hybrid** | 0.263 [0.255, 0.271] | 0.259 [0.251, 0.266] | 0.180 | 0.725 | 8.55 |

![Figure 4. Test NDCG@10 with 95% confidence intervals](../figures/final_test_main.png)

*Figure 4. Test NDCG@10 with 95% confidence intervals*


Reading: The hybrid is the best strategy on every accuracy metric (NDCG@10 0.263, Recall@10 0.259, P@10 0.153, MAP@10 0.180, MRR 0.388). ALS is the best single model (NDCG@10 0.244), followed by item-KNN (0.187). Among the collaborative models, ALS also has the higher catalogue coverage (0.696 vs 0.675 for item-KNN), and the hybrid covers the most (0.725). TF-IDF (0.112) is above SPECTER2 (0.082): exact matching of rare, niche vocabulary pays off on this dataset, while SPECTER2 is used without fine-tuning on CiteULike-a. Test values are higher than validation values (hybrid 0.161 on validation) because the test split holds about 7.0 papers per user against 3.5 in validation, and because the models are refitted on train + validation; the ranking of the seven strategies is the same as on validation.

### 7.3 Significance
**Table 9.** Hybrid minus each single strategy, per-user NDCG@10 on test (Holm correction over 6 comparisons; with 1,000 resamples the smallest possible bootstrap p is 0.002, i.e. 0.012 after Holm)

| Comparison | Mean difference [95% CI] | Relative | Wilcoxon p (Holm) | Bootstrap p (Holm) | Rank-biserial | Wins / ties / losses |
|---|---|---|---|---|---|---|
| Hybrid vs Random | +0.262 [+0.254, +0.270] | +41514% | < 1e-300 | 0.012 | 1.00 | 3,572 / 1,974 / 5 |
| Hybrid vs MostPopular | +0.250 [+0.242, +0.258] | +1926% | < 1e-300 | 0.012 | 0.96 | 3,508 / 1,898 / 145 |
| Hybrid vs TF-IDF | +0.151 [+0.144, +0.159] | +135% | 4.9e-290 | 0.012 | 0.67 | 3,019 / 1,653 / 879 |
| Hybrid vs SPECTER2 | +0.180 [+0.173, +0.188] | +219% | < 1e-300 | 0.012 | 0.78 | 3,179 / 1,691 / 681 |
| Hybrid vs ItemKNN | +0.076 [+0.071, +0.081] | +41% | 1.3e-186 | 0.012 | 0.57 | 2,553 / 2,026 / 972 |
| Hybrid vs ALS | +0.019 [+0.016, +0.021] | +8% | 3.8e-59 | 0.012 | 0.34 | 1,906 / 2,582 / 1,063 |

The gain over ALS is real but moderate (+8%, rank-biserial 0.34), which a bare p-value would hide.

### 7.4 Cold-start papers
**Table 10.** Cold-start papers: 3,856 users rank only the 849 cold papers (test run, mean [95% CI])

| Strategy | Recall@10 | NDCG@10 |
|---|---|---|
| Random | 0.012 [0.010, 0.015] | 0.007 [0.006, 0.009] |
| TF-IDF | 0.477 [0.464, 0.491] | 0.355 [0.344, 0.365] |
| SPECTER2 | 0.425 [0.413, 0.437] | 0.298 [0.288, 0.308] |
| Hybrid | 0.519 [0.507, 0.532] | 0.383 [0.372, 0.394] |


 Collaborative methods cannot score papers nobody has saved; the hybrid still beats each content model alone. Caveat: the cold_test interactions already appeared in a validation-stage table, although they were never used for tuning.

### 7.5 Where each approach is strongest
![Figure 5. NDCG@10 by library size and by item popularity](../figures/final_segments.png)

*Figure 5. NDCG@10 by library size and by item popularity*

Collaborative filtering improves with larger libraries and leans towards popular papers; content-based filtering does the opposite. The hybrid gains most where ALS is weakest: +9% on the smallest libraries (NDCG@10 0.219 vs 0.201, 6–10 papers) and +15% on tail papers (0.175 vs 0.152), while the two are equal on head papers (0.229 vs 0.228).

### 7.6 Accuracy vs diversity
![Figure 6. MMR trade-off: NDCG@10 vs intra-list diversity and coverage](../figures/model_mmr_tradeoff.png)

*Figure 6. MMR trade-off: NDCG@10 vs intra-list diversity and coverage*

On validation, λ = 0.7 raises intra-list diversity from 0.124 to 0.129 and coverage from 0.721 to 0.739 compared with λ = 1.0, at no accuracy cost (NDCG@10 0.1475 vs 0.1470). The accuracy cost of the diversity mode comes from the 3-per-topic cap: at λ = 1.0 the mode reaches NDCG@10 0.147 against 0.161 for the plain hybrid, while intra-list diversity rises from 0.108 to 0.124.

**OpenAlex subfields vs k-means topics.** The reranker uses topics in three places (the 3-per-topic cap, discovery's sibling topics, and the "outside your top topics" measure), so I ran the same validation experiments with both topic providers.

**Table 11.** Topic provider comparison (validation; k-means: 60 topics in 12 groups; OpenAlex: 197 subfields in 24 fields; `pipeline/evaluate_openalex.py`)

| Mode | Metric | k-means | OpenAlex |
|---|---|---|---|
| Interest | Outside the user's top topics | 19.1% | 19.3% |
| Diversity, λ = 1.0 | NDCG@10 | 0.1470 | 0.1457 |
| Diversity, λ = 0.7 | NDCG@10 | 0.1475 | 0.1459 |
| Diversity, λ = 0.7 | ILD / coverage | 0.129 / 0.739 | 0.128 / 0.716 |
| Discovery | NDCG@10 | 0.0435 | 0.0391 |
| Discovery | Outside top topics / novelty (bits) | 98.8% / 8.89 | 96.8% / 9.08 |
| Cold start A (picked topics) | NDCG@10 / coverage | 0.0102 / 0.035 | 0.0089 / 0.040 |

The two taxonomies give almost the same trade-off: NDCG@10 differs by at most 0.002 along the whole MMR curve, and k-means keeps a slightly higher coverage (0.739 vs 0.716 at λ = 0.7). Discovery with OpenAlex gives slightly less accuracy but more novelty and diversity. I still make OpenAlex the default, because its topics have human names that explanations can quote, it is external to the models (k-means topics are fitted on the same SPECTER2 vectors that the MMR uses), and it carries the publication years needed for trends. The k-means values of this table reproduce the earlier validation numbers exactly, which shows that only the topic assignment changed. Notebook `03_taxonomy_trends.ipynb` plots both MMR curves.

### 7.7 System performance
Over the interest, diversity and discovery modes, the engine answers in 18–23 ms at the median (p95 35–38 ms) and the HTTP API in 46 ms (p95 75–79 ms, one worker; Table 20, Appendix C).

Under a Locust load test (Table 21, Appendix C), the single-worker configuration collapses at 100 concurrent users (requests hold database connections while waiting for the CPU until the pool times out); four workers with a bounded connection budget serve 87.5 requests per second at 100 users in Docker (89.0 on the development server) with no errors. The loaded model artifacts take 274 MB and an API worker 721 MB of resident memory at start-up (Table 22, Appendix C).

![Figure 7. Scalability: scoring time and quality vs share of users and papers](../figures/final_scalability.png)

*Figure 7. Scalability: scoring time and quality vs share of users and papers*

Scoring time per user is independent of the number of users and grows linearly with the catalogue, as predicted. Quality tells a second story: with a quarter of the users, ALS drops from 0.165 to 0.075 validation NDCG@10 (up to 1,000 validation users), while TF-IDF stays stable (between 0.072 and 0.083). Collaborative filtering needs a community; content does not — the case for the hybrid.

### 7.8 Which approach is strongest, by criterion
**Table 12.** The strongest approach by criterion (test results; speed from the scalability run on the full data)

| Criterion | Strongest | Why |
|---|---|---|
| Accuracy (warm users) | Hybrid | Best on every accuracy metric (NDCG@10 0.263); significantly above every single model |
| Best single model | ALS | NDCG@10 0.244; learns the co-saving patterns of the whole community |
| New papers | Hybrid / TF-IDF | CF cannot score unseen items |
| Coverage | Hybrid / ALS | 0.725 and 0.696 of the warm papers appear in some top-10 (item-KNN 0.675) |
| Novelty | ItemKNN / TF-IDF | 9.14 and 9.07 bits vs 8.46 for ALS: less popularity bias |
| Speed | ItemKNN | 0.27 ms scoring per user vs 1.2 (ALS), 1.9 (TF-IDF) and 7.8 (SPECTER2) |

---

## 8. Explainability

### 8.1 The four-step workflow
1. **Generate** recommendations with the chosen strategy and mode.
2. **Identify common characteristics** between each candidate and the user's library: shared TF-IDF keywords, nearest library paper in embedding space, co-saving researchers, citation links, shared authors, topic popularity among similar researchers, topic trend.
3. **Generate explanations** with predefined rules.
4. **Display** each paper with its sentences, its evidence and its contribution bar.

### 8.2 Rules and how often they fire
**Table 13.** Explanation rules and their firing rate over 300 random users × top-10 (3,000 recommendations, interest mode; `pipeline/explain_example.py`)

| Rule | Condition | Example sentence | Firing rate |
|---|---|---|---|
| keywords | Top TF-IDF terms of the paper shared with ≥ 2 library papers | "Shares the keywords game design, game, prototyping with 9 papers in your library" | 88.4% |
| similar_paper | Highest centred SPECTER2 cosine with a library paper ≥ 0.60 | "Very close to “Rules of Play : Game Design Fundamentals” (similarity 0.76)" | 57.5% |
| community | Item-KNN neighbour of the library; N = researchers who saved it and a paper of this library | "6 researchers with libraries like yours saved it" | 97.9% |
| similar_researchers_topic | Subfield among the top 5 subfields of the user's 50 nearest researchers | "Addresses “Human-Computer Interaction”, a topic frequently explored by researchers with similar reading histories" | 85.5% |
| citation | Citation link with a library paper (CiteULike-a ∪ OpenAlex), directed links named first | "Cited by your paper “Are protein-protein interfaces more conserved in sequence than the rest of the…” and linked to 3 more of your papers"; otherwise "Cites your paper …" or "Linked by citation to …" | 57.7% (with a known direction: 55.0%) |
| same_author | An OpenAlex author id shared with library papers (names only for display) | "By Philip J. Hajduk, whom you have read 1 time" | 29.7% |
| trending | Subfield emerging (top 10% trend score, §9.2) with positive growth | "Its subfield Molecular Biology grew 67% over 2005–2009" | 15.4% |
| discovery | Picked by discovery mode from a sibling topic | "Outside your usual topics, but close to …" (template) | 0.0% (98.2% in discovery mode) |
| No rule at all | – | – | 0.3% |

Only 0.3% of recommendations receive no rule at all. With OpenAlex the citation rule fires far more often than with CiteULike-a links alone (32.9% before), and 55.0% of recommendations now get a directed sentence. In discovery mode the rules that rely on closeness fire less (keywords 66.7%, similar_paper 19.6%, citation 23.6%, same_author 11.3%), as expected for papers chosen outside the usual topics; in trend mode (β = 0.2) trending rises from 15.4% to 17.2%. The `similar_researchers_topic` rule fires on 85.5% of recommendations but only 26.8% of random unread papers, so it is selective rather than decorative. It was more selective with the 60 k-means topics (90.1% vs 8.5%), because OpenAlex subfields are very unequal in size (Molecular Biology alone holds 3,930 papers).

### 8.3 Why the explanations are truthful
Every sentence comes from evidence computed on the user's own training library; the contribution bar is literally the terms of the hybrid score; no text is generated freely. ALS's latent factors cannot be put into words, so its sentence is presented as the closest observable evidence, not as the model's reasoning.

### 8.4 Example
Researcher 503 has 22 papers in the training library, among them *Affective computing*, *Wizard of Oz prototyping of computer vision based action games for children* and *Experience prototyping*. The top two recommendations (interest mode) are:

1. **Mediating intimacy: designing technologies to support strong-tie relationships**, score 0.874 = TF-IDF 0.029 + SPECTER2 0.067 + item-KNN 0.078 + ALS 0.700.
   - Shares the keywords relationships, interactive with 4 papers in your library.
   - 8 researchers with libraries like yours saved it.
   - Addresses “Human-Computer Interaction”, a topic frequently explored by researchers with similar reading histories.
2. **Game Design Workshop: Designing, Prototyping, and Playtesting Games**, score 0.846 = TF-IDF 0.093 + SPECTER2 0.086 + item-KNN 0.070 + ALS 0.596.
   - Shares the keywords game design, game, prototyping with 9 papers in your library.
   - Very close to “Rules of Play : Game Design Fundamentals” (similarity 0.76).
   - 6 researchers with libraries like yours saved it.
   - Addresses “Sociology and Political Science”, a topic frequently explored by researchers with similar reading histories (OpenAlex files this book under the social sciences).

![Figure 8. Paper page: highlighted keywords and margin-note explanations](../screenshots/archive/theme_paper.png)

*Figure 8. Paper page: highlighted keywords and margin-note explanations*


### 8.5 The XAI Lab
Five strategies side by side for the same researcher, overlap matrix (Jaccard), per-paper reasons per strategy and offline metrics. For researcher 503, the five lists hold 38 distinct papers, 27 found by a single method — the visual argument for a hybrid.
![Figure 9. XAI Lab](../screenshots/archive/theme_xai_lab.png)

*Figure 9. XAI Lab*


---

## 9. Advanced recommendation strategies

All five strategies are re-ranking modes on top of the hybrid; none replaces the core engine.

**Table 14.** Advanced strategies (results on validation unless stated)

| Strategy | Method | Result |
|---|---|---|
| Interest-based | Hybrid score, with user-editable interests (add, boost, mute topics) | Test NDCG@10 0.263 (Table 8) |
| Diversity-aware | MMR (λ = 1 − explore) + max 3 papers per subfield | At λ = 0.7: ILD 0.128 vs 0.108 for interest mode, coverage 0.716 vs 0.724; NDCG@10 0.146 vs 0.161 (k-means topics: Table 11) |
| Discovery-based | Candidates in sibling subfields of the user's interests (same field, different subfield) | 96.8% of recommendations outside the user's top subfields (19.3% in interest mode); novelty 9.08 vs 8.71 bits; NDCG@10 0.039 |
| Trend-based | Hybrid + β · subfield trend score (OpenAlex publication years) | At β = 0.2: 21.3% of recommendations from emerging subfields vs 19.3% at β = 0; NDCG@10 0.159 vs 0.161 (§9.2) |
| Cold-start | Profile from chosen topics, a few chosen papers, or a free-text description; popular-in-topic fallback | Validation, simulated (Table 15): 3 saved papers give NDCG@10 0.118, 70% of the full-library hybrid (0.167); 3 picked topics give 0.010 (OpenAlex subfields: 0.009), barely above popularity (0.010) |

### 9.1 Cold start for new users (validation, simulated)
A new researcher has no history, so I simulate one: each of the 4,101 dataset users with at least 10 train papers becomes a new user, ranks every warm paper except their full train library, and is judged on their validation items. In scenario A they pick topics (the 3 most frequent topics of their train library, k-means topics); in B they save 3 random train papers (seed 42) and the hybrid runs on that small library, as for a portal user; C is MostPopular. The full-library hybrid is the upper reference. (`pipeline/eval_profiles_coldstart.py`; the test split is not used.)

**Table 15.** Cold start for new users (validation, simulated; 4,101 users)

| Scenario | Profile | NDCG@10 | Recall@10 | Coverage@10 |
|---|---|---|---|---|
| A. Picked topics | Centroids of 3 chosen topics (cold-start mode) | 0.010 | 0.014 | 0.035 |
| A′. Picked topics, OpenAlex | Same, with 3 chosen OpenAlex subfields | 0.009 | 0.012 | 0.040 |
| B. A few saves | Hybrid on 3 saved papers | 0.118 | 0.159 | 0.701 |
| C. Popular only | MostPopular | 0.010 | 0.012 | 0.001 |
| Reference | Hybrid on the full train library | 0.167 | 0.219 | 0.660 |

Three saved papers already recover 70% of the full-library NDCG@10, since the collaborative generators already work from a 3-paper library (ALS folds the user in, item-KNN sums the neighbours of the 3 papers). Picked topics are hardly better than popularity: a topic centroid is shared by every user who picks that topic, so all of them get the same few papers (coverage 3.5%). Rerun with OpenAlex subfields (A′), topic picks stay just as weak (NDCG@10 0.009): a finer, human-named taxonomy does not fix topic-only cold start. So for a new user, a handful of saved papers is worth far more than a topic choice: topic picks are only a starting point. This result changed the onboarding: it now leads with “pick 3 papers you like” (search, optionally restricted to the chosen topics, plus the most saved papers of each chosen topic), and tells the user why; topics alone and a one-sentence description remain as fallbacks.

### 9.2 Trend-based recommendation and its limitation
CiteULike-a has no save timestamps, so "trending among users" and a temporal split are impossible. As the alternative, I use OpenAlex publication years as the temporal signal for topics: a trend here means *more papers of this subfield were published in recent years*, not *more researchers saved it recently*.

**Year range.** A rule fixed before looking at the trends sets the effective range: from the first year with at least 10% of the peak year's papers to the last year with at least 50% of it (peak 2005, 1,629 papers). This gives **1994–2009** (14,264 papers). The sparse early tail (528 papers before 1985) is ignored, and so is 2010 (674 papers, 41% of the peak), the last year of the data, which is incomplete rather than small. The trend window is the last 5 years, 2005–2009.

**Trend score.** For each subfield, trend_score = slope of a least-squares line through its papers per year over the window ÷ its mean yearly count in the window, with a minimum support of 20 papers in the window. 40 subfields reach the support and only 11 have a positive score, because the dataset's publication counts peak in 2005–2007. The top 10% (4 subfields) are flagged *emerging*. Train saves per publication year are stored next to the paper counts (`artifacts/trends.json`) but not used in the score, because they mix the age of a paper with its popularity.

**Table 16.** Top 10 subfields by trend score (2005–2009; growth = fitted change from the first to the last window year, undefined when the fitted start is ≤ 0)

| Subfield | Field | Papers in window | Trend score | Growth |
|---|---|---|---|---|
| Nuclear and High Energy Physics (emerging) | Physics and Astronomy | 20 | 0.750 | – |
| Spectroscopy (emerging) | Chemistry | 27 | 0.204 | +138% |
| Cancer Research (emerging) | Biochemistry, Genetics and Molecular Biology | 233 | 0.187 | +119% |
| Molecular Biology (emerging) | Biochemistry, Genetics and Molecular Biology | 2,400 | 0.126 | +67% |
| Atomic and Molecular Physics, and Optics | Physics and Astronomy | 74 | 0.122 | +64% |
| Health Informatics | Medicine | 182 | 0.069 | +32% |
| Education | Social Sciences | 94 | 0.064 | +29% |
| Drug Discovery | Pharmacology, Toxicology and Pharmaceutics | 82 | 0.061 | +28% |
| Genetics | Biochemistry, Genetics and Molecular Biology | 585 | 0.053 | +24% |
| Statistics and Probability | Mathematics | 40 | 0.037 | +16% |

Nuclear and High Energy Physics ranks first with exactly the minimum support (20 papers), so its score is the least reliable.

**Backtest.** For each cut-off year Y, scores use only years ≤ Y (window Y−4…Y), the top 10% are flagged, and a flagged subfield is a hit if its share of all papers grew from Y to Y+1. Two baselines: the base rate (share of all supported subfields that grew) and 1,000 random draws of the same number of subfields (seed 42).

**Table 17.** Trend backtest (precision = hits / flagged)

| Cut-off Y | Window | Supported | Flagged | Hits | Precision | Base rate | Random 95th pct. |
|---|---|---|---|---|---|---|---|
| 2003 | 1999–2003 | 34 | 4 | 1 | 0.25 | 0.53 | 1.00 |
| 2004 | 2000–2004 | 40 | 4 | 2 | 0.50 | 0.30 | 0.75 |
| 2005 | 2001–2005 | 41 | 5 | 2 | 0.40 | 0.56 | 0.81 |
| 2006 | 2002–2006 | 43 | 5 | 3 | 0.60 | 0.35 | 0.60 |
| 2007 | 2003–2007 | 44 | 5 | 2 | 0.40 | 0.39 | 0.80 |
| 2008 | 2004–2008 | 44 | 5 | 3 | 0.60 | 0.32 | 0.60 |

Mean precision is 0.46 against a base rate of 0.41. The flags beat the base rate in 4 of 6 years but are never above the 95th percentile of random draws (0 of 6). The trend signal is therefore weak: with 4–5 flagged subfields per year and small yearly counts, publication counts from one dataset are noisy at the subfield level. This is why trend mode is an opt-in mode with a small default weight, never the default.

**Trend mode on validation.** Score = hybrid relevance + β · trend score. For β = 0.1 / 0.2 / 0.3, NDCG@10 is 0.1602 / 0.1587 / 0.1563 (β = 0: 0.1614) and the share of recommendations from emerging subfields is 20.3% / 21.3% / 22.4% (β = 0: 19.3%). β = 0.2 is the feed's default: it moves emerging papers up at a cost of 1.7% of NDCG@10. The year filter works end to end: with year ≥ 2005 for 500 users, none of the 4,621 recommendations with a known year is older, and the 379 with an unknown year are kept, as filters keep papers whose metadata is missing.

### 9.3 Bubble Meter
1 − normalized entropy of a library over research fields. Over the 5,551 researchers and the 24 OpenAlex fields (the default), the median Bubble score is 0.77 (mean 0.76, 5th–95th percentile 0.47–1.00); the median researcher covers 3 fields, 814 researchers read in a single field, and the score decreases with library size (Spearman -0.23). Over the 12 k-means groups the median was 0.67 (571 researchers in a single group, Spearman −0.28): scores are higher over OpenAlex fields because these are less balanced (two fields hold about 60% of the papers), so the same library looks more concentrated. Limit: it measures spread over a taxonomy, not true intellectual diversity, and depends on topic assignment quality.

---

## 10. System architecture and implementation

![Figure 10. Component architecture: frontend, FastAPI gateway, two-stage engine, data layer](../figures/architecture.svg)

*Figure 10. Component architecture: frontend, FastAPI gateway, two-stage engine, data layer*


- **Data layer:** PostgreSQL (14 tables, Alembic migrations), with original CiteULike-a interactions and portal interactions in separate tables; model artifacts loaded once in memory at startup (0.9 s to load the engine; the API answers 7.1 s after launch).
- **API:** FastAPI, 36 REST operations on 31 paths documented with Swagger. The API runs the same `engine/` code that was evaluated; demo user 503 receives exactly the offline top-10.
- **Security:** bcrypt password hashing, 15-minute access and 7-day refresh JWTs with typed tokens, role-based access (admin routes return 403), per-user rate limiting (60/min, 10/min on login), Pydantic validation, parameterized queries, secrets only in `.env`, database bound to localhost. python-jose and passlib were replaced by PyJWT and bcrypt because of known vulnerabilities and incompatibilities.
- **Frontend:** React + TypeScript, typed API client generated from the OpenAPI schema; pages: onboarding, feed with strategy/mode/explore controls, paper page, search with filters, profile with editable interests and Bubble Meter, library, XAI Lab, and Insights (dataset overview, papers per year and field trends, emerging subfields with the backtest, an OpenAlex taxonomy sunburst, a WebGL research map of all 16,980 papers with the user's library and recommendations marked, the Bubble Meter distribution and the test results). "Annotated preprint" design: explanations as footnotes and margin notes; contrast and colour-blind checks measured.
- **Living dataset:** saves, votes, tags and explanation ratings are stored with timestamps, which adds the time dimension CiteULike-a lacks; downvoted papers are excluded immediately.
- **Deployment and quality:** Docker Compose (db, api with 4 workers and a connection budget check, web on nginx), GitHub Actions CI (lint, tests, build), 191 automated tests (145 Python, 46 frontend).

![Figure 11. Feed with explanations and contribution bars](../screenshots/theme_feed.png)

*Figure 11. Feed with explanations and contribution bars*


---

## 11. Limitations and future work

**Limitations (of the implemented system)**
- No save timestamps: no temporal split; trends rely on publication years.
- Offline evaluation rewards staying inside known topics, so diversity and discovery look costly offline even when useful.
- SPECTER2 is used off the shelf, without fine-tuning on CiteULike-a.
- ALS explanations are approximations of a latent model.
- Duplicate detection is threshold-based and can miss or over-flag.
- Topic quality depends on OpenAlex coverage (2.9% of papers unmatched, 2.9% with an inferred subfield).
- The trend signal is weak (backtest precision never above random chance at the 95% level) and reflects publication years, not reading activity.

**Future work (not implemented)**
- Learning-to-rank (LightGBM) with SHAP explanations; fine-tuning SPECTER2 on co-saved pairs; graph-based recommendation on citations.
- RAG assistant answering questions over abstracts with cited papers.
- Online A/B evaluation of explanation helpfulness using the collected ratings.
- Venue quality signals (CORE rankings), plagiarism and retraction-risk indicators; links to Tunisian laboratories and grant calls.

---

## 12. Conclusion
I built ResearchHub, an explainable research paper recommender on CiteULike-a, from data cleaning to a containerized web application. On a test set used once, the hybrid of TF-IDF, SPECTER2, item-KNN and ALS reaches NDCG@10 = 0.263 (95% CI 0.255–0.271), a significant +8% over ALS, the best single model. The key insight is that the two families are complementary: collaborative filtering needs a community (ALS falls from 0.165 to 0.075 validation NDCG@10 with a quarter of the users) and leans towards popular papers, while content-based filtering is the only way to rank new papers (hybrid 0.383 NDCG@10 on cold papers) and is stronger on the long tail; the hybrid keeps the best of both. Every recommendation comes with rule-based evidence (only 0.3% receive no rule) and a contribution bar, and the researcher can steer the list towards diversity or discovery and edit their interests, which makes the system something to question and correct rather than an opaque list.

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
- Software: scikit-learn 1.9.1, implicit 0.7.3, Hugging Face transformers 4.57.6 and adapters 1.3.0, PyTorch 2.15.0 (CPU), FAISS (faiss-cpu 1.16.1), ftfy 6.3.1, rapidfuzz 3.14.7, NumPy 2.4.6, pandas 3.1.2, FastAPI 0.168.3, uvicorn 0.58.0, SQLAlchemy 2.1.10, Alembic 1.20.1, psycopg 3.3.10, Pydantic 2.14.4, PyJWT 2.15.1, bcrypt 5.1.0, PostgreSQL 16, React 19.3.1, TypeScript 5.9.3, Vite 8.4.5, Tailwind CSS 4.3.5, TanStack Query 5.108.9, Framer Motion 15.0.3, Locust 2.48.0, Playwright 1.66 (pinned in `requirements/backend.lock.txt` and `requirements/loadtest.txt`; versions of the pipeline-only packages and of the frontend as installed).

---

## Appendix A — Reproducibility
All commands run from the repository root inside WSL2 Ubuntu.

```bash
uv venv --python 3.11 .venv
uv pip install --torch-backend cpu -r requirements/pipeline.txt -c requirements/backend.lock.txt
uv pip install -r requirements/backend.lock.txt -r requirements/dev.txt
git clone https://github.com/js05212/citeulike-a data/raw/citeulike-a
.venv/bin/python pipeline/load_raw.py
.venv/bin/python pipeline/split.py
.venv/bin/python pipeline/enrich_openalex.py          # OpenAlex (key in .env); then --retry-unmatched, --finalize
.venv/bin/python pipeline/build_embeddings.py
.venv/bin/python pipeline/flag_duplicates.py
.venv/bin/python pipeline/build_topics.py
.venv/bin/python pipeline/build_openalex.py         # OpenAlex topics, directed citations, trends
.venv/bin/python pipeline/evaluate.py                 # validation: tuning and artifacts
.venv/bin/python pipeline/eval_profiles_coldstart.py  # validation: profile ablation, new-user cold start
.venv/bin/python pipeline/evaluate_openalex.py       # validation: topic providers, scenario A rerun, trend mode
.venv/bin/python pipeline/explain_example.py         # rule firing rates (300 users)
.venv/bin/python pipeline/evaluate.py --test          # the single, locked test run
.venv/bin/python pipeline/benchmark.py engine http loadtest memory scalability
.venv/bin/python pipeline/build_insights.py         # Insights page data (UMAP map)
docker compose up -d                                  # db, api (4 workers) and web
```

`.env` must hold the keys listed in `.env.example`. Data and artifacts download: [[FILL: Drive link]]

## Appendix B — Use of AI assistance
This project was developed with the help of an AI assistant (Claude) for planning, code generation and documentation, as encouraged in the course. Every component was reviewed, run and tested by me: 191 automated tests, a single locked test-set run, and every reported number comes from the scripts in the repository. Design decisions (data handling, evaluation protocol, thresholds) are justified in this report from measured evidence.

## Appendix C — Detailed results tables

**Table 18.** Validation results, warm users, K = 10 (models fitted on train; 5,551 users)

| Strategy | P@10 | R@10 | NDCG@10 | MAP@10 | MRR@10 | HR@10 | Coverage | ILD | Novelty | Serendipity |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.0002 | 0.0003 | 0.0002 | 0.0001 | 0.0004 | 0.0018 | 0.9679 | 0.1840 | 9.50 | 0.0002 |
| MostPopular | 0.0039 | 0.0120 | 0.0083 | 0.0041 | 0.0137 | 0.0371 | 0.0011 | 0.1287 | 5.35 | 0.0000 |
| TF-IDF | 0.0297 | 0.1194 | 0.0776 | 0.0470 | 0.0940 | 0.2491 | 0.5855 | 0.1002 | 9.25 | 0.0291 |
| SPECTER2 | 0.0231 | 0.0927 | 0.0586 | 0.0336 | 0.0742 | 0.2009 | 0.3933 | 0.0744 | 9.05 | 0.0217 |
| Item-KNN | 0.0446 | 0.1492 | 0.1074 | 0.0677 | 0.1354 | 0.3030 | 0.6828 | 0.1239 | 9.43 | 0.0432 |
| ALS | 0.0612 | 0.2096 | 0.1510 | 0.0976 | 0.1871 | 0.4039 | 0.6908 | 0.1168 | 8.62 | 0.0583 |
| **Hybrid** | 0.0649 | 0.2258 | 0.1614 | 0.1048 | 0.1966 | 0.4313 | 0.7235 | 0.1084 | 8.71 | 0.0621 |

**Table 19.** Final test results, warm users, K = 10, mean [95% bootstrap CI] over 5,551 users (models refitted on train + validation)

| Strategy | NDCG@10 | R@10 | P@10 | MAP@10 | MRR@10 | Coverage | ILD | Novelty | Serendipity |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.000 [0.000, 0.000] | 0.001 [0.001, 0.002] | 0.968 [0.963, 0.973] | 0.184 [0.184, 0.184] | 9.32 [9.31, 9.33] | 0.001 [0.000, 0.001] |
| MostPopular | 0.013 [0.012, 0.015] | 0.013 [0.011, 0.015] | 0.008 [0.008, 0.009] | 0.006 [0.005, 0.007] | 0.028 [0.024, 0.032] | 0.001 [0.001, 0.001] | 0.130 [0.130, 0.130] | 5.15 [5.15, 5.15] | 0.000 [0.000, 0.000] |
| TF-IDF | 0.112 [0.107, 0.116] | 0.129 [0.124, 0.134] | 0.062 [0.060, 0.065] | 0.061 [0.057, 0.064] | 0.183 [0.175, 0.190] | 0.570 [0.564, 0.575] | 0.100 [0.100, 0.101] | 9.07 [9.06, 9.08] | 0.061 [0.059, 0.063] |
| SPECTER2 | 0.082 [0.078, 0.086] | 0.097 [0.092, 0.102] | 0.048 [0.046, 0.050] | 0.042 [0.039, 0.044] | 0.139 [0.132, 0.146] | 0.386 [0.382, 0.390] | 0.075 [0.075, 0.076] | 8.87 [8.86, 8.89] | 0.046 [0.044, 0.048] |
| Item-KNN | 0.187 [0.180, 0.194] | 0.180 [0.174, 0.187] | 0.109 [0.105, 0.114] | 0.126 [0.120, 0.132] | 0.289 [0.278, 0.300] | 0.675 [0.669, 0.681] | 0.120 [0.119, 0.120] | 9.14 [9.12, 9.16] | 0.106 [0.101, 0.110] |
| ALS | 0.244 [0.237, 0.252] | 0.244 [0.236, 0.251] | 0.145 [0.140, 0.150] | 0.167 [0.160, 0.173] | 0.355 [0.344, 0.366] | 0.696 [0.690, 0.702] | 0.116 [0.116, 0.117] | 8.46 [8.44, 8.48] | 0.138 [0.134, 0.144] |
| **Hybrid** | 0.263 [0.255, 0.271] | 0.259 [0.251, 0.266] | 0.153 [0.148, 0.158] | 0.180 [0.173, 0.186] | 0.388 [0.377, 0.400] | 0.725 [0.719, 0.730] | 0.108 [0.107, 0.108] | 8.55 [8.53, 8.57] | 0.146 [0.141, 0.152] |

**Table 20.** Response time in ms for 200 different users per mode, k = 10 (engine: no HTTP; HTTP: one uvicorn worker, after 30 warm-up calls)

| Mode | Scoring p50 | Re-ranking p50 | Explanation p50 (10 papers) | Engine total p50 / p95 / p99 | HTTP p50 / p95 / p99 |
|---|---|---|---|---|---|
| interest | 7.2 | 0.2 | 9.3 | 21.3 / 35.3 / 49.0 | 46.1 / 74.8 / 84.4 |
| diversity | 6.7 | 0.7 | 9.4 | 17.9 / 37.5 / 50.7 | 45.7 / 78.7 / 89.9 |
| discovery | 13.0 | 0.6 | 10.2 | 23.0 / 37.9 / 44.4 | 46.1 / 74.9 / 84.5 |

**Table 21.** Throughput under a Locust load test (60% recommendations, 25% paper pages, 15% search; think time 0.5–1.5 s; 40 s per run; the Docker stack was measured at 100 users only)

| Configuration | Users | Requests/s | p95 (ms) | Errors |
|---|---|---|---|---|
| Development server, 1 worker | 10 | 9.4 | 130 | 0 of 368 |
| Development server, 1 worker | 50 | 26.7 | 1,500 | 0 of 1,051 |
| Development server, 1 worker | 100 | 3.1 | 32,000 | 27 of 100 |
| Development server, 4 workers | 10 | 9.8 | 82 | 0 of 384 |
| Development server, 4 workers | 50 | 48.0 | 120 | 0 of 1,888 |
| Development server, 4 workers | 100 | 89.0 | 440 | 0 of 3,500 |
| Docker Compose, 4 workers | 100 | 87.5 | 410 | 0 of 3,437 |

**Table 22.** Memory: in-memory size of each loaded artifact and resident memory (RSS) of the API, in MB

| Item | MB |
|---|---|
| TF-IDF (paper matrix, its transpose, user profiles) | 90.1 |
| SPECTER2 embeddings | 49.7 |
| SPECTER2 centred copy (MMR, explanations) | 49.7 |
| FAISS index (flat inner product) | 49.7 |
| ItemKNN top-100 neighbours | 11.5 |
| ALS factors (users + papers) | 22.0 |
| Train user-item matrix | 1.1 |
| **Total of the loaded artifacts** | **273.8** |
| API worker, resident memory at startup | 721 |
| API worker after 600 requests | 737 |
| API, 1 worker, peak under load | 832 |
| API, 4 workers, peak under load | 2,939 |
| Docker api container, 4 workers, under load | 2,703 (2.64 GiB) |
