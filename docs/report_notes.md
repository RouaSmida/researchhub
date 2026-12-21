# Report notes: final evaluation and performance

Working notes for the technical report (IT430). The numbers come from `reports/metrics_test.json`,
`reports/performance.json` and `notebooks/04_final_results.ipynb`; the figures are `docs/figures/final_*.png`.

## Data fixes before the final run

- **HTML in the text.** `pipeline/load_raw.py` now strips HTML tags and entities from titles and abstracts
  (`<br>`, `<P>`, `<i>`, `&amp;`, publisher entities such as `&agr;`). 847 papers changed (11 titles,
  840 abstracts). The frozen split files are byte-identical (sha256). Only the 847 changed papers were
  re-encoded with SPECTER2 (`build_embeddings.py --changed-only`); TF-IDF, topics and every model were
  rebuilt. Before: "br" was a TF-IDF term (with bigrams such as "br author") and one topic was named
  "book, br, social"; after: no HTML token in the vocabulary, the keywords or the topic names.
- **Confirmed duplicates.** A flagged pair is confirmed when the normalised titles match
  (token_sort_ratio >= 90) and the centred SPECTER2 cosine is >= 0.95: 20 pairs (40 papers), all two
  editions of one work. The twin of a paper in the user's library is never recommended (every strategy,
  every mode, the API, the offline evaluation). On VAL, 477 users have a twin of one of their train
  papers; without the rule their top-10 lists would hold 315 twins under TF-IDF, 125 under SPECTER2,
  54 under the Hybrid, 34 under ALS and 12 under ItemKNN. Only 2 of the 19,600 VAL pairs are twins of a
  train paper; they stay relevant (a miss for every strategy alike).
- **Re-tuning on VAL.** The VAL table barely moved (largest change 0.0008 NDCG@10). The hybrid weights
  moved from TF-IDF 0.2 / SPECTER2 0.1 / ItemKNN 0.1 / ALS 0.6 to 0.1 / 0.1 / 0.1 / 0.7. ALS stays at
  256 factors, alpha 80, regularisation 0.01. The core models are frozen from here on.

## Final test protocol

1. All choices are made on VAL and frozen (ALS parameters, hybrid weights, MMR lambda, topics).
2. Every core model is refitted on **train + val** with those choices and evaluated on **test**. The
   candidates exclude the user's train and val papers and their confirmed twins; cold papers are not
   candidates in the warm scenario. The portal keeps serving the train-only models.
3. Before the test split is read, `reports/TEST_LOCK` records the run (UTC time, git commit); a second
   run is refused without `--force`.
4. The same code was first run in rehearsal mode (fit on train, score on val): it reproduced all 238
   values of the VAL table exactly, so the test run measures the models, not a new evaluation bug.
5. Uncertainty: 95% bootstrap intervals over users (1,000 resamples, the same for every strategy).
   Significance: Hybrid vs each single strategy on per-user NDCG@10, Wilcoxon signed-rank and paired
   bootstrap, Holm-corrected over 6 comparisons. With 1,000 resamples the smallest bootstrap p-value is
   2/1001 = 0.002 (0.012 after Holm x 6), so "p = 0.012" in that column means "at the resolution limit".

## Final test results (warm users, K = 10, mean [95% CI], 5,551 users)

| Strategy | NDCG@10 | Recall@10 | Precision@10 | MRR@10 | Coverage | ILD | Novelty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 0.001 [0.000, 0.001] | 0.001 | 0.000 | 0.001 | 0.968 | 0.184 | 9.32 |
| MostPopular | 0.013 [0.012, 0.015] | 0.013 | 0.008 | 0.028 | 0.001 | 0.130 | 5.15 |
| TF-IDF | 0.112 [0.107, 0.116] | 0.129 | 0.062 | 0.183 | 0.570 | 0.100 | 9.07 |
| SPECTER2 | 0.082 [0.078, 0.086] | 0.097 | 0.048 | 0.139 | 0.386 | 0.075 | 8.87 |
| ItemKNN | 0.187 [0.180, 0.194] | 0.180 | 0.109 | 0.289 | 0.675 | 0.120 | 9.14 |
| ALS | 0.244 [0.237, 0.252] | 0.244 | 0.145 | 0.355 | 0.696 | 0.116 | 8.46 |
| **Hybrid** | **0.263 [0.255, 0.271]** | **0.259** | **0.153** | **0.388** | 0.725 | 0.108 | 8.55 |

The full table (all intervals, K = 5 and 20, MAP, HitRate, serendipity) is in `reports/metrics_test.csv` and notebook 04.
Test values are higher than VAL values (Hybrid 0.161 on VAL) because test holds about 7.0 papers per user against 3.5
for VAL, and the models are fitted on train + val. The ranking of the strategies is the same as on VAL.

**Significance (Hybrid minus strategy, per-user NDCG@10, Holm over 6).** All six positive and significant.
vs ALS +0.019 [+0.016, +0.021] (+8%, rank-biserial 0.34, wins/ties/losses 1,906 / 2,582 / 1,063);
vs ItemKNN +0.076 (+41%); vs TF-IDF +0.151 (+135%); vs SPECTER2 +0.180 (+219%); vs MostPopular +0.250; vs Random +0.262.

**Cold start (cold_test, 3,856 users, 849 candidate papers).** Hybrid 0.383 [0.372, 0.394] > TF-IDF 0.355 [0.344, 0.365] >
SPECTER2 0.298 [0.288, 0.308] > Random 0.007. Caveat: cold_test also appeared in the VAL-stage cold-start table (never
used for tuning).

**Segments (NDCG@10).** Library quartiles (6-10 / 11-17 / 18-30 / 31-306 papers): ALS 0.201 / 0.222 / 0.235 / 0.322,
TF-IDF 0.120 / 0.115 / 0.105 / 0.106, Hybrid 0.219 / 0.238 / 0.254 / 0.345. Head (20% most-saved papers, 42% of the
test pairs) vs tail: ALS 0.228 vs 0.152, TF-IDF 0.073 vs 0.095, Hybrid 0.229 vs 0.175. CF needs evidence and favours
popular papers; content does not; the hybrid gains most where CF is weakest (+9% in Q1, +15% on the tail).

## Performance (20-core WSL2 machine, 15 GB RAM)

- **Engine alone** (200 first requests per mode, k = 10): median about 20 ms (scoring 7-13 ms, re-ranking under 1 ms,
  explaining 10 papers 9-10 ms), p95 about 36 ms, p99 under 51 ms.
- **HTTP** /recommendations (one worker, after 30 warm-up calls): p50 46 ms, p95 75-79 ms, p99 84-90 ms in all three modes.
- **Throughput** (Locust, 60/25/15 mix, think time 0.5-1.5 s, 40 s per run): 1 worker 9.4 / 26.7 / 3.1 req/s at 10 / 50 /
  100 users (p95 130 ms / 1.5 s / 32 s, 27 failures at 100 users: the database pool of 10 + 10 connections times out
  while requests queue behind the GIL); 4 workers 9.8 / 48.0 / 89.0 req/s (p95 82 / 120 / 440 ms, no failure).
- **Memory:** artifacts about 274 MB in memory (TF-IDF 90, SPECTER2 raw / centred / FAISS 50 each, ALS 22, ItemKNN 11.5);
  API worker RSS 721 MB at startup, 737 MB after 600 requests, about 830 MB under load; 4 workers about 2.9 GB.
- **Scalability:** scoring per user is independent of the number of users (fitted exponent < 0.15) and linear in the
  number of papers for TF-IDF, SPECTER2 and ALS (1.06-1.24), but not for ItemKNN (0.19, O(library x 100)). ItemKNN
  fitting is super-linear in papers (1.61). With 25% of the users ALS falls to 0.075 VAL NDCG@10 (0.165 at 100%) while
  TF-IDF stays at 0.076-0.083: collaborative filtering needs a community, content does not.

- **1-worker bottleneck and fix:** one uvicorn process scores one request at a time (Python's GIL), so at 100 users requests queued while holding database connections until the 10 + 10 pool timed out (3.1 req/s, p95 32 s, 27 errors). The Docker API now runs `API_WORKERS=4` processes by default with a 10 + 5 pool each (60 connections, checked at startup against PostgreSQL's 100 minus 23 kept for other clients): 87.5 req/s, p95 410 ms, 0 errors in 3,437 requests at 100 users.
