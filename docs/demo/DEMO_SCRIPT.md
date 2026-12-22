# ResearchHub — functional demonstration script (10 minutes)

Four parts of about 2½ minutes each, so you can record them one at a time. Each step gives the page, what to click, what appears, and what to say.

All the numbers below were checked against the running app (`npm run demo:tour`, 45 checks) or come from `reports/metrics_test.json` (the single locked test run). Don't round them differently while speaking.

## Before recording

```bash
docker compose up -d          # db, api, web → http://localhost:8080
make demo-reset               # the three personas back to their starting state
```

- Use a 1600 × 1000 browser window in the light theme, with nobody logged in.
- The password of all three personas is `DEMO_PASSWORD` from `.env`.
- Run `make demo-reset` again before re-recording any part, because Parts 2 and 4 save, vote, tag and pick papers.

| Persona | Email | Starting state |
|---|---|---|
| Amira, established researcher | `amira.demo@researchhub.local` | A copy of dataset researcher 503's training library (22 papers). Human-Computer Interaction is boosted and Education is muted. |
| Youssef, new researcher with 3 saves | `youssef.demo@researchhub.local` | 3 recommender-systems papers saved |
| Salma, cold start | `salma.demo@researchhub.local` | 3 topics chosen at onboarding (Artificial Intelligence, Cognitive Neuroscience, Experimental and Cognitive Psychology); no saves |

The shot list (the screenshots in `docs/slides_assets/`) is at the end.

---

## Part 1 — The problem, and how interests are identified (≈ 2:30)

| # | Page | Click | What appears | Say |
|---|---|---|---|---|
| 1.1 | Landing `/` | Nothing. Scroll down slowly to "What a recommendation looks like". | The title, the one-line abstract, and one real recommendation with its footnotes and match bar. | "Most recommenders tell you what to read. ResearchHub also tells you why. This is a real result for one of the 5,551 CiteULike-a researchers." |
| 1.2 | Login | **Log in** → `amira.demo@researchhub.local` → **Log in** | Amira's feed. | "Amira is an established researcher. Her library is a copy of dataset researcher 503's 22 papers." |
| 1.3 | Profile | Sidebar **Profile** | "Keywords of your 22 papers" (design, games, game, hci…); "Topics you read", with Human-Computer Interaction first at 8 papers · 36%. | "Interests are identified in three ways. First, TF-IDF keywords of her papers. Second, OpenAlex topics: her library is 36% Human-Computer Interaction." |
| 1.4 | Profile | Point at the **Bubble Meter** | A gauge at 62 out of 100: "Your reading covers 5 of 24 research areas. 78% of CiteULike researchers read in a tighter bubble than you." | "The Bubble Meter measures how concentrated her reading is over the 24 OpenAlex fields. 0 means spread evenly, 100 means a single field." |
| 1.5 | Profile | Scroll to **Your interest groups** | Two SPECTER2 groups: "games, design, game" (17 papers, 77%) and "stereotypes, affective, taste" (5 papers, 23%). | "Third, SPECTER2 clusters her papers by meaning. A researcher with two subjects gets two interest centroids, not one average that matches neither." |
| 1.6 | Profile | Scroll to **Tune your interests** | Human-Computer Interaction is *boosted* and Education is *muted*. | "She can correct the profile herself. She boosted HCI and muted Education, which disappears from every list." |
| 1.7 | Feed | **See the effect on your feed** | The match-bar legend now has a fifth colour, "Your topics". | "The boost becomes a visible part of each score. It is never hidden inside the model." |

## Part 2 — How recommendations are generated and explained (≈ 2:30)

| # | Page | Click | What appears | Say |
|---|---|---|---|---|
| 2.1 | Feed | Point at the **Method** and **Mode** selectors | Hybrid and Interest are selected. "Why these?" describes the blend. | "The engine has two stages. Four generators (TF-IDF, SPECTER2, item-KNN and ALS) each propose 200 candidates. The hybrid blends their normalized scores. Then a re-ranker applies the chosen mode." |
| 2.2 | Feed | Method **TF-IDF**, then **ALS** | The list re-orders. TF-IDF puts "Heuristic evaluation for games…" first. The "Why these?" text changes for each method. | "TF-IDF looks for the same distinctive words. ALS uses the reading patterns learned from 5,551 researchers. Each method finds different papers." |
| 2.3 | Feed | Method **Hybrid** | Back to "Mediating intimacy: designing technologies to support strong-tie relationships" in first place. | "The hybrid is the default because it was best on the test set. I'll show the numbers in Part 3." |
| 2.4 | Feed, first card | **+2 more** under the footnotes | Numbered footnotes such as "Shares the keywords relationships, interactive with 4 papers in your library" and "8 researchers with libraries like yours saved it". | "Every recommendation carries its evidence as footnotes. They come from eight rules that are checked against real data: keywords, a close paper, community saves, topic, citations, authors, trends and discovery." |
| 2.5 | Feed, first card | Hover the **Match** bar | A breakdown of the score: TF-IDF 2%, SPECTER2 6%, ItemKNN 6%, ALS 55%, Your topics 31% (score 1.28). | "The contribution bar shows how much each method added. Here ALS carries most of the score, and her HCI boost adds 31%." |
| 2.6 | Paper page | Click the first title → **See why, and similar papers** | The abstract with highlighted keywords (*relationships*, *interactive*), and the margin notes under "Why this paper?". | "On the paper page the explanation becomes margin notes, like an annotated preprint. The highlighted words are the keywords she shares with this paper." |
| 2.7 | Paper page | **Yes** under "Was this explanation helpful?" | The button turns solid. | "Researchers can rate each explanation. These ratings are stored, so explanation quality can be measured." |

## Part 3 — How the approaches compare, and the advanced strategies (≈ 2:30)

| # | Page | Click | What appears | Say |
|---|---|---|---|---|
| 3.1 | XAI Lab | Sidebar **XAI Lab** | Five columns, the top 10 of each method for Amira: "The five lists hold 38 different papers, and 28 of them were found by one method only." | "The XAI Lab puts the five methods side by side for the same researcher. Most papers are found by only one method, which is why blending them helps." |
| 3.2 | XAI Lab | Point at a paper that is "in 3 lists", then scroll to **Overlap of the lists** | The paper is highlighted in every list that has it. The Jaccard overlap matrix appears. | "The overlap matrix confirms it: SPECTER2 and TF-IDF share no paper at all for her." |
| 3.3 | Insights | Sidebar **Insights** → scroll to **Final results on the test split** | The test table with 95% confidence intervals. | "These are the final results on the test split, run once and locked, with 95% bootstrap intervals over 5,551 researchers. The hybrid reaches NDCG@10 0.263 [0.255, 0.271] and Recall@10 0.259. ALS is the best single model at 0.244 [0.237, 0.252], then item-KNN 0.187, TF-IDF 0.112 and SPECTER2 0.082. Popularity gets 0.013." |
| 3.4 | Insights | Point at the sentence under the table | "Hybrid vs ALS: NDCG@10 difference 0.0187 [0.0163, 0.0210], +8% relative." | "The gain over ALS is moderate but significant. The Wilcoxon p is 3.8e-59 after Holm correction, the rank-biserial effect is 0.34, and the hybrid wins for 1,906 researchers and loses for 1,063. On papers nobody saved yet, the hybrid still gets 0.383." |
| 3.5 | Feed | Mode **Diversity**, then drag **Explore** to about 45% | The text reads "Variety counts for 45% and match for 55%". The list spreads over more topics. | "Diversity uses MMR plus a cap of 3 papers per topic. Explore is the trade-off. On validation, at 30% explore, diversity rises from 0.108 to 0.128 for an NDCG@10 of 0.146 against 0.161." |
| 3.6 | Feed | Mode **Discovery** | Each of the 10 papers says "New topic for you: Outside your usual topics, but close to Sociology and Political Science" (or close to HCI). | "Discovery leaves her main topics on purpose and looks at sibling topics in the same field. On validation, 96.8% of these papers are outside the user's top topics." |
| 3.7 | Feed | Mode **Trend** | "The trend weight is 0.20: subfields whose number of published papers grew…" | "Trend mode moves rising subfields up. I'm honest about it: the backtest says the trend signal is weak, so it stays an option and is not the default." |

## Part 4 — Living dataset, cold start, and Insights (≈ 2:30)

| # | Page | Click | What appears | Say |
|---|---|---|---|---|
| 4.1 | Login | Account menu → **Log out**, then log in as `youssef.demo@researchhub.local` | Feed: "It starts from the 3 papers in your library." His top recommendation is "Item-based collaborative filtering recommendation algorithms". | "Youssef is a new researcher with only 3 saves. On validation, 3 papers already recover 70% of the accuracy of a full library: NDCG@10 0.118 against 0.167." |
| 4.2 | Library | Sidebar **Library** | "Your contributions to the dataset": Saved papers 3, Votes 0, Added tags 0, Rated explanations 0. | "CiteULike-a is a frozen 2010 snapshot. ResearchHub keeps it alive: every save, vote and tag is stored with a timestamp." |
| 4.3 | Feed → paper | **Save** and **Thumbs up** on the first card. Open it → **See why, and similar papers** → type `demo recsys` in **New tag** → **Add**. | The tag `#demo recsys` appears on the paper. | "A save feeds his profile right away. Votes and tags are new data that the original dataset never had." |
| 4.4 | Library | Sidebar **Library** | The counter now reads Saved papers 4, Votes 1, Added tags 1. | "The counter is the living dataset, measured per researcher." |
| 4.5 | Login | Log out, then log in as `salma.demo@researchhub.local` | Feed: "Your library is empty, so these papers come from the 3 topics you chose." The method and mode controls are disabled. | "Salma is a true cold start. She only picked 3 topics. With no library there is nothing to personalize, so the feed uses the topics and says so." |
| 4.6 | Onboarding | Go to `/onboarding` | "Pick 3 papers you like". Her 3 topics are pre-selected. Under each topic there are popular papers with a **Pick** button. | "Onboarding asks for three papers first, because three papers are worth far more than topics. Picked topics alone give NDCG@10 0.010, no better than popularity." |
| 4.7 | Onboarding → Feed | **Pick** three papers → **Show my recommendations** | Feed: "It starts from the 3 papers in your library." All methods and modes are enabled. | "Three clicks, and she gets the full hybrid with explanations." |
| 4.8 | Insights | Sidebar **Insights** → **Papers per year and field trends**, then **Emerging subfields** and **Do the trend flags predict growth?** | Per-field year bars, the top 10 subfields by trend score (Nuclear and High Energy Physics, Spectroscopy, Cancer Research, Molecular Biology flagged as *emerging*), and the backtest. | "Trends come from OpenAlex publication years, because CiteULike has no save dates. The backtest is weak: mean precision 0.46 against a base rate of 0.41, and never above the random 95th percentile. I report it as a limitation." |
| 4.9 | Insights | Scroll to **Research Map**, point at a few dots | All 16,980 papers placed by their SPECTER2 vectors (UMAP), coloured by field. "Your library (3)" and her 10 recommendations are marked. | "The Research Map shows all papers by meaning. Her three new papers and her recommendations sit in the same region. That's the whole loop: interests, recommendations, explanations, and a dataset that keeps growing." |

After recording, run `make demo-reset`.

---

## Shot list (slides)

These are saved by `npm run demo:tour` into `docs/slides_assets/` (1600 × 1000).

| File | Step | Shows |
|---|---|---|
| `01_landing.png` | 1.1 | Landing page with a real explained recommendation |
| `02_profile.png` | 1.3–1.4 | Profile: keywords, topics, Bubble Meter 62 |
| `03_feed_footnotes.png` | 2.4–2.5 | Feed with footnotes and the contribution bar breakdown |
| `04_paper_margin_notes.png` | 2.6 | Paper page with highlighted keywords and margin notes |
| `05_xai_lab.png` | 3.1 | XAI Lab: five methods side by side |
| `09_insights_test_table.png` | 3.3 | Final test table with 95% CIs |
| `08_discovery.png` | 3.6 | Feed in Discovery mode |
| `07_onboarding.png` | 4.6 | Onboarding: "Pick 3 papers you like" |
| `06_insights_research_map.png` | 4.9 | Research Map (Amira's library and recommendations marked) |

## Where the numbers come from

- Test results, CIs and significance: `reports/metrics_test.json` (the `warm`, `cold_start` and `significance` entries).
- Validation results for the modes and for cold start: `reports/metrics_val.json` and the report (§7.6 and §9).
- The Bubble Meter, the profile and the XAI Lab counts: the live app for these personas, checked by `frontend/e2e/demo_tour.mjs`.
