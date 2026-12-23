# ResearchHub — functional demonstration script (9:45)

The demo video has a title card and four parts, recorded one at a time. The **Say** column is the voice-over, one sentence per subtitle cue. Read it at about 2.4 words per second. The recorded video holds still for exactly that long after each step.

- The video is recorded automatically by `frontend/e2e/demo_record.mjs` and assembled by `scripts/demo_video.py` (see "Making the video" at the end).
- The subtitles burned into `docs/demo/video/*_subtitled.mp4` are these sentences, word for word. `demo_video.py` refuses to build if they differ.
- `docs/demo/video/voiceover_script.md` gives each sentence's start time, for reading against the video.

All the numbers come from `reports/metrics_test.json` (the single locked test run), the evaluation reports in `reports/`, or the report (validation results, §7.6 and §9). The recorder checks the counts the app shows on screen before it records each step. Don't round them differently while speaking.

## Time budget

| Section | Budget | Content | Deliverable 3 item |
|---|---|---|---|
| Title card | 0:15 | "ResearchHub: demo — Roua Smida" | |
| Part 1 | 2:09 | Amira's profile (keywords, topics, Bubble Meter, interest groups); feed: Hybrid / ALS; mute one topic and boost another | How interests are identified; how recommendations are generated |
| Part 2 | 3:29 | Footnotes and contribution bar → paper page (margin notes, highlighted keywords, word attribution, venue badge) → Assistant ("why?" and a research question with sources) → XAI Lab (5 columns, per-paper drawer, overlap) → test results table | How the system explains; how the approaches compare |
| Part 3 | 2:18 | Diversity with Explore → Discovery → Explore again (the accuracy/diversity trade) → Trend (opt-in, weak signal) → Salma: onboarding "pick 3 papers" → first explained recommendations | At least two advanced strategies (diversity, discovery, trend, cold start) |
| Part 4 | 1:32 | Youssef: profile from 3 papers → feed → save, vote, tag → contributions counter → Insights: papers per year, Bubble Meter distribution → Research Map | Profiles that differ; the living dataset |
| **Total** | **9:45** (allowed 9:40–9:55) | Never above 9:55; hard limit 10:00 | |

## Before recording

```bash
docker compose up -d          # db, api, web → http://localhost:8080
make demo-reset               # the three personas back to their starting state
```

| Persona | Email | Starting state |
|---|---|---|
| Amira, established researcher | `amira.demo@researchhub.local` | A copy of dataset researcher 503's training library (22 papers). Human-Computer Interaction is boosted and Education is muted. |
| Salma, cold start | `salma.demo@researchhub.local` | 3 topics chosen at sign-up (Artificial Intelligence, Cognitive Neuroscience, Experimental and Cognitive Psychology); no saves |
| Youssef, new researcher with 3 saves | `youssef.demo@researchhub.local` | 3 recommender-systems papers saved |

All three log in with `DEMO_PASSWORD` from `.env`. Each part starts after `make demo-reset`, in a fresh browser, and logs in through the login page.

---

## Title card (0:15)

| # | Screen | Say |
|---|---|---|
| 0.1 | Title card: "ResearchHub: demo", Roua Smida, IT430 · Tunis Business School | Hello, I am Roua Smida, and this is ResearchHub, a paper recommender that explains every recommendation. It is built on CiteULike-a, and follows three researchers: Amira, Salma and Youssef. |

## Part 1 — How interests are identified, and how recommendations are generated (2:09)

| # | Page | Action | Say |
|---|---|---|---|
| 1.1 | Login | Type Amira's email and password, **Log in** | Part 1: how ResearchHub identifies research interests. Amira is an established researcher. Her library copies the 22 papers of CiteULike researcher 503. |
| 1.2 | Profile | Sidebar **Profile** | Her profile shows what the system reads from her library, in three ways. |
| 1.3 | Profile | Point at the keywords (design, games, game, hci…) | First, TF-IDF keywords: the most distinctive words of her 22 papers, such as design, games and HCI. |
| 1.4 | Profile | Point at "Human-Computer Interaction 8 · 36%" | Second, OpenAlex topics: Human-Computer Interaction comes first, with 8 papers, or 36% of her library. |
| 1.5 | Profile | Point at the **Bubble Meter** (62) | The Bubble Meter measures how concentrated her reading is over the 24 OpenAlex fields. She scores 62 out of 100: she reads in 5 of 24 research areas, and 78% of researchers read in a tighter bubble. |
| 1.6 | Profile | Scroll to **Your interest groups** | Third, SPECTER2 groups her papers by meaning. She has two interest groups: games and design, with 17 papers, and stereotypes and affective taste, with 5. |
| 1.7 | Profile | Scroll to **Tune your interests**, point at the HCI boost | She can correct the profile herself: Human-Computer Interaction is boosted and Education is muted. |
| 1.8 | Feed | **See the effect on your feed**, point at **Method** | Recommendations come from four generators, TF-IDF, SPECTER2, item-KNN and ALS, which each propose 200 candidates. The hybrid blends their normalized scores, then a re-ranker applies the chosen mode. |
| 1.9 | Feed | Method **ALS**, point at the second paper | With ALS, the list comes from the reading patterns of 5,551 researchers. The first paper stays, but the papers below it change. |
| 1.10 | Feed | Method **Hybrid** | The hybrid is the default, because it scored best on the test set. |
| 1.11 | Profile | **Tune your interests**: **Mute** Human-Computer Interaction, **Boost** Artificial Intelligence | She can retune her profile at any time: here she mutes Human-Computer Interaction and boosts Artificial Intelligence. |
| 1.12 | Feed | **See the effect on your feed**, point at an Artificial Intelligence paper | Her feed changes at once: no Human-Computer Interaction paper is left, and all 10 are now in Artificial Intelligence. Muting a topic removes its papers before ranking, in every mode. |

## Part 2 — How recommendations are explained, the Assistant, and how the approaches compare (3:29)

| # | Page | Action | Say |
|---|---|---|---|
| 2.1 | Login | Log in as Amira | Part 2: how ResearchHub explains its recommendations, and how the methods compare. |
| 2.2 | Feed, first card | Scroll to it, **+2 more** under the footnotes | Every recommendation carries its evidence as numbered footnotes. This paper shares the keywords relationships and interactive with 4 of her papers, and 8 researchers with libraries like hers saved it. |
| 2.3 | Feed, first card | Hover the **Match** bar (TF-IDF 2%, SPECTER2 6%, ItemKNN 6%, ALS 55%, Your topics 31%) | The match bar shows how much each method added to the score. For this paper ALS adds 55%, her Human-Computer Interaction boost 31%, and the other three methods 14%. |
| 2.4 | Paper page | Click the title → **See why, and similar papers** | On the paper page, the same evidence becomes margin notes, like an annotated preprint. |
| 2.5 | Paper page | Point at a highlighted word in the abstract | The highlighted words in the abstract are the keywords she shares with this paper. |
| 2.6 | Paper page | Switch on **Words that drove the semantic match** (12 words in ink red, legend below) | Red marks the words that drove the semantic match, found with Integrated Gradients on SPECTER2. Deleting the ten darkest words lowers the similarity 13 times more than deleting ten random words. |
| 2.7 | Paper page | Point at the **A\*** badge before the authors (CHI) | The A-star badge rates the venue, CHI, not the paper. |
| 2.8 | Assistant | **Ask about this paper** | Ask about this paper opens the Assistant, which answers only from ResearchHub’s papers and evidence. |
| 2.9 | Assistant | Suggested question **Why was this paper recommended to me?**; point at "read the explanation of P10428" | Asked why this paper was recommended, it calls the explain tool and restates the same rules in plain words. All 55 claims in 10 such answers matched the evidence. |
| 2.10 | Assistant | **Stop asking about this paper** (×), type `How is prototyping used in game design?` | She then asks a research question in her own words. |
| 2.11 | Assistant | **Send**; point at **Sources** ("searched the corpus: 8 papers"); then Escape | It searches all papers by keywords and by meaning, and every claim cites a source, listed below. In our evaluation, none of 40 answers was uncited, and all 5 out-of-scope questions were refused. |
| 2.12 | XAI Lab | Sidebar **XAI Lab** | The XAI Lab compares the five methods for the same researcher, with the top 10 of each side by side. |
| 2.13 | XAI Lab | Point at "The five lists hold 38 different papers…" | For Amira, the five lists hold 38 different papers, and 28 were found by one method only. |
| 2.14 | XAI Lab | Click a hybrid paper that is in 3 lists: the drawer shows ItemKNN rank 10, ALS rank 1, Hybrid rank 1, "Not ranked by TF-IDF, SPECTER2"; then **Close** | Clicking it opens a drawer with each method’s rank for this paper, and its reasons. Item-KNN ranks it 10th, ALS and the hybrid 1st, and TF-IDF and SPECTER2 not at all. |
| 2.15 | XAI Lab | Scroll to **Overlap of the lists**, point at the SPECTER2 row | The overlap matrix shows it too: SPECTER2 shares no paper with TF-IDF, item-KNN or ALS. The closest pair is ALS and the hybrid, with a Jaccard overlap of 0.33. |
| 2.16 | Insights | Sidebar **Insights**, scroll to **Final results on the test split** | These are the final results on the test split, run once and locked, with 95% bootstrap intervals over 5,551 researchers. |
| 2.17 | Insights | Point at the Hybrid row (0.2628 [0.2552, 0.2706]) | The hybrid reaches an NDCG at 10 of 0.263, and ALS, the best single model, 0.244. Item-KNN gets 0.187, TF-IDF 0.112, SPECTER2 0.082, and popularity only 0.013. |
| 2.18 | Insights | Point at "Hybrid vs ALS: NDCG@10 difference 0.0187 [0.0163, 0.0210], +8% relative" | That is 8% better than ALS: a moderate gain, but significant after Holm correction. The hybrid wins for 1,906 researchers and loses for 1,063. |

The Assistant's answers come from the live language model (Gemini) and vary between runs; the recorder checks what the narration states (the explain tool on P10428, "searched the corpus: 8 papers", at least two sources, no extractive fallback) and stops otherwise. The evaluation numbers come from `reports/assistant_eval.json`, the deletion test from `reports/token_attribution_eval.json`.

## Part 3 — Advanced strategies and cold start (2:18)

| # | Page | Action | Say |
|---|---|---|---|
| 3.1 | Login | Log in as Amira | Part 3: the advanced strategies, which re-rank the same candidates for a different goal. |
| 3.2 | Feed | Mode **Diversity** | Diversity mode uses MMR, maximal marginal relevance, with at most 3 papers per subfield. |
| 3.3 | Feed | Drag **Explore** from 30% to 45%; "Variety counts for 45% and match for 55%" | The Explore slider sets the trade-off: at 45%, variety counts for 45% and match for 55%. On validation, diversity mode raises list diversity from 0.108 to 0.128. |
| 3.4 | Feed | Mode **Discovery** | Discovery mode leaves her main topics on purpose, and looks in sibling subfields of the same field. |
| 3.5 | Feed | Point at the "New topic for you" footnote | Each paper says so: a new topic for her, outside her usual topics but close to one she reads. On validation, 96.8% of discovery papers fall outside the user’s top topics. |
| 3.6 | Feed | Drag **Explore** back to 30% (mode returns to Diversity) | Explore trades accuracy for diversity, yet at 30%, the value tuned on validation, it costs none: NDCG at 10 0.1459 against 0.1457. |
| 3.7 | Feed | Mode **Trend**, point at the **Trend** slider (20%) — about 20 s | Trend mode moves rising subfields up, with a weight of 0.20 set on this slider. It is opt-in and never the default, because our backtest shows the trend signal is weak. |
| 3.8 | Login | Account menu → **Log out** → **Log in** as Salma | Now Salma, a cold start: she chose 3 topics when she signed up, and has saved no papers. |
| 3.9 | Feed | Point at "Your library is empty, so these papers come from the 3 topics you chose" | With an empty library, her feed can only use those topics, and it says so. |
| 3.10 | Onboarding | Open `/onboarding`: "Pick 3 papers you like" | Onboarding therefore asks for three papers first, with popular papers from her topics to choose from. On validation, topics alone give an NDCG at 10 of only 0.010, no better than popularity. |
| 3.11 | Onboarding | **Pick** three papers | She picks three papers she knows; they also start her library. |
| 3.12 | Feed | **Show my recommendations** | Three clicks later, she gets the full hybrid, with every method and mode switched on. |
| 3.13 | Feed, first card | Point at its footnotes | Each paper is explained from the start: 6 researchers with libraries like hers saved this one, and it is in Artificial Intelligence. |

## Part 4 — The living dataset and the Research Map (1:32)

| # | Page | Action | Say |
|---|---|---|---|
| 4.1 | Login | Log in as Youssef | Part 4: Youssef, a new researcher with only 3 saved papers on recommender systems. |
| 4.2 | Profile | Sidebar **Profile**: keywords of his 3 papers, Information Systems 3 · 100%, Bubble Meter 100 | Even 3 papers give him a profile: keywords such as recommender systems and collaborative filtering, all in Information Systems. |
| 4.3 | Feed | Sidebar **Feed**, point at the first paper | His feed already fits: the first paper is Item-based collaborative filtering recommendation algorithms. On validation, 3 saved papers recover 70% of the accuracy of a full library. |
| 4.4 | Feed | **Save**, then **Thumbs up** on the first card | He saves it and votes it up. |
| 4.5 | Paper page | Title → **See why, and similar papers** → type `demo recsys` in **New tag** → **Add** | He also adds a tag of his own. |
| 4.6 | Library | Sidebar **Library**: Saved papers 4, Votes 1, Added tags 1 | CiteULike-a is a frozen 2010 snapshot, but ResearchHub keeps it alive. His contributions counter now shows 4 saved papers, 1 vote and 1 added tag. |
| 4.7 | Insights | Sidebar **Insights** → **Papers per year and field trends** | Insights describes the dataset itself: papers per year in each field, from OpenAlex publication years. |
| 4.8 | Insights | **Bubble Meter of all researchers**: "you are here (100)" | On the Bubble Meter of all 5,551 researchers, he is here, at 100, with the 814 who read in a single field. |
| 4.9 | Insights | **Research Map** (10–15 s) | Last, the Research Map places all 16,980 papers by meaning, with his library and recommendations marked. Interests, recommendations, explanations, and a dataset that keeps growing: that is ResearchHub. |

Cut to make room for the Assistant (Part 2): the TF-IDF method switch and the profile restore of Part 1 (each part starts from `make demo-reset`), the "Similar papers" step and the "pointing highlights it" step of Part 2, and one sentence each of 1.6, 2.2, 2.15, 3.6, 4.6 and 4.7.

---

## Making the video

```bash
docker compose up -d
cd frontend && npm run demo:record        # title card + 4 parts; runs make demo-reset before each part and at the end
cd .. && .venv/bin/python scripts/demo_video.py   # MP4s, ASS/SRT subtitles, demo_full*.mp4, voiceover_script.md
```

- The recorder (Playwright Chromium) uses a 1920 × 1080 viewport with the page at 110% zoom, a visible cursor with a click ripple, smooth mouse moves and scrolls, and typing at 80 ms per key.
- After each step it holds still for its sentences at 2.4 words per second (at least 2.5 s). Page loads happen outside those holds, and `demo_video.py` cuts them out.
- The output goes to `docs/demo/video/`: `part1.mp4` … `part4.mp4` and `demo_full.mp4`; the `_subtitled` versions; `.ass` and `.srt` files; and `voiceover_script.md`.
- The MP4s and the raw recordings are git-ignored.

## Shot list (slides)

These are saved by `npm run demo:tour` into `docs/slides_assets/` (1600 × 1000).

| File | Step | Shows |
|---|---|---|
| `01_landing.png` | — | Landing page with a real explained recommendation |
| `02_profile.png` | 1.3–1.5 | Profile: keywords, topics, Bubble Meter 62 |
| `03_feed_footnotes.png` | 2.2–2.3 | Feed with footnotes and the contribution bar breakdown |
| `04_paper_margin_notes.png` | 2.4–2.5 | Paper page with highlighted keywords and margin notes |
| `05_xai_lab.png` | 2.7 | XAI Lab: five methods side by side |
| `09_insights_test_table.png` | 2.11 | Final test table with 95% CIs |
| `08_discovery.png` | 3.5 | Feed in Discovery mode |
| `07_onboarding.png` | 3.10 | Onboarding: "Pick 3 papers you like" |
| `06_insights_research_map.png` | 4.9 | Research Map |

## Where the numbers come from

- Test results, CIs and significance (0.263, 0.244, 0.187, 0.112, 0.082, 0.013, +8%, 1,906 wins / 1,063 losses, Holm): `reports/metrics_test.json` (`warm` and `significance`).
- Validation results for the modes and cold start (ILD 0.108 → 0.128, NDCG 0.146 vs 0.161, MMR at 30% explore 0.1459 vs 0.1457, 96.8%, 0.010, 70%): the report, §7.6 and §9.
- Muting removes a topic's papers before ranking, in every mode: `engine/reranker.py` (`TopicPreferences`).
- The explanation rules: the report, §8.2. Word attribution (13 times, 0.126 vs 0.010): `reports/token_attribution_eval.json`, report §8.6. Venue ranks: `reports/venue_ranks.json`, report §8.7.
- The Assistant (55 claims, 40 answers uncited 0, 5 of 5 refusals): `reports/assistant_eval.json`, report §8.8.
- Profile, XAI Lab, footnote and counter values: the live app for these personas, checked on screen by `demo_record.mjs` and `demo_tour.mjs`.
