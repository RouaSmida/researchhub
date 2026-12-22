"""Two VAL-only studies that complete the report: the SPECTER2 profile ablation and cold start for NEW USERS.

Everything is fitted on TRAIN and scored on VAL; the test split is never read.

1. profile_ablation
   SPECTER2 with the multi-interest profile (k-means, k = min(4, 1 + n // 15) centroids, score = max
   cosine over centroids) against a plain mean profile (one centroid = the mean of the user's train
   vectors). Both rank every warm paper outside the user's train library; relevant = val items.
   Reported for all val users and for the users with >= 15 train papers, the only ones for whom the
   two profiles differ (below 15 papers the multi-interest profile IS the mean).

2. cold_start_users (simulated)
   Dataset users with >= 10 train papers and val items play new researchers. They rank every warm
   paper except their FULL train library (so a hit is a genuinely new paper); relevant = val items.
     A "picked topics" : Reranker cold_start mode with their 3 most frequent train topics
                         (current topic provider), i.e. what a new user who ticks 3 topics gets.
     B "a few saves"   : the hybrid fed only 3 random train papers (numpy seed 42), the path a portal
                         user with 3 saves takes (every generator's score_library, ALS fold-in).
     C "popular only"  : MostPopular.
     Upper reference   : the hybrid with the full train library (the normal warm setting).

Output: two keys added to reports/metrics_val.json (the rest of the file is left as it is).

Run from the repository root:
    python pipeline/eval_profiles_coldstart.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` and `pipeline` importable

import pipeline.evaluate as ev  # noqa: E402
from engine import metrics  # noqa: E402
from engine.baselines import MostPopularRecommender  # noqa: E402
from engine.cf_als import AlsRecommender  # noqa: E402
from engine.cf_itemknn import ItemKnnRecommender  # noqa: E402
from engine.content_semantic import EMBEDDINGS_PATH, Specter2Recommender  # noqa: E402
from engine.content_tfidf import TfidfRecommender  # noqa: E402
from engine.data import N_PAPERS, N_USERS, REPORTS_DIR, items_by_user, load_cold_papers, load_papers, load_split, paper_texts  # noqa: E402
from engine.duplicates import load_twins  # noqa: E402
from engine.hybrid import HybridRecommender  # noqa: E402
from engine.reranker import ColdStartProfile, Reranker, user_topic_profile  # noqa: E402
from engine.topics import load_topic_assignment  # noqa: E402

MIN_TRAIN_PAPERS = 10
N_PICKED_TOPICS = 3
N_FEW_SAVES = 3
SEED = 42
MULTI_INTEREST_MIN_PAPERS = 15   # n_interests() gives k >= 2 from 15 papers on


class MeanProfileSpecter2(Specter2Recommender):
    """SPECTER2 with ONE centroid per user: the normalised mean of their train vectors."""

    name = "SPECTER2 (mean profile)"

    def score(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_centroids:
            mean = self.embeddings[self.train_libraries[user_id]].mean(axis=0)
            self.user_centroids[user_id] = (mean / np.linalg.norm(mean))[None, :]
        return (self.embeddings @ self.user_centroids[user_id].T).ravel()


def summary(result: dict) -> dict:
    """The few metrics the report uses, plus the user count."""
    keys = ["NDCG@10", "Recall@10", "Precision@10", "HitRate@10", "diversity@10", "coverage@10", "novelty@10", "n_users"]
    return {key: result[key] for key in keys if key in result}


def print_row(label: str, result: dict) -> None:
    print(f"  {label:<34} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}  "
          f"ILD {result['diversity@10']:.4f}  coverage {result['coverage@10']:.4f}  users {result['n_users']}")


def profile_ablation(train, val_by_user, embeddings, warm_mask, ctx) -> dict:
    """Multi-interest vs mean SPECTER2 profile on warm VAL, for all users and for users with k >= 2."""
    n_warm = int(warm_mask.sum())
    train_sizes = train.groupby("user_id").size()
    multi_users = {u: r for u, r in val_by_user.items() if train_sizes.get(u, 0) >= MULTI_INTEREST_MIN_PAPERS}
    out = {"definition": "SPECTER2 on warm VAL; multi-interest = k-means centroids (k = min(4, 1 + n // 15)), "
                         "score = max cosine; mean = one centroid. ILD on raw SPECTER2 cosine.",
           "all_users": {}, f"users_with_{MULTI_INTEREST_MIN_PAPERS}+_train_papers": {}}
    print("\nProfile ablation (SPECTER2, warm VAL)")
    for model in [ev.fit_timed(Specter2Recommender(embeddings), train)[0],
                  ev.fit_timed(MeanProfileSpecter2(embeddings), train)[0]]:
        label = "multi-interest" if type(model) is Specter2Recommender else "mean"
        for scope, users in [("all_users", val_by_user), (f"users_with_{MULTI_INTEREST_MIN_PAPERS}+_train_papers", multi_users)]:
            result = summary(ev.evaluate(ev.model_fn(model, warm_mask), users, n_warm, ctx))
            out[scope][label] = result
            print_row(f"{label} / {scope}", result)
    return out


def cold_start_users(train, val_by_user, texts, embeddings, warm_mask, ctx, topics) -> dict:
    """Scenarios A, B, C and the full-library hybrid for simulated new users."""
    libraries = items_by_user(train)
    users = {u: r for u, r in val_by_user.items() if len(libraries.get(u, [])) >= MIN_TRAIN_PAPERS}
    n_warm = int(warm_mask.sum())
    masks = {}

    def mask_of(user_id: int) -> np.ndarray:
        """Warm papers minus the user's FULL train library (cached; one boolean vector per user)."""
        if user_id not in masks:
            mask = warm_mask.copy()
            mask[libraries[user_id]] = False
            masks[user_id] = mask
        return masks[user_id]

    print(f"\nFitting TF-IDF, SPECTER2, ItemKNN, ALS, MostPopular on train ({len(users):,} simulated users)")
    started = time.perf_counter()
    als_params = {k: v for k, v in json.loads((REPORTS_DIR / "metrics_val.json").read_text())["als_best"].items()
                  if k in ("factors", "alpha", "regularization", "iterations")}
    popular = ev.fit_timed(MostPopularRecommender(), train)[0]
    generators = {"tfidf": ev.fit_timed(TfidfRecommender(texts), train)[0],
                  "specter2": ev.fit_timed(Specter2Recommender(embeddings), train)[0],
                  "itemknn": ev.fit_timed(ItemKnnRecommender(), train)[0],
                  "als": ev.fit_timed(AlsRecommender(**als_params), train)[0]}
    hybrid = HybridRecommender(generators)
    hybrid.twins = ev.TWINS
    hybrid.fit(train)
    weights = json.loads((ev.ARTIFACTS_DIR / "hybrid_weights.json").read_text())["weights"]
    hybrid.set_weights(weights)
    reranker = Reranker(hybrid, topics, embeddings, popular.popularity)
    print(f"  fitted in {time.perf_counter() - started:.0f}s; ALS {als_params}; hybrid weights {weights}")

    rng = np.random.default_rng(SEED)
    few_saves = {u: rng.choice(libraries[u], size=N_FEW_SAVES, replace=False) for u in users}
    picked_topics = {u: user_topic_profile(libraries[u], topics, N_PICKED_TOPICS)[0] for u in users}

    def scenario_a(u):
        return [item.paper_id for item in reranker.recommend(ColdStartProfile(topic_ids=picked_topics[u]), ev.K_MAX,
                                                             mode="cold_start", candidate_mask=mask_of(u))]

    scenarios = [
        ("A_picked_topics", f"profile = centroids of the user's {N_PICKED_TOPICS} most frequent train topics "
                            f"({topics.source} topics), Reranker cold_start mode", scenario_a),
        ("B_few_saves", f"hybrid fed {N_FEW_SAVES} random train papers (seed {SEED}), score_library path",
         lambda u: hybrid.recommend_for_library(few_saves[u], ev.K_MAX, candidate_mask=mask_of(u))),
        ("C_popular_only", "MostPopular",
         lambda u: popular.recommend(u, ev.K_MAX, candidate_mask=mask_of(u))),
        ("hybrid_full_library", "upper reference: hybrid with the full train library",
         lambda u: hybrid.recommend(u, ev.K_MAX, candidate_mask=mask_of(u))),
    ]
    out = {"definition": (f"VAL only, simulated: dataset users with >= {MIN_TRAIN_PAPERS} train papers act as new users; "
                          "candidates = warm papers minus their full train library; relevant = their val items."),
           "n_users": len(users), "topic_source": topics.source, "seed": SEED, "results": {}}
    print("\nCold start for new users (VAL, simulated)")
    for key, description, recommend in scenarios:
        result = summary(ev.evaluate(recommend, users, n_warm, ctx)) | {"description": description}
        out["results"][key] = result
        print_row(key, result)
    return out


def main() -> None:
    ev.TWINS = load_twins()
    train, val = load_split("train"), load_split("val")
    embeddings = np.load(EMBEDDINGS_PATH)
    topics = load_topic_assignment()
    texts = paper_texts(load_papers())
    warm_mask = np.ones(N_PAPERS, dtype=bool)
    warm_mask[load_cold_papers()] = False
    val_by_user = items_by_user(val)
    train_counts = np.bincount(train["paper_id"], minlength=N_PAPERS)
    ctx = ev.EvalContext(embeddings, metrics.self_information(train_counts, N_USERS))

    ablation = profile_ablation(train, val_by_user, embeddings, warm_mask, ctx)
    cold = cold_start_users(train, val_by_user, texts, embeddings, warm_mask, ctx, topics)

    path = REPORTS_DIR / "metrics_val.json"
    report = json.loads(path.read_text())
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["profile_ablation"] = ablation | {"created_at": stamp}
    report["cold_start_users"] = cold | {"created_at": stamp}
    path.write_text(json.dumps(report, indent=2))
    print(f"\nAdded profile_ablation and cold_start_users to {path.relative_to(REPORTS_DIR.parent)}")


if __name__ == "__main__":
    main()
