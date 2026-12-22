"""VAL-only evaluation of what the OpenAlex enrichment changes: topics, cold start from topics, trend mode.

Everything is fitted on TRAIN and scored on VAL; the test split is never read. The core models and
the hybrid weights are frozen (artifacts/hybrid_weights.json, ALS parameters of metrics_val.json):
only the topic provider and the re-ranker inputs change.

1. topic_source_comparison : k-means topics vs OpenAlex subfields, side by side, for the modes that
   use topics: diversity (MMR lambda 0.7 + at most 3 papers per topic), the MMR curve (lambda 1.0 to
   0.5) and discovery (sibling topics). "outside top topics" is measured with each source's own topics.
2. cold_start_users_topics : new-user scenario A ("picked topics": the 3 most frequent train topics)
   with each topic source, on the same simulated users as pipeline/eval_profiles_coldstart.py.
3. trend_mode              : relevance + beta x subfield trend score, beta in {0, 0.1, 0.2, 0.3}:
   NDCG@10 and the share of recommendations from emerging subfields; plus a year-filter check
   (trend mode with year >= 2005 must return no paper published earlier).

Output: three keys added to reports/metrics_val.json (the rest of the file is left as it is).

Run from the repository root:
    OPENBLAS_NUM_THREADS=1 python pipeline/evaluate_openalex.py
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
from engine.data import (  # noqa: E402
    ARTIFACTS_DIR, N_PAPERS, N_USERS, REPORTS_DIR, items_by_user, load_cold_papers, load_papers, load_split, paper_texts,
)
from engine.duplicates import load_twins  # noqa: E402
from engine.hybrid import HybridRecommender  # noqa: E402
from engine.metadata import load_metadata  # noqa: E402
from engine.reranker import ColdStartProfile, Filters, Reranker, user_topic_profile  # noqa: E402
from engine.topics import NO_TOPIC, load_topic_assignment  # noqa: E402
from engine.trends import load_trend_provider  # noqa: E402
from pipeline.eval_profiles_coldstart import MIN_TRAIN_PAPERS, N_PICKED_TOPICS  # noqa: E402

DIVERSITY_LAMBDA = 0.7
TREND_BETAS = (0.0, 0.1, 0.2, 0.3)
YEAR_FILTER_FROM = 2005
REPORT_KEYS = ["NDCG@10", "Recall@10", "diversity@10", "coverage@10", "novelty@10", "outside_top_topics@10", "n_users"]


def summary(result: dict, **extra) -> dict:
    return {key: result[key] for key in REPORT_KEYS if key in result} | extra


def fit_hybrid(train, texts, embeddings) -> tuple[HybridRecommender, MostPopularRecommender]:
    """The frozen core: the four generators on TRAIN, with the saved ALS parameters and hybrid weights."""
    report = json.loads((REPORTS_DIR / "metrics_val.json").read_text())
    als_params = {k: v for k, v in report["als_best"].items() if k in ("factors", "alpha", "regularization", "iterations")}
    generators = {"tfidf": ev.fit_timed(TfidfRecommender(texts), train)[0],
                  "specter2": ev.fit_timed(Specter2Recommender(embeddings), train)[0],
                  "itemknn": ev.fit_timed(ItemKnnRecommender(), train)[0],
                  "als": ev.fit_timed(AlsRecommender(**als_params), train)[0]}
    hybrid = HybridRecommender(generators)
    hybrid.twins = ev.TWINS
    hybrid.fit(train)
    hybrid.set_weights(json.loads((ARTIFACTS_DIR / "hybrid_weights.json").read_text())["weights"])
    hybrid.enable_cache()            # candidate tables are the same for every topic source and mode
    return hybrid, ev.fit_timed(MostPopularRecommender(), train)[0]


def context_for(topics, embeddings, novelty, libraries, users) -> ev.EvalContext:
    """Evaluation context whose 'outside top topics' uses this topic source."""
    top_topics = {u: user_topic_profile(libraries[u], topics)[0] for u in users}
    return ev.EvalContext(embeddings, novelty, None, top_topics, topics.paper_topic)


def compare_sources(hybrid, popular, embeddings, novelty, libraries, val_by_user, warm_mask) -> dict:
    """Diversity, MMR curve and discovery with k-means topics vs OpenAlex subfields."""
    n_warm = int(warm_mask.sum())
    out = {"definition": "VAL, warm papers; diversity = MMR on centred SPECTER2 + max 3 papers per topic; "
                         "outside_top_topics uses each source's own topics", "sources": {}}
    for source in ("kmeans", "openalex"):
        topics = load_topic_assignment(source)
        reranker = Reranker(hybrid, topics, embeddings, popular.popularity)
        ctx = context_for(topics, embeddings, novelty, libraries, val_by_user)
        rows = {"n_topics": len(set(topics.paper_topic.tolist()) - {NO_TOPIC}),
                "n_parents": len(set(topics.topic_parent.values())),
                "interest": summary(ev.evaluate(ev.reranker_fn(reranker, warm_mask, mode="interest"), val_by_user, n_warm, ctx)),
                "mmr_curve": []}
        print(f"\n{source}: {rows['n_topics']} topics, {rows['n_parents']} parents")
        for lam in ev.MMR_LAMBDAS:
            result = summary(ev.evaluate(ev.reranker_fn(reranker, warm_mask, mode="diversity", explore_lambda=lam),
                                         val_by_user, n_warm, ctx), **{"lambda": lam})
            rows["mmr_curve"].append(result)
            print(f"  diversity lambda {lam:.1f}: NDCG@10 {result['NDCG@10']:.4f}  ILD {result['diversity@10']:.4f}  "
                  f"coverage {result['coverage@10']:.4f}")
        rows["diversity"] = next(r for r in rows["mmr_curve"] if r["lambda"] == DIVERSITY_LAMBDA)
        rows["discovery"] = summary(ev.evaluate(ev.reranker_fn(reranker, warm_mask, mode="discovery"), val_by_user, n_warm, ctx))
        print(f"  discovery: NDCG@10 {rows['discovery']['NDCG@10']:.4f}  ILD {rows['discovery']['diversity@10']:.4f}  "
              f"outside top topics {rows['discovery']['outside_top_topics@10']:.1%} "
              f"(interest {rows['interest']['outside_top_topics@10']:.1%})  novelty {rows['discovery']['novelty@10']:.2f}")
        out["sources"][source] = rows
    return out


def cold_start_topics(hybrid, popular, embeddings, novelty, libraries, val_by_user, warm_mask) -> dict:
    """Scenario A (3 picked topics) with each topic source, same users and candidates as before."""
    users = {u: r for u, r in val_by_user.items() if len(libraries.get(u, [])) >= MIN_TRAIN_PAPERS}
    n_warm = int(warm_mask.sum())
    masks = {}

    def mask_of(user_id: int) -> np.ndarray:
        if user_id not in masks:
            mask = warm_mask.copy()
            mask[libraries[user_id]] = False
            masks[user_id] = mask
        return masks[user_id]

    out = {"definition": f"VAL, simulated new users (>= {MIN_TRAIN_PAPERS} train papers): profile = centroids of their "
                         f"{N_PICKED_TOPICS} most frequent train topics; candidates = warm papers minus the full train library",
           "n_users": len(users), "results": {}}
    print("\nCold start, scenario A (picked topics)")
    ctx = ev.EvalContext(embeddings, novelty)
    for source in ("kmeans", "openalex"):
        topics = load_topic_assignment(source)
        reranker = Reranker(hybrid, topics, embeddings, popular.popularity)
        picked = {u: user_topic_profile(libraries[u], topics, N_PICKED_TOPICS)[0] for u in users}

        def recommend(u, reranker=reranker, picked=picked):
            return [i.paper_id for i in reranker.recommend(ColdStartProfile(topic_ids=picked[u]), ev.K_MAX,
                                                           mode="cold_start", candidate_mask=mask_of(u))]
        result = summary(ev.evaluate(recommend, users, n_warm, ctx), n_topics=len(set(topics.paper_topic.tolist())))
        out["results"][source] = result
        print(f"  {source:<9} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}  "
              f"coverage {result['coverage@10']:.4f}")
    return out


def trend_mode(hybrid, popular, embeddings, novelty, libraries, val_by_user, warm_mask) -> dict:
    """Trend mode on VAL for several beta, and an end-to-end check of the year filter."""
    topics = load_topic_assignment("openalex")
    provider = load_trend_provider()
    metadata = load_metadata()
    reranker = Reranker(hybrid, topics, embeddings, popular.popularity, metadata=metadata, trend_provider=provider)
    emerging = np.array(provider.emerging, dtype=np.int64)
    n_warm = int(warm_mask.sum())
    ctx = context_for(topics, embeddings, novelty, libraries, val_by_user)
    out = {"definition": "VAL, warm papers; score = hybrid relevance + beta x subfield trend score "
                         "(slope / mean over the window, 0 for unsupported subfields)",
           "window": provider.years, "emerging_subfield_ids": provider.emerging, "betas": []}
    print("\nTrend mode (OpenAlex subfields)")
    for beta in TREND_BETAS:
        lists: list[np.ndarray] = []

        def recommend(u, beta=beta, lists=lists):
            ranked = [i.paper_id for i in reranker.recommend(u, ev.K_MAX, mode="trend", trend_beta=beta,
                                                             candidate_mask=warm_mask)]
            lists.append(np.array(ranked[:10], dtype=np.int64))
            return ranked
        result = ev.evaluate(recommend, val_by_user, n_warm, ctx)
        top10 = np.concatenate(lists)
        share = float(np.isin(topics.paper_topic[top10], emerging).mean())
        out["betas"].append(summary(result, beta=beta, emerging_share=share))
        print(f"  beta {beta:.1f}: NDCG@10 {result['NDCG@10']:.4f}  from emerging subfields {share:.1%}")

    sample = list(val_by_user)[:500]
    recommended = []
    for user_id in sample:
        items = reranker.recommend(user_id, 10, mode="trend", trend_beta=0.2, candidate_mask=warm_mask,
                                   filters=Filters(year_min=YEAR_FILTER_FROM))
        recommended += [item.paper_id for item in items]
    published = metadata["publication_year"].astype("Float64").iloc[recommended]
    known = published.dropna()
    out["year_filter_check"] = {"filter": f"year >= {YEAR_FILTER_FROM}", "users": len(sample),
                                "recommendations": int(len(published)), "with_known_year": int(len(known)),
                                "published_before": int((known < YEAR_FILTER_FROM).sum()),
                                "unknown_year_kept": int(published.isna().sum())}
    print(f"  year filter: {out['year_filter_check']}")
    return out


def main() -> None:
    started = time.perf_counter()
    ev.TWINS = load_twins()
    train, val = load_split("train"), load_split("val")
    embeddings = np.load(EMBEDDINGS_PATH)
    warm_mask = np.ones(N_PAPERS, dtype=bool)
    warm_mask[load_cold_papers()] = False
    val_by_user = items_by_user(val)
    libraries = items_by_user(train)
    novelty = metrics.self_information(np.bincount(train["paper_id"], minlength=N_PAPERS), N_USERS)
    hybrid, popular = fit_hybrid(train, paper_texts(load_papers()), embeddings)

    comparison = compare_sources(hybrid, popular, embeddings, novelty, libraries, val_by_user, warm_mask)
    cold = cold_start_topics(hybrid, popular, embeddings, novelty, libraries, val_by_user, warm_mask)
    trend = trend_mode(hybrid, popular, embeddings, novelty, libraries, val_by_user, warm_mask)

    path = REPORTS_DIR / "metrics_val.json"
    report = json.loads(path.read_text())
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["topic_source_comparison"] = comparison | {"created_at": stamp}
    report["cold_start_users_topics"] = cold | {"created_at": stamp}
    report["trend_mode"] = trend | {"created_at": stamp}
    path.write_text(json.dumps(report, indent=2))
    print(f"\nAdded topic_source_comparison, cold_start_users_topics, trend_mode to reports/metrics_val.json "
          f"({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
