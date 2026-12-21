"""Fit every strategy on TRAIN and evaluate on VAL: single strategies, hybrid, re-ranker modes, cold start.

Scenarios (VAL only; the test split stays untouched until the single final run)
- warm_val     : each user ranks every warm paper not in their train set; relevant = their val items.
                 Random, MostPopular, TF-IDF, SPECTER2, ItemKNN, ALS and the Hybrid.
- als_grid     : factors {128, 192, 256} x alpha {40, 60, 80} x regularization {0.01, 0.05},
                 chosen by NDCG@10 (an earlier 32/64/128 x 20/40 grid peaked at its edge).
- als_factor_check : factors 384 and 512 at the best alpha/regularization, because 256 sat on the
                 grid edge. A larger model replaces the grid winner only if it gains at least
                 ALS_MIN_GAIN NDCG@10; otherwise the report notes "diminishing returns".
- hybrid       : weights tuned on val by grid search (step 0.1) for NDCG@10.
- mmr_curve    : diversity mode for lambda 1.0 ... 0.5 (accuracy vs diversity vs coverage), with the
                 MMR penalty on mean-centred SPECTER2 cosine; mmr_curve_raw_cosine repeats it on raw
                 cosine, to show why centring is needed (raw cosines are all ~0.8-0.95).
- discovery    : discovery mode, incl. the share of recommendations outside the user's top topics.
- cold_start   : users with cold_test items rank ONLY the 849 cold papers. Random, TF-IDF,
                 SPECTER2 and the Hybrid (its content components still work on cold papers).
                 MostPopular, ItemKNN and ALS cannot score papers that nobody saved in train.
- tag_ablation : TF-IDF with item tags appended vs without. Caveat: item-tag.dat pools the tags of
                 ALL users (val/test users included), so "with tags" is optimistic by construction.

- twins        : how many held-out pairs and top-10 recommendations the confirmed-duplicate rule
                 (engine/duplicates.py) affects. Every strategy applies the rule; a held-out paper that
                 is the twin of a train paper stays in the relevant set, so it is a miss for every
                 strategy alike (the frozen split is not edited).

Metrics: Precision, Recall, NDCG, MAP, MRR, HitRate at K = 5, 10, 20; at K = 10 also catalog coverage,
intra-list diversity, novelty and serendipity (relevant papers in the top-10 that MostPopular's
top-50 for that user does not contain, divided by 10).

Outputs: reports/metrics_val.json and .csv; artifacts (tfidf_*, itemknn_topk.npz, als_model.npz,
popularity.json, hybrid_weights.json). Needs data/splits/*, artifacts/specter2_embeddings.npy
(pipeline/build_embeddings.py) and artifacts/topics_kmeans.json (pipeline/build_topics.py).

Run from the repository root:
    python pipeline/evaluate.py               # VAL: tune, evaluate, save artifacts (as above)
    python pipeline/evaluate.py --rehearsal   # final-test code fitted on train, scored on VAL (no lock)
    python pipeline/evaluate.py --test        # the single final run on TEST (pipeline/final_test.py);
                                              # writes reports/TEST_LOCK, refuses to rerun without --force
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine import metrics  # noqa: E402
from engine.base import Recommender  # noqa: E402
from engine.baselines import MostPopularRecommender, RandomRecommender  # noqa: E402
from engine.cf_als import AlsRecommender  # noqa: E402
from engine.cf_itemknn import ItemKnnRecommender  # noqa: E402
from engine.content_semantic import EMBEDDINGS_PATH, Specter2Recommender  # noqa: E402
from engine.content_tfidf import TfidfRecommender  # noqa: E402
from engine.data import (  # noqa: E402
    ARTIFACTS_DIR, N_PAPERS, N_USERS, PROCESSED_DIR, REPORTS_DIR,
    items_by_user, load_cold_papers, load_papers, load_split, paper_texts,
)
from engine.duplicates import NO_TWINS, Twins, load_twins  # noqa: E402
from engine.hybrid import HybridRecommender, tune_weights  # noqa: E402
from engine.reranker import Reranker, user_topic_profile  # noqa: E402
from engine.topics import KMEANS_PATH, NO_TOPIC, load_topic_assignment  # noqa: E402

K_MAX = max(metrics.K_VALUES)
ALS_GRID_VALUES = {"factors": (128, 192, 256), "alpha": (40.0, 60.0, 80.0), "regularization": (0.01, 0.05)}
ALS_GRID = [
    {"factors": f, "alpha": a, "regularization": r}
    for f in ALS_GRID_VALUES["factors"] for a in ALS_GRID_VALUES["alpha"] for r in ALS_GRID_VALUES["regularization"]
]
ALS_EXTRA_FACTORS = (384, 512)
ALS_MIN_GAIN = 0.005   # NDCG@10 a bigger (slower, heavier) ALS model must add to be kept
MMR_LAMBDAS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
SERENDIPITY_POPULAR_DEPTH = 50
LATENCY_SAMPLE_USERS = 500


# --------------------------------------------------------------------------- #
# Evaluation loop
# --------------------------------------------------------------------------- #
@dataclass
class EvalContext:
    """Everything the metrics need besides the lists themselves."""

    embeddings: np.ndarray
    novelty_per_paper: np.ndarray
    popular_top: dict[int, set[int]] | None = None   # MostPopular's top-50 per user (serendipity)
    user_top_topics: dict[int, list[int]] | None = None
    paper_topic: np.ndarray | None = None


def evaluate(
    recommend_fn: Callable[[int], np.ndarray],
    relevant_by_user: dict[int, np.ndarray],
    n_candidates: int,
    ctx: EvalContext,
) -> dict[str, float]:
    """Mean accuracy metrics over users, beyond-accuracy metrics at K = 10, and scoring latency."""
    rows, top10_lists, latencies_ms, serendipity, outside_share = [], [], [], [], []
    for user_id, relevant in relevant_by_user.items():
        started = time.perf_counter()
        recommended = np.asarray(recommend_fn(user_id), dtype=np.int64)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        relevant_set = set(relevant.tolist())
        rows.append(metrics.user_accuracy(recommended, relevant_set))
        top10 = recommended[:10]
        top10_lists.append(top10)
        if ctx.popular_top is not None:
            unexpected_hits = [p for p in top10 if p in relevant_set and p not in ctx.popular_top[user_id]]
            serendipity.append(len(unexpected_hits) / 10)
        if ctx.user_top_topics is not None and len(top10):
            topics = ctx.paper_topic[top10]
            known = topics != NO_TOPIC
            outside = known & ~np.isin(topics, ctx.user_top_topics[user_id])
            outside_share.append(outside.sum() / max(known.sum(), 1))

    result = pd.DataFrame(rows).mean().to_dict()
    result["coverage@10"] = metrics.catalog_coverage(top10_lists, n_candidates)
    result["diversity@10"] = float(np.mean([metrics.intra_list_diversity(top10, ctx.embeddings) for top10 in top10_lists]))
    result["novelty@10"] = float(np.mean([ctx.novelty_per_paper[top10].mean() for top10 in top10_lists if len(top10)]))
    if serendipity:
        result["serendipity@10"] = float(np.mean(serendipity))
    if outside_share:
        result["outside_top_topics@10"] = float(np.mean(outside_share))
    result["score_ms_mean"] = float(np.mean(latencies_ms))
    result["score_ms_p95"] = float(np.percentile(latencies_ms, 95))
    result["n_users"] = len(relevant_by_user)
    return result


def model_fn(model: Recommender, mask: np.ndarray) -> Callable[[int], np.ndarray]:
    return lambda user_id: model.recommend(user_id, K_MAX, exclude_seen=True, candidate_mask=mask)


def reranker_fn(reranker: Reranker, mask: np.ndarray, **options) -> Callable[[int], np.ndarray]:
    return lambda user_id: [item.paper_id for item in reranker.recommend(user_id, K_MAX, candidate_mask=mask, **options)]


def grid_edges(best: dict) -> list[str]:
    """Hyper-parameters whose best value is the smallest or largest value tried (optimum maybe outside)."""
    return [name for name, values in ALS_GRID_VALUES.items() if best[name] in (min(values), max(values))]


def als_factor_check(grid_best: AlsRecommender, grid_ndcg: float, grid_fit: float, train: pd.DataFrame,
                     val_by_user: dict, n_warm: int, ctx: "EvalContext", warm_mask: np.ndarray):
    """Try bigger factor counts past the grid edge; keep one only if it gains >= ALS_MIN_GAIN NDCG@10.

    Returns (model to keep, its NDCG@10, its fit seconds, a report entry).
    """
    keep, keep_ndcg, keep_fit = grid_best, grid_ndcg, grid_fit
    tried = []
    for factors in ALS_EXTRA_FACTORS:
        params = {"factors": factors, "alpha": grid_best.params["alpha"],
                  "regularization": grid_best.params["regularization"]}
        model, seconds = fit_timed(AlsRecommender(**params), train)
        result = evaluate(model_fn(model, warm_mask), val_by_user, n_warm, ctx)
        gain = result["NDCG@10"] - grid_ndcg
        tried.append(params | {"NDCG@10": result["NDCG@10"], "gain_vs_grid_best": gain,
                               "fit_seconds": round(seconds, 2), "factor_bytes": model.artifact_nbytes()})
        print(f"  factors {factors}: NDCG@10 {result['NDCG@10']:.4f} (gain {gain:+.4f}), fit {seconds:.0f}s")
        if gain >= ALS_MIN_GAIN and result["NDCG@10"] > keep_ndcg:
            keep, keep_ndcg, keep_fit = model, result["NDCG@10"], seconds
    if keep is grid_best:
        note = (f"diminishing returns: factors {list(ALS_EXTRA_FACTORS)} add less than {ALS_MIN_GAIN} NDCG@10 "
                f"over {grid_best.params['factors']}, so the smaller model is kept")
    else:
        note = f"factors {keep.params['factors']} kept: gains at least {ALS_MIN_GAIN} NDCG@10 over the grid best"
    print(f"  -> {note}")
    return keep, keep_ndcg, keep_fit, {"min_gain": ALS_MIN_GAIN, "grid_best_NDCG@10": grid_ndcg,
                                        "tried": tried, "kept_factors": keep.params["factors"], "note": note}


TWINS: Twins = NO_TWINS   # set in main(): confirmed duplicates, applied to every fitted model


def fit_timed(model: Recommender, train: pd.DataFrame) -> tuple[Recommender, float]:
    model.twins = TWINS
    started = time.perf_counter()
    model.fit(train)
    return model, time.perf_counter() - started


def twin_effect(models: dict[str, Recommender], train: pd.DataFrame, heldout: pd.DataFrame,
                mask: np.ndarray) -> dict:
    """Held-out pairs that are twins of a train paper, and the top-10 slots the rule changes per strategy.

    Only users with a twin of one of their train papers can be affected, so only they are re-ranked
    without the rule, to count the twins that would otherwise have been recommended.
    """
    libraries = items_by_user(train)
    affected_users = [u for u, papers in libraries.items() if len(TWINS.twins_of(papers))]
    twins_by_user = {u: set(TWINS.twins_of(libraries[u]).tolist()) for u in affected_users}
    heldout_twins = int(sum(p in twins_by_user.get(u, ()) for u, p in zip(heldout["user_id"], heldout["paper_id"])))
    recommended = {}
    for name, model in models.items():
        cache = getattr(model, "_cache", None)
        if cache is not None:
            model._cache = None
        model.twins = NO_TWINS
        recommended[name] = int(sum(len(twins_by_user[u] & set(model.recommend(u, 10, candidate_mask=mask).tolist()))
                                    for u in affected_users))
        model.twins = TWINS
        if cache is not None:
            model._cache = cache
    return {"confirmed_pairs": len(TWINS), "users_with_a_twin_of_a_train_paper": len(affected_users),
            "heldout_pairs_that_are_twins_of_a_train_paper": heldout_twins, "heldout_pairs": len(heldout),
            "top10_twins_without_the_rule": recommended}


def efficiency(fit_seconds: float, model: Recommender) -> dict[str, float]:
    return {"fit_seconds": round(fit_seconds, 2), "memory_mb": round(model.artifact_nbytes() / 2**20, 1)}


def uncached_latency(hybrid: HybridRecommender, users: list[int], mask: np.ndarray) -> dict[str, float]:
    """Hybrid latency measured WITHOUT the evaluation cache (all four generators score each time)."""
    cache, hybrid._cache = hybrid._cache, None
    latencies = []
    for user_id in users:
        started = time.perf_counter()
        hybrid.recommend(user_id, K_MAX, candidate_mask=mask)
        latencies.append((time.perf_counter() - started) * 1000)
    hybrid._cache = cache
    return {"score_ms_mean": float(np.mean(latencies)), "score_ms_p95": float(np.percentile(latencies, 95))}


def tag_texts() -> list[str]:
    """One string of tag names per paper (paper_id order), for the tag ablation."""
    tags = pd.read_parquet(PROCESSED_DIR / "tags.parquet").set_index("tag_id")["tag"]
    item_tags = pd.read_parquet(PROCESSED_DIR / "item_tags.parquet")
    item_tags["tag"] = item_tags["tag_id"].map(tags).str.replace("-", " ").str.replace("_", " ")
    joined = item_tags.groupby("paper_id")["tag"].agg(" ".join)
    return joined.reindex(range(N_PAPERS), fill_value="").tolist()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Fit, tune, evaluate every scenario, save reports and artifacts."""
    global TWINS
    TWINS = load_twins()
    for path, script in [(EMBEDDINGS_PATH, "build_embeddings.py"), (KMEANS_PATH, "build_topics.py")]:
        if not path.exists():
            sys.exit(f"{path.relative_to(ARTIFACTS_DIR.parent)} is missing: run pipeline/{script} first")
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    train, val, cold_test = load_split("train"), load_split("val"), load_split("cold_test")
    cold_papers = load_cold_papers()
    texts = paper_texts(load_papers())
    embeddings = np.load(EMBEDDINGS_PATH)
    topics = load_topic_assignment()

    warm_mask = np.ones(N_PAPERS, dtype=bool)
    warm_mask[cold_papers] = False
    cold_mask = ~warm_mask
    train_counts = np.bincount(train["paper_id"], minlength=N_PAPERS)
    val_by_user = items_by_user(val)
    cold_by_user = items_by_user(cold_test)
    print(f"train {len(train):,} | val {len(val):,} ({len(val_by_user):,} users) | "
          f"cold_test {len(cold_test):,} ({len(cold_by_user):,} users, {len(cold_papers)} papers) | "
          f"topics: {topics.source}")

    popular, _ = fit_timed(MostPopularRecommender(), train)
    popular_top = {u: set(popular.recommend(u, SERENDIPITY_POPULAR_DEPTH, candidate_mask=warm_mask).tolist())
                   for u in val_by_user}
    libraries = items_by_user(train)
    user_top_topics = {u: user_topic_profile(libraries[u], topics)[0] for u in val_by_user}
    warm_ctx = EvalContext(embeddings, metrics.self_information(train_counts, N_USERS), popular_top,
                           user_top_topics, topics.paper_topic)
    cold_ctx = EvalContext(embeddings, warm_ctx.novelty_per_paper)
    n_warm, n_cold = int(warm_mask.sum()), int(cold_mask.sum())

    report: dict = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "k_values": list(metrics.K_VALUES), "topic_source": topics.source,
                    "warm_val": {}, "cold_start": {}, "tag_ablation": {}, "als_grid": [],
                    "mmr_curve": [], "mmr_curve_raw_cosine": [], "discovery": {}}

    # 1. ALS grid on val (NDCG@10), keeping the best fitted model.
    print("\nALS grid (val NDCG@10)")
    best_als, best_ndcg, best_als_fit = None, -1.0, 0.0
    for params in ALS_GRID:
        model, seconds = fit_timed(AlsRecommender(**params), train)
        result = evaluate(model_fn(model, warm_mask), val_by_user, n_warm, EvalContext(embeddings, warm_ctx.novelty_per_paper))
        report["als_grid"].append(params | {"NDCG@10": result["NDCG@10"], "Recall@10": result["Recall@10"],
                                            "fit_seconds": round(seconds, 2)})
        if result["NDCG@10"] > best_ndcg:
            best_als, best_ndcg, best_als_fit = model, result["NDCG@10"], seconds
    report["als_best"] = best_als.params | {"on_grid_edge": grid_edges(best_als.params)}
    print(f"  best {best_als.params} NDCG@10 {best_ndcg:.4f}; on the grid edge for: "
          f"{report['als_best']['on_grid_edge'] or 'none'}")
    best_als, best_ndcg, best_als_fit, report["als_factor_check"] = als_factor_check(
        best_als, best_ndcg, best_als_fit, train, val_by_user, n_warm, EvalContext(embeddings, warm_ctx.novelty_per_paper),
        warm_mask)
    report["als_best"] = best_als.params | {"on_grid_edge": grid_edges(best_als.params),
                                            "note": report["als_factor_check"]["note"]}

    # 2. Single strategies on warm val.
    strategies = [
        fit_timed(RandomRecommender(), train),
        (popular, 0.0),
        fit_timed(TfidfRecommender(texts), train),
        fit_timed(Specter2Recommender(embeddings), train),
        fit_timed(ItemKnnRecommender(), train),
        (best_als, best_als_fit),
    ]
    fitted, fit_seconds = {}, {}
    print("\nWarm evaluation on val")
    for model, seconds in strategies:
        fitted[model.name], fit_seconds[model.name] = model, seconds
        result = evaluate(model_fn(model, warm_mask), val_by_user, n_warm, warm_ctx) | efficiency(seconds, model)
        report["warm_val"][model.name] = result
        print(f"  {model.name:<12} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}  "
              f"serendipity@10 {result['serendipity@10']:.4f}")

    # 3. Hybrid: candidates from the 4 generators, weights tuned on val.
    generator_names = {"tfidf": "TF-IDF", "specter2": "SPECTER2", "itemknn": "ItemKNN", "als": "ALS"}
    hybrid = HybridRecommender({key: fitted[name] for key, name in generator_names.items()})
    hybrid.twins = TWINS
    hybrid.fit(train)
    hybrid.enable_cache()
    started = time.perf_counter()
    val_users = list(val_by_user)
    tables = [hybrid.candidate_table(u, warm_mask) for u in val_users]
    best_weights, tuning = tune_weights(tables, [set(val_by_user[u].tolist()) for u in val_users])
    hybrid.set_weights(best_weights)
    tuning_seconds = time.perf_counter() - started
    hybrid.save_weights(ARTIFACTS_DIR / "hybrid_weights.json", tuning)
    report["hybrid_weights"] = hybrid.weights_dict()
    report["hybrid_tuning_top10"] = tuning[:10]
    hybrid_fit = sum(fit_seconds[name] for name in generator_names.values()) + tuning_seconds
    result = evaluate(model_fn(hybrid, warm_mask), val_by_user, n_warm, warm_ctx) | efficiency(hybrid_fit, hybrid)
    result |= uncached_latency(hybrid, val_users[:LATENCY_SAMPLE_USERS], warm_mask)
    report["warm_val"]["Hybrid"] = result
    print(f"  {'Hybrid':<12} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}  "
          f"weights {hybrid.weights_dict()} (tuned in {tuning_seconds:.0f}s, "
          f"{np.mean([len(t.paper_ids) for t in tables]):.0f} candidates/user)")

    # 4. Re-ranker modes on warm val.
    reranker = Reranker(hybrid, topics, embeddings, popular.popularity)
    raw_cosine_reranker = Reranker(hybrid, topics, embeddings, popular.popularity, similarity_vectors=embeddings)
    for key, model, label in [("mmr_curve", reranker, "centred cosine"),
                              ("mmr_curve_raw_cosine", raw_cosine_reranker, "raw cosine")]:
        print(f"\nMMR trade-off (diversity mode, topic cap 3, penalty on {label})")
        for lam in MMR_LAMBDAS:
            result = evaluate(reranker_fn(model, warm_mask, mode="diversity", explore_lambda=lam),
                              val_by_user, n_warm, warm_ctx)
            report[key].append({"lambda": lam} | result)
            print(f"  lambda {lam:.1f}: NDCG@10 {result['NDCG@10']:.4f}  ILD {result['diversity@10']:.4f}  "
                  f"coverage {result['coverage@10']:.4f}  novelty {result['novelty@10']:.3f}  "
                  f"serendipity {result['serendipity@10']:.4f}")
    result = evaluate(reranker_fn(reranker, warm_mask, mode="discovery"), val_by_user, n_warm, warm_ctx)
    report["discovery"] = {"Discovery": result, "Interest (Hybrid)": report["warm_val"]["Hybrid"]}
    print(f"\nDiscovery: NDCG@10 {result['NDCG@10']:.4f}  ILD {result['diversity@10']:.4f}  "
          f"novelty {result['novelty@10']:.2f}  outside top topics {result['outside_top_topics@10']:.1%} "
          f"(interest: {report['warm_val']['Hybrid']['outside_top_topics@10']:.1%})")

    # 5. Cold start: content can score unseen papers, so the hybrid can too.
    print("\nCold-start evaluation (ranking only the cold papers)")
    for name in ["Random", "TF-IDF", "SPECTER2", "Hybrid"]:
        model = hybrid if name == "Hybrid" else fitted[name]
        result = evaluate(model_fn(model, cold_mask), cold_by_user, n_cold, cold_ctx)
        report["cold_start"][name] = result
        print(f"  {name:<10} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}")
    report["cold_start_note"] = ("MostPopular, ItemKNN and ALS cannot score cold papers: they have no train "
                                 "interactions. The Hybrid ranks them with its content components only.")

    # 6. Tag ablation on val.
    print("\nTag ablation (TF-IDF on val)")
    with_tags, seconds = fit_timed(TfidfRecommender(texts, extra_text=tag_texts(), name="TF-IDF + tags"), train)
    report["tag_ablation"]["TF-IDF (title + abstract)"] = report["warm_val"]["TF-IDF"]
    report["tag_ablation"]["TF-IDF + tags"] = evaluate(model_fn(with_tags, warm_mask), val_by_user, n_warm, warm_ctx) \
        | efficiency(seconds, with_tags)
    for name, result in report["tag_ablation"].items():
        print(f"  {name:<26} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}")

    # 7. Effect of the confirmed-duplicate rule.
    report["twins"] = twin_effect({**fitted, "Hybrid": hybrid}, train, val, warm_mask)
    print(f"\nTwins: {report['twins']}")

    # 8. Save artifacts and reports.
    fitted["TF-IDF"].save(ARTIFACTS_DIR)
    fitted["ItemKNN"].save(ARTIFACTS_DIR / "itemknn_topk.npz")
    best_als.save(ARTIFACTS_DIR / "als_model.npz")
    popular.save(ARTIFACTS_DIR / "popularity.json")
    (REPORTS_DIR / "metrics_val.json").write_text(json.dumps(report, indent=2))
    rows = []
    for scenario in ["warm_val", "cold_start", "tag_ablation"]:
        for strategy, result in report[scenario].items():
            rows.append({"scenario": scenario, "strategy": strategy} | result)
    for point in report["mmr_curve"]:
        rows.append({"scenario": "mmr_curve", "strategy": f"Diversity lambda={point['lambda']}"}
                    | {k: v for k, v in point.items() if k != "lambda"})
    rows.append({"scenario": "discovery", "strategy": "Discovery"} | report["discovery"]["Discovery"])
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "metrics_val.csv", index=False, float_format="%.5f")
    print("\nSaved reports/metrics_val.json, reports/metrics_val.csv and artifacts/")
    print_main_table(report["warm_val"])


def print_main_table(warm: dict) -> None:
    """The headline comparison at K = 10."""
    columns = ["Precision@10", "Recall@10", "NDCG@10", "MAP@10", "MRR@10", "HitRate@10",
               "coverage@10", "diversity@10", "novelty@10", "serendipity@10", "score_ms_p95"]
    table = pd.DataFrame(warm).T[columns]
    table.columns = ["P@10", "R@10", "NDCG@10", "MAP@10", "MRR@10", "HR@10",
                     "Cover", "ILD", "Novelty", "Serend", "p95 ms"]
    print("\nMain table: warm users, VAL split, K = 10")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test", action="store_true", help="final evaluation on TEST, run once (locked)")
    group.add_argument("--rehearsal", action="store_true", help="the final-test code on VAL, to check it")
    parser.add_argument("--force", action="store_true", help="rerun --test although reports/TEST_LOCK exists")
    parser.add_argument("--workers", type=int, default=4, help="processes for ranking (--test/--rehearsal)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.force and not args.test:
        sys.exit("--force only applies to --test")
    if args.test or args.rehearsal:
        from final_test import run   # pipeline/ is on sys.path when this file runs as a script
        run("test" if args.test else "val", force=args.force, n_workers=args.workers)
    else:
        main()
