"""Fit every strategy on TRAIN and evaluate it on VAL (warm), on cold-start papers, and with/without tags.

Scenarios
- warm_val   : each user ranks every warm paper not in their train set; relevant = their val items.
               (The test split is not touched here: it is reserved for the single final run.)
- cold_start : users with cold_test items rank ONLY the 849 cold papers; relevant = those items.
               Only Random, TF-IDF and SPECTER2 can take part: MostPopular, ItemKNN and ALS learn
               from interactions, and cold papers have none in train, so they cannot score them.
- tag_ablation: TF-IDF with item tags appended to the text vs without, on warm_val.
               Caveat: item-tag.dat pools the tags of ALL users (val/test users included), so the
               "with tags" number is optimistic by construction.
- als_grid   : factors {32, 64, 128} x alpha {20, 40}, chosen by NDCG@10 on val.

Outputs: reports/metrics_val.json, reports/metrics_val.csv, fitted artifacts in artifacts/.
Needs:   data/splits/* (pipeline/split.py) and artifacts/specter2_embeddings.npy
         (pipeline/build_embeddings.py).

Run from the repository root:  python pipeline/evaluate.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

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

K_MAX = max(metrics.K_VALUES)
ALS_GRID = [(factors, alpha) for factors in (32, 64, 128) for alpha in (20.0, 40.0)]


# --------------------------------------------------------------------------- #
# Evaluation loop
# --------------------------------------------------------------------------- #
def evaluate(
    model: Recommender,
    relevant_by_user: dict[int, np.ndarray],
    candidate_mask: np.ndarray,
    embeddings: np.ndarray,
    novelty_per_paper: np.ndarray,
) -> dict[str, float]:
    """Mean accuracy metrics over users, beyond-accuracy metrics at K=10, and scoring latency."""
    rows, top10_lists, latencies_ms = [], [], []
    for user_id, relevant in relevant_by_user.items():
        started = time.perf_counter()
        recommended = model.recommend(user_id, K_MAX, exclude_seen=True, candidate_mask=candidate_mask)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        rows.append(metrics.user_accuracy(recommended, set(relevant.tolist())))
        top10_lists.append(recommended[:10])

    result = pd.DataFrame(rows).mean().to_dict()
    result["coverage@10"] = metrics.catalog_coverage(top10_lists, int(candidate_mask.sum()))
    result["diversity@10"] = float(np.mean([metrics.intra_list_diversity(l, embeddings) for l in top10_lists]))
    result["novelty@10"] = float(np.mean([novelty_per_paper[l].mean() for l in top10_lists]))
    result["score_ms_mean"] = float(np.mean(latencies_ms))
    result["score_ms_p95"] = float(np.percentile(latencies_ms, 95))
    result["n_users"] = len(relevant_by_user)
    return result


def fit_timed(model: Recommender, train: pd.DataFrame) -> tuple[Recommender, float]:
    started = time.perf_counter()
    model.fit(train)
    return model, time.perf_counter() - started


def efficiency(fit_seconds: float, model: Recommender) -> dict[str, float]:
    return {"fit_seconds": round(fit_seconds, 2), "memory_mb": round(model.artifact_nbytes() / 2**20, 1)}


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
    """Fit, tune ALS on val, evaluate all scenarios, save reports and artifacts."""
    if not EMBEDDINGS_PATH.exists():
        sys.exit("artifacts/specter2_embeddings.npy is missing: run pipeline/build_embeddings.py first")
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    train, val, cold_test = load_split("train"), load_split("val"), load_split("cold_test")
    cold_papers = load_cold_papers()
    papers = load_papers()
    texts = paper_texts(papers)
    embeddings = np.load(EMBEDDINGS_PATH)

    warm_mask = np.ones(N_PAPERS, dtype=bool)
    warm_mask[cold_papers] = False
    cold_mask = ~warm_mask
    train_counts = np.bincount(train["paper_id"], minlength=N_PAPERS)
    novelty_per_paper = metrics.self_information(train_counts, N_USERS)
    val_by_user = items_by_user(val)
    cold_by_user = items_by_user(cold_test)
    print(f"train {len(train):,} | val {len(val):,} ({len(val_by_user):,} users) | "
          f"cold_test {len(cold_test):,} ({len(cold_by_user):,} users, {len(cold_papers)} papers)")

    def run(model: Recommender, relevant: dict, mask: np.ndarray) -> dict:
        return evaluate(model, relevant, mask, embeddings, novelty_per_paper)

    report: dict = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "k_values": list(metrics.K_VALUES), "warm_val": {}, "cold_start": {},
                    "tag_ablation": {}, "als_grid": []}

    # 1. ALS grid on val (NDCG@10), keeping the best fitted model.
    print("\nALS grid (val NDCG@10)")
    best_als, best_ndcg, best_als_fit = None, -1.0, 0.0
    for factors, alpha in ALS_GRID:
        model, seconds = fit_timed(AlsRecommender(factors=factors, alpha=alpha), train)
        result = run(model, val_by_user, warm_mask)
        report["als_grid"].append({"factors": factors, "alpha": alpha, "NDCG@10": result["NDCG@10"],
                                   "Recall@10": result["Recall@10"], "fit_seconds": round(seconds, 2)})
        print(f"  factors {factors:>3} alpha {alpha:>4.0f}: NDCG@10 {result['NDCG@10']:.4f} "
              f"Recall@10 {result['Recall@10']:.4f} ({seconds:.1f}s)")
        if result["NDCG@10"] > best_ndcg:
            best_als, best_ndcg, best_als_fit = model, result["NDCG@10"], seconds
    best_als.name = f"ALS (f={best_als.params['factors']}, a={best_als.params['alpha']:.0f})"

    # 2. All strategies on warm val.
    strategies = [
        fit_timed(RandomRecommender(), train),
        fit_timed(MostPopularRecommender(), train),
        fit_timed(TfidfRecommender(texts), train),
        fit_timed(Specter2Recommender(embeddings), train),
        fit_timed(ItemKnnRecommender(), train),
        (best_als, best_als_fit),
    ]
    print("\nWarm evaluation on val")
    fitted = {}
    for model, fit_seconds in strategies:
        result = run(model, val_by_user, warm_mask) | efficiency(fit_seconds, model)
        report["warm_val"][model.name] = result
        fitted[model.name] = model
        print(f"  {model.name:<22} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}  "
              f"{result['score_ms_mean']:.1f} ms/user")

    # 3. Cold start: only content-based strategies can score papers nobody saved.
    print("\nCold-start evaluation (ranking only the cold papers)")
    for name in ["Random", "TF-IDF", "SPECTER2"]:
        result = run(fitted[name], cold_by_user, cold_mask)
        report["cold_start"][name] = result
        print(f"  {name:<10} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}")
    report["cold_start_note"] = ("MostPopular, ItemKNN and ALS cannot score cold papers: they have no "
                                 "train interactions, so their popularity, neighbours and factors are empty.")

    # 4. Tag ablation on val.
    print("\nTag ablation (TF-IDF on val)")
    with_tags, seconds = fit_timed(TfidfRecommender(texts, extra_text=tag_texts(), name="TF-IDF + tags"), train)
    report["tag_ablation"]["TF-IDF (title + abstract)"] = report["warm_val"]["TF-IDF"]
    report["tag_ablation"]["TF-IDF + tags"] = run(with_tags, val_by_user, warm_mask) | efficiency(seconds, with_tags)
    for name, result in report["tag_ablation"].items():
        print(f"  {name:<26} NDCG@10 {result['NDCG@10']:.4f}  Recall@10 {result['Recall@10']:.4f}")

    # 5. Save artifacts and reports.
    fitted["TF-IDF"].save(ARTIFACTS_DIR)
    fitted["ItemKNN"].save(ARTIFACTS_DIR / "itemknn_topk.npz")
    best_als.save(ARTIFACTS_DIR / "als_model.npz")
    fitted["MostPopular"].save(ARTIFACTS_DIR / "popularity.json")
    (REPORTS_DIR / "metrics_val.json").write_text(json.dumps(report, indent=2))
    rows = []
    for scenario in ["warm_val", "cold_start", "tag_ablation"]:
        for strategy, result in report[scenario].items():
            rows.append({"scenario": scenario, "strategy": strategy} | result)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "metrics_val.csv", index=False, float_format="%.5f")
    print("\nSaved reports/metrics_val.json, reports/metrics_val.csv and artifacts/")

    print_main_table(report["warm_val"])


def print_main_table(warm: dict) -> None:
    """The headline comparison at K = 10."""
    columns = ["Precision@10", "Recall@10", "NDCG@10", "MAP@10", "MRR@10", "HitRate@10",
               "coverage@10", "diversity@10", "novelty@10", "score_ms_mean", "fit_seconds", "memory_mb"]
    table = pd.DataFrame(warm).T[columns]
    table.columns = ["P@10", "R@10", "NDCG@10", "MAP@10", "MRR@10", "HR@10",
                     "Cover", "ILD", "Novelty", "ms/user", "fit s", "MB"]
    print("\nMain table: warm users, VAL split, K = 10")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.to_string())


if __name__ == "__main__":
    main()
