"""Final evaluation on TEST, run once: python pipeline/evaluate.py --test

Protocol (written down in docs/PLAN.md, "Evaluation and performance", and docs/report_notes.md)
1. Hyper-parameters come from VAL and are frozen: ALS from reports/metrics_val.json ("als_best"), the
   hybrid weights from artifacts/hybrid_weights.json, every other model with its fixed defaults.
2. Every core model is refitted on TRAIN + VAL (more evidence per user, like a model put in service
   after tuning), then scored on TEST. Candidates exclude the user's train and val papers and their
   confirmed twins (engine/duplicates.py); cold papers are not candidates in the warm scenario.
3. Warm: Random, MostPopular, TF-IDF, SPECTER2, ItemKNN, ALS and the Hybrid (interest mode) at
   K = 5, 10, 20. Cold start: users with cold_test papers rank only the 849 cold papers (Random,
   TF-IDF, SPECTER2, Hybrid). Novelty and serendipity use train + val popularity.
4. Uncertainty: 95% bootstrap intervals over users (1,000 resamples, the same resamples for every
   strategy). Significance: Hybrid vs each single strategy on per-user NDCG@10, Wilcoxon signed-rank
   and paired bootstrap, Holm-corrected over the 6 comparisons; effect size = mean difference with
   its interval, and the rank-biserial correlation.
5. Segments: NDCG@10 by library-size quartile (train + val papers per user), and by the popularity of
   the held-out papers (head = the 20% most-saved warm papers, tail = the rest; relevance restricted
   to the segment's papers, users with at least one such paper), for ALS, TF-IDF and the Hybrid.

Lock: before the test split is read, reports/TEST_LOCK records the run (UTC time, git commit). A second
run is refused unless --force is given; forced runs are appended to the lock, so they stay visible.

Rehearsal (python pipeline/evaluate.py --rehearsal): the same code fitted on TRAIN and scored on VAL,
with no lock. Its numbers must equal the VAL table (reports/metrics_val.json), which checks the code
before the one test run. Output: reports/metrics_rehearsal.json.

Outputs: reports/metrics_test.json, reports/metrics_test.csv (one row per scenario x strategy x
metric), reports/metrics_test_users.parquet (per-user values, for the notebook).
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine import metrics, stats  # noqa: E402
from engine.base import Recommender  # noqa: E402
from engine.baselines import MostPopularRecommender, RandomRecommender  # noqa: E402
from engine.cf_als import AlsRecommender  # noqa: E402
from engine.cf_itemknn import ItemKnnRecommender  # noqa: E402
from engine.content_semantic import EMBEDDINGS_PATH, Specter2Recommender  # noqa: E402
from engine.content_tfidf import TfidfRecommender  # noqa: E402
from engine.data import (  # noqa: E402
    ARTIFACTS_DIR, N_PAPERS, N_USERS, REPORTS_DIR, items_by_user, load_cold_papers, load_papers, load_split,
    paper_texts,
)
from engine.duplicates import Twins, load_twins  # noqa: E402
from engine.hybrid import HybridRecommender  # noqa: E402

LOCK_PATH = REPORTS_DIR / "TEST_LOCK"
WARM_STRATEGIES = ("Random", "MostPopular", "TF-IDF", "SPECTER2", "ItemKNN", "ALS", "Hybrid")
COLD_STRATEGIES = ("Random", "TF-IDF", "SPECTER2", "Hybrid")
SINGLE_STRATEGIES = WARM_STRATEGIES[:-1]
SEGMENT_STRATEGIES = ("ALS", "TF-IDF", "Hybrid")
GENERATOR_KEYS = {"tfidf": "TF-IDF", "specter2": "SPECTER2", "itemknn": "ItemKNN", "als": "ALS"}
LIST_LENGTH = max(metrics.K_VALUES)
SERENDIPITY_POPULAR_DEPTH = 50
HEAD_SHARE = 0.20
MAIN_K = 10
PER_USER_METRICS = [f"{m}@{k}" for k in metrics.K_VALUES for m in metrics.ACCURACY_METRICS] + [
    "diversity@10", "novelty@10", "serendipity@10"]


# --------------------------------------------------------------------------- #
# Lock
# --------------------------------------------------------------------------- #
def git_state() -> dict:
    """Commit and dirty flag of the working tree (read-only git commands)."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()
    return {"git_commit": run("rev-parse", "--short", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def acquire_test_lock(force: bool) -> dict:
    """Refuse a second test run unless forced; record this run BEFORE the test split is read."""
    runs = json.loads(LOCK_PATH.read_text())["runs"] if LOCK_PATH.exists() else []
    if runs and not force:
        sys.exit(f"{LOCK_PATH.relative_to(REPORTS_DIR.parent)} exists: the test set was already used on "
                 f"{runs[0]['started_at']}. Re-running would turn test into a second validation set. "
                 "Use --force only for a documented reason (the run is appended to the lock).")
    record = {"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "forced": bool(runs)} | git_state()
    LOCK_PATH.write_text(json.dumps({"note": "The test split is evaluated once. See pipeline/final_test.py.",
                                     "runs": runs + [record]}, indent=2) + "\n")
    return record


# --------------------------------------------------------------------------- #
# Fitting with the frozen VAL choices
# --------------------------------------------------------------------------- #
def frozen_choices() -> dict:
    """The hyper-parameters chosen on VAL: ALS parameters and the hybrid weights."""
    als = json.loads((REPORTS_DIR / "metrics_val.json").read_text())["als_best"]
    weights = json.loads((ARTIFACTS_DIR / "hybrid_weights.json").read_text())["weights"]
    als_params = {key: als[key] for key in ("factors", "regularization", "iterations", "alpha")}
    return {"als": als_params, "hybrid_weights": weights}


def fit_all(fit_data: pd.DataFrame, twins: Twins, choices: dict) -> tuple[dict[str, Recommender], dict[str, float]]:
    """Fit the six single strategies and the hybrid on fit_data; returns models and fit seconds."""
    texts = paper_texts(load_papers())
    embeddings = np.load(EMBEDDINGS_PATH)
    models: dict[str, Recommender] = {}
    fit_seconds: dict[str, float] = {}
    candidates = [RandomRecommender(), MostPopularRecommender(), TfidfRecommender(texts),
                  Specter2Recommender(embeddings), ItemKnnRecommender(), AlsRecommender(**choices["als"])]
    for model in candidates:
        model.twins = twins
        started = time.perf_counter()
        model.fit(fit_data)
        fit_seconds[model.name] = time.perf_counter() - started
        models[model.name] = model
        print(f"  fitted {model.name:<12} in {fit_seconds[model.name]:6.1f} s")
    hybrid = HybridRecommender({key: models[name] for key, name in GENERATOR_KEYS.items()}, choices["hybrid_weights"])
    hybrid.twins = twins
    hybrid.fit(fit_data)
    models["Hybrid"] = hybrid
    return models, fit_seconds


# --------------------------------------------------------------------------- #
# Ranked lists (forked workers share the fitted models; scoring is single-threaded numpy)
# --------------------------------------------------------------------------- #
_MODELS: dict[str, Recommender] = {}
_MASKS: dict[str, np.ndarray] = {}


def _rank_users(job: tuple[str, str, list[int]]) -> tuple[str, str, np.ndarray]:
    """Top-20 list of every user for one (strategy, scenario); -1 fills a list shorter than 20."""
    name, scenario, users = job
    lists = np.full((len(users), LIST_LENGTH), -1, dtype=np.int64)
    for row, user_id in enumerate(users):
        recommended = _MODELS[name].recommend(user_id, LIST_LENGTH, candidate_mask=_MASKS[scenario])
        lists[row, :len(recommended)] = recommended
    return name, scenario, lists


def rank_everything(models: dict, masks: dict, jobs: list[tuple[str, str, list[int]]], n_workers: int) -> dict:
    """{(strategy, scenario): lists}; jobs run in forked processes when n_workers > 1."""
    _MODELS.clear()
    _MODELS.update(models)
    _MASKS.clear()
    _MASKS.update(masks)
    if n_workers <= 1:
        results = map(_rank_users, jobs)
    else:
        pool = multiprocessing.get_context("fork").Pool(n_workers)
        results = pool.imap_unordered(_rank_users, jobs)
    out = {}
    for name, scenario, lists in results:
        out[(name, scenario)] = lists
        print(f"  ranked {scenario:<4} {name}")
    if n_workers > 1:
        pool.close()
        pool.join()
    return out


# --------------------------------------------------------------------------- #
# Per-user metrics, intervals, significance, segments
# --------------------------------------------------------------------------- #
def per_user_table(lists: np.ndarray, users: list[int], relevant: dict[int, np.ndarray], embeddings: np.ndarray,
                   novelty: np.ndarray, popular_top: dict[int, set[int]] | None) -> pd.DataFrame:
    """One row per user: accuracy at K = 5, 10, 20 and the beyond-accuracy metrics of the top 10."""
    rows = []
    for row, user_id in enumerate(users):
        ranked = lists[row][lists[row] >= 0]
        relevant_set = set(relevant[user_id].tolist())
        values = metrics.user_accuracy(ranked, relevant_set)
        top10 = ranked[:MAIN_K]
        values["diversity@10"] = metrics.intra_list_diversity(top10, embeddings)
        values["novelty@10"] = float(novelty[top10].mean()) if len(top10) else np.nan
        if popular_top is not None:
            unexpected = [p for p in top10 if p in relevant_set and p not in popular_top[user_id]]
            values["serendipity@10"] = len(unexpected) / MAIN_K
        rows.append(values)
    return pd.DataFrame(rows, index=pd.Index(users, name="user_id"))


def summarise(table: pd.DataFrame, lists: np.ndarray, n_candidates: int, indices: np.ndarray) -> dict:
    """Mean and 95% interval of every K = 10 metric; means only at K = 5 and 20."""
    summary = {}
    for column in table.columns:
        if column.endswith(f"@{MAIN_K}"):
            summary[column] = stats.bootstrap_ci(table[column].to_numpy(), indices)
        else:
            summary[column] = {"mean": float(table[column].mean())}
    summary["coverage@10"] = stats.coverage_ci(lists[:, :MAIN_K], n_candidates, indices)
    summary["n_users"] = len(table)
    return summary


def significance(tables: dict[str, pd.DataFrame], indices: np.ndarray, metric: str = "NDCG@10") -> list[dict]:
    """Hybrid vs each single strategy: Wilcoxon + paired bootstrap, Holm over the family."""
    hybrid = tables["Hybrid"][metric].to_numpy()
    results = []
    for name in SINGLE_STRATEGIES:
        other = tables[name][metric].to_numpy()
        wilcoxon = stats.wilcoxon_paired(hybrid, other)
        bootstrap = stats.paired_bootstrap(hybrid, other, indices)
        results.append({"comparison": f"Hybrid vs {name}", "metric": metric,
                        "hybrid_mean": float(hybrid.mean()), "other_mean": float(other.mean()),
                        "mean_difference": bootstrap["mean_difference"],
                        "difference_ci_low": bootstrap["ci_low"], "difference_ci_high": bootstrap["ci_high"],
                        "relative_difference": bootstrap["mean_difference"] / other.mean() if other.mean() else None,
                        "wilcoxon_p": wilcoxon["p_value"], "bootstrap_p": bootstrap["p_value"],
                        "rank_biserial": wilcoxon["rank_biserial"], "wins": wilcoxon["wins"],
                        "ties": wilcoxon["ties"], "losses": wilcoxon["losses"]})
    for key in ("wilcoxon_p", "bootstrap_p"):
        for result, adjusted in zip(results, stats.holm([r[key] for r in results])):
            result[f"{key}_holm"] = adjusted
    for result in results:
        result["significant_at_0.05"] = result["wilcoxon_p_holm"] < 0.05 and result["bootstrap_p_holm"] < 0.05
    return results


def segment_ndcg(lists: np.ndarray, users: list[int], relevant: dict[int, np.ndarray], segment_papers: np.ndarray,
                 seed: int) -> dict:
    """NDCG@10 with relevance restricted to segment_papers, over users holding at least one of them."""
    in_segment = np.zeros(N_PAPERS, dtype=bool)
    in_segment[segment_papers] = True
    values = []
    for row, user_id in enumerate(users):
        restricted = relevant[user_id][in_segment[relevant[user_id]]]
        if len(restricted):
            ranked = lists[row][lists[row] >= 0]
            values.append(metrics.accuracy_at_k(ranked, set(restricted.tolist()), MAIN_K)["NDCG"])
    values = np.array(values)
    indices = stats.resample_indices(len(values), seed=seed)
    return stats.bootstrap_ci(values, indices) | {"n_users": len(values)}


def segments(lists_by_name: dict[str, np.ndarray], tables: dict[str, pd.DataFrame], users: list[int],
             relevant: dict[int, np.ndarray], fit_data: pd.DataFrame, warm_mask: np.ndarray) -> dict:
    """NDCG@10 by library-size quartile and by held-out paper popularity (head / tail)."""
    library_size = fit_data.groupby("user_id").size().reindex(users).to_numpy()
    quartile = pd.qcut(library_size, 4, labels=False, duplicates="drop")
    bounds = [(int(library_size[quartile == q].min()), int(library_size[quartile == q].max())) for q in range(4)]

    saves = np.bincount(fit_data["paper_id"], minlength=N_PAPERS)
    warm_papers = np.flatnonzero(warm_mask)
    by_popularity = warm_papers[np.argsort(-saves[warm_papers], kind="stable")]
    n_head = int(round(HEAD_SHARE * len(warm_papers)))
    head, tail = by_popularity[:n_head], by_popularity[n_head:]
    heldout = np.concatenate([relevant[u] for u in users])
    head_share_of_heldout = float(np.isin(heldout, head).mean())

    report = {"library_quartiles": [{"quartile": f"Q{q + 1}", "library_size_min": lo, "library_size_max": hi,
                                     "n_users": int((quartile == q).sum())} for q, (lo, hi) in enumerate(bounds)],
              "popularity": {"head_share_of_warm_papers": HEAD_SHARE, "head_papers": n_head,
                             "head_min_saves": int(saves[head].min()),
                             "head_share_of_fit_saves": float(saves[head].sum() / saves.sum()),
                             "head_share_of_heldout_pairs": head_share_of_heldout},
              "by_strategy": {}}
    for name in SEGMENT_STRATEGIES:
        ndcg = tables[name]["NDCG@10"].to_numpy()
        by_quartile = []
        for q in range(4):
            values = ndcg[quartile == q]
            by_quartile.append(stats.bootstrap_ci(values, stats.resample_indices(len(values), seed=100 + q)))
        report["by_strategy"][name] = {
            "library_quartiles": by_quartile,
            "head": segment_ndcg(lists_by_name[name], users, relevant, head, seed=200),
            "tail": segment_ndcg(lists_by_name[name], users, relevant, tail, seed=201),
        }
    return report


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(heldout_split: str, force: bool = False, n_workers: int = 4) -> None:
    """heldout_split = 'test' (final run, locked) or 'val' (rehearsal on the VAL split)."""
    final = heldout_split == "test"
    started = time.perf_counter()
    lock = acquire_test_lock(force) if final else None
    twins = load_twins()
    choices = frozen_choices()
    train, val = load_split("train"), load_split("val")
    fit_data = pd.concat([train, val], ignore_index=True) if final else train
    heldout = load_split("test") if final else val
    cold_heldout = load_split("cold_test")
    print(f"{'FINAL TEST' if final else 'REHEARSAL on VAL'}: fit on {'train + val' if final else 'train'} "
          f"({len(fit_data):,} pairs), held out {len(heldout):,} pairs; ALS {choices['als']}; "
          f"weights {choices['hybrid_weights']}")

    cold_papers = load_cold_papers()
    warm_mask = np.ones(N_PAPERS, dtype=bool)
    warm_mask[cold_papers] = False
    masks = {"warm": warm_mask, "cold": ~warm_mask}
    relevant = {"warm": items_by_user(heldout), "cold": items_by_user(cold_heldout)}
    users = {scenario: sorted(relevant[scenario]) for scenario in relevant}

    models, fit_seconds = fit_all(fit_data, twins, choices)
    embeddings = models["SPECTER2"].embeddings
    novelty = metrics.self_information(np.bincount(fit_data["paper_id"], minlength=N_PAPERS), N_USERS)
    popular_top = {u: set(models["MostPopular"].recommend(u, SERENDIPITY_POPULAR_DEPTH, candidate_mask=warm_mask).tolist())
                   for u in users["warm"]}

    jobs = [(name, "warm", users["warm"]) for name in WARM_STRATEGIES]
    jobs += [(name, "cold", users["cold"]) for name in COLD_STRATEGIES]
    jobs.sort(key=lambda job: job[0] != "Hybrid")        # the slowest job first
    lists = rank_everything(models, masks, jobs, n_workers)

    report = {"split": heldout_split, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "lock": lock, "protocol": {
                  "fit_on": "train + val" if final else "train", "heldout": heldout_split,
                  "frozen_choices": choices, "candidates": "warm papers minus the user's fit papers and their "
                  "confirmed twins (cold scenario: only the cold papers)",
                  "bootstrap": {"resamples": stats.N_RESAMPLES, "confidence": stats.CONFIDENCE, "seed": stats.SEED},
                  "list_length": LIST_LENGTH},
              "fit_seconds": {name: round(seconds, 2) for name, seconds in fit_seconds.items()},
              "warm": {}, "cold_start": {}}
    tables, per_user_frames = {}, []
    for scenario, names, key in [("warm", WARM_STRATEGIES, "warm"), ("cold", COLD_STRATEGIES, "cold_start")]:
        indices = stats.resample_indices(len(users[scenario]))           # the same resamples for every strategy
        n_candidates = int(masks[scenario].sum())
        for name in names:
            table = per_user_table(lists[(name, scenario)], users[scenario], relevant[scenario], embeddings, novelty,
                                   popular_top if scenario == "warm" else None)
            report[key][name] = summarise(table, lists[(name, scenario)], n_candidates, indices)
            per_user_frames.append(table.assign(scenario=scenario, strategy=name).reset_index())
            if scenario == "warm":
                tables[name] = table
        if scenario == "warm":
            report["significance"] = significance(tables, indices)
    report["segments"] = segments({name: lists[(name, "warm")] for name in SEGMENT_STRATEGIES}, tables,
                                  users["warm"], relevant["warm"], fit_data, warm_mask)
    report["runtime_seconds"] = round(time.perf_counter() - started, 1)

    stem = "metrics_test" if final else "metrics_rehearsal"
    (REPORTS_DIR / f"{stem}.json").write_text(json.dumps(report, indent=2))
    if final:
        save_tables(report, pd.concat(per_user_frames, ignore_index=True))
    print_tables(report)
    print(f"\nSaved reports/{stem}.json{' (+ .csv, _users.parquet)' if final else ''} "
          f"in {report['runtime_seconds']:.0f} s")


def save_tables(report: dict, per_user: pd.DataFrame) -> None:
    """Long CSV (scenario, strategy, metric, mean, ci_low, ci_high) and the per-user parquet."""
    rows = []
    for scenario in ("warm", "cold_start"):
        for strategy, summary in report[scenario].items():
            for metric, value in summary.items():
                if isinstance(value, dict):
                    rows.append({"scenario": scenario, "strategy": strategy, "metric": metric,
                                 "mean": value["mean"], "ci_low": value.get("ci_low"), "ci_high": value.get("ci_high")})
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "metrics_test.csv", index=False, float_format="%.5f")
    per_user.to_parquet(REPORTS_DIR / "metrics_test_users.parquet", index=False)


def print_tables(report: dict) -> None:
    """Main table with intervals, significance, cold start and segments."""
    def cell(value: dict) -> str:
        return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"
    columns = ["Precision@10", "Recall@10", "NDCG@10", "MAP@10", "MRR@10", "HitRate@10",
               "coverage@10", "diversity@10", "novelty@10", "serendipity@10"]
    for key, title in [("warm", "Warm users"), ("cold_start", "Cold start (only cold papers)")]:
        present = [c for c in columns if c in next(iter(report[key].values()))]
        table = pd.DataFrame({name: {c: cell(s[c]) for c in present} for name, s in report[key].items()}).T
        print(f"\n{title}, {report['split'].upper()}, K = 10, mean [95% CI] over "
              f"{next(iter(report[key].values()))['n_users']} users")
        with pd.option_context("display.width", 400, "display.max_columns", 20):
            print(table.to_string())
        k_table = pd.DataFrame({name: {f"NDCG@{k}": s[f"NDCG@{k}"]["mean"] for k in metrics.K_VALUES}
                                | {f"Recall@{k}": s[f"Recall@{k}"]["mean"] for k in metrics.K_VALUES}
                                for name, s in report[key].items()}).T
        print(k_table.round(4).to_string())
    print("\nSignificance: Hybrid vs each single strategy, per-user NDCG@10 (Holm over 6)")
    sig = pd.DataFrame(report["significance"])[["comparison", "mean_difference", "difference_ci_low",
                                                "difference_ci_high", "rank_biserial", "wins", "ties", "losses",
                                                "wilcoxon_p_holm", "bootstrap_p_holm", "significant_at_0.05"]]
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    seg = report["segments"]
    print("\nSegments, NDCG@10 [95% CI]")
    quartiles = [f"{q['quartile']} ({q['library_size_min']}-{q['library_size_max']})" for q in seg["library_quartiles"]]
    rows = {}
    for name, result in seg["by_strategy"].items():
        rows[name] = {label: cell(v) for label, v in zip(quartiles, result["library_quartiles"])}
        rows[name] |= {"head": cell(result["head"]), "tail": cell(result["tail"])}
    print(pd.DataFrame(rows).T.to_string())
    print(f"head = {seg['popularity']['head_papers']} papers (>= {seg['popularity']['head_min_saves']} saves), "
          f"{seg['popularity']['head_share_of_fit_saves']:.0%} of fit saves, "
          f"{seg['popularity']['head_share_of_heldout_pairs']:.0%} of held-out pairs")
