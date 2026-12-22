"""Write the dashboard data of the Insights page: artifacts/insights/*.json (served by GET /insights/{name}).

Every number comes from files the pipeline already wrote; nothing is re-evaluated here, and the
test split is only read through reports/metrics_test.json (the single locked run).

  eda_summary.json          key dataset statistics (CiteULike-a + OpenAlex enrichment)
  trends_by_year.json       papers per publication year of the 10 largest fields (and all papers)
  emerging.json             emerging subfields and the 10 highest trend scores
  trend_backtest.json       the trend backtest (engine/trends.py)
  taxonomy_sunburst.json    domain -> field -> subfield paper counts (engine topics, inferred included)
  research_map.json         2D UMAP of the mean-centred SPECTER2 vectors (cosine, random_state 42):
                            x, y, paper_id and field group (7 largest fields + "Other")
  bubble_distribution.json  Bubble Meter histogram of the 5,551 researchers (reports/bubble_users.csv)
  metrics_summary.json      VAL and TEST results per strategy (TEST with 95% bootstrap intervals)

Run from the repository root, after pipeline/build_openalex.py and pipeline/build_bubble.py:
    python pipeline/build_insights.py              # everything (the UMAP takes about a minute)
    python pipeline/build_insights.py --skip-map   # keep the existing research_map.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.content_semantic import EMBEDDINGS_PATH, center_embeddings  # noqa: E402
from engine.data import ARTIFACTS_DIR, N_PAPERS, N_USERS, PROCESSED_DIR, REPORTS_DIR, load_split  # noqa: E402
from engine.topics import OPENALEX_PATH, load_topic_assignment  # noqa: E402
from engine.trends import TRENDS_PATH  # noqa: E402

INSIGHTS_DIR = ARTIFACTS_DIR / "insights"
N_TREND_FIELDS = 10
N_MAP_FIELDS = 6            # + "Other": 7 colours, the most that stay apart under colour-blindness simulation
UMAP_SEED = 42
STRATEGIES = ["Random", "MostPopular", "TF-IDF", "SPECTER2", "ItemKNN", "ALS", "Hybrid"]
METRICS = ["NDCG@10", "Recall@10", "Precision@10", "MAP@10", "coverage@10", "diversity@10", "novelty@10"]


def write(name: str, payload: dict) -> None:
    (INSIGHTS_DIR / f"{name}.json").write_text(json.dumps(payload, separators=(",", ":")))
    print(f"  {name}.json")


def eda_summary(openalex: dict, trends: dict) -> dict:
    interactions = pd.concat([load_split(s) for s in ("train", "val", "test", "cold_test")])
    library_sizes = interactions.groupby("user_id").size()
    readers = interactions.groupby("paper_id").size()
    tags = pd.read_parquet(PROCESSED_DIR / "tags.parquet")
    links = pd.read_parquet(PROCESSED_DIR / "citations.parquet")
    enrichment = openalex["enrichment"]
    return {
        "users": N_USERS, "papers": N_PAPERS, "interactions": int(len(interactions)),
        "density": round(len(interactions) / (N_USERS * N_PAPERS), 6),
        "median_library": float(library_sizes.median()), "max_library": int(library_sizes.max()),
        "median_readers": float(readers.median()), "max_readers": int(readers.max()),
        "tags": int(len(tags)), "citation_links_citeulike": int(len({(min(a, b), max(a, b)) for a, b in
                                                                       zip(links["paper_a"], links["paper_b"]) if a != b})),
        "openalex_match_rate": enrichment["match_rate"], "openalex_matched": enrichment["matched"],
        "years": {"min": enrichment["years"]["min"], "max": enrichment["years"]["max"],
                  "median": enrichment["years"]["median"], "effective_range": trends["year_range"]},
        "with_authors": enrichment["with_authors"], "retracted": enrichment["retracted"]["n"],
        "distinct_taxonomy": enrichment["distinct"],
        "directed_citations": openalex["citations"]["openalex_directed_pairs"],
        "citeulike_links_with_direction": openalex["citations"]["citeulike_links_with_direction"],
        "inferred_topics": openalex["topics"]["n_inferred"],
        "doc_type": enrichment["doc_type"], "venue_type": enrichment["venue_type"],
    }


def trends_by_year(trends: dict) -> dict:
    start, end = trends["year_range"]
    years = [str(y) for y in range(start, end + 1)]
    fields = sorted(trends["fields"], key=lambda f: -f["n_papers"])[:N_TREND_FIELDS]
    return {"years": [int(y) for y in years], "window": trends["window"],
            "all_papers": [trends["papers_per_year_all"].get(y, 0) for y in years],
            "fields": [{"id": f["id"], "name": f["name"], "n_papers": f["n_papers"], "trend_score": f["trend_score"],
                        "growth": f["growth"], "series": [f["series"].get(y, 0) for y in years],
                        "saves_series": [f["saves_series"].get(y, 0) for y in years]} for f in fields]}


def emerging(trends: dict) -> dict:
    keep = ["id", "name", "parent_name", "trend_score", "growth", "support", "n_papers", "emerging"]
    scored = [r for r in trends["subfields"] if r["trend_score"] is not None]
    return {"window": trends["window"], "min_support": trends["min_support"], "share": trends["emerging_share"],
            "n_supported": len(scored), "emerging_ids": trends["emerging_subfield_ids"],
            "top": [{k: r[k] for k in keep} | {"series": [r["series"].get(str(y), 0) for y in trends["window"]]}
                    for r in scored[:10]]}


def taxonomy_sunburst(topics, table: pd.DataFrame) -> dict:
    """domain -> field -> subfield with the number of papers whose engine topic is that subfield."""
    tree = table.dropna(subset=["subfield_id"]).drop_duplicates("subfield_id")
    domain_of_field = dict(zip(tree["field_id"].astype(int), tree["domain"]))
    counts = Counter(topics.paper_topic.tolist())
    domains: dict[str, dict[int, list[dict]]] = {}
    for subfield, n in counts.items():
        field = topics.topic_parent[subfield]
        domains.setdefault(domain_of_field[field], {}).setdefault(field, []).append(
            {"name": topics.topic_name(subfield), "value": int(n)})
    children = []
    for domain, fields in sorted(domains.items()):
        field_nodes = [{"name": topics.parent_names[f], "children": sorted(s, key=lambda c: -c["value"]),
                        "value": sum(c["value"] for c in s)} for f, s in fields.items()]
        children.append({"name": domain, "children": sorted(field_nodes, key=lambda c: -c["value"]),
                         "value": sum(c["value"] for c in field_nodes)})
    return {"name": "All papers", "value": int(sum(counts.values())), "children": sorted(children, key=lambda c: -c["value"]),
            "source": topics.source, "includes_inferred": int(topics.inferred.sum()) if topics.inferred is not None else 0}


def research_map(topics) -> dict:
    import umap

    vectors = center_embeddings(np.load(EMBEDDINGS_PATH))
    # compatibility_layout=True pins the layout pipeline that produced the saved map (umap-learn 0.6 warns it will change).
    coordinates = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=UMAP_SEED,
                            compatibility_layout=True).fit_transform(vectors)
    field_of_paper = np.array([topics.topic_parent[int(t)] for t in topics.paper_topic])
    largest = [f for f, _ in Counter(field_of_paper.tolist()).most_common(N_MAP_FIELDS)]
    group = np.array([largest.index(f) if f in largest else N_MAP_FIELDS for f in field_of_paper])
    legend = [{"group": i, "name": topics.parent_names[f], "n_papers": int((group == i).sum())} for i, f in enumerate(largest)]
    legend.append({"group": N_MAP_FIELDS, "name": "Other fields", "n_papers": int((group == N_MAP_FIELDS).sum())})
    return {"method": "UMAP (n_neighbors 15, min_dist 0.1, cosine) of mean-centred SPECTER2 vectors",
            "random_state": UMAP_SEED, "legend": legend, "paper_id": list(range(N_PAPERS)),
            "x": np.round(coordinates[:, 0], 3).tolist(), "y": np.round(coordinates[:, 1], 3).tolist(),
            "field": group.tolist()}


def bubble_distribution() -> dict:
    users = pd.read_csv(REPORTS_DIR / "bubble_users.csv").dropna(subset=["bubble_score"])
    summary = json.loads((REPORTS_DIR / "bubble_meter.json").read_text())
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    counts, _ = np.histogram(users["bubble_score"], bins=edges)
    return {"topic_source": summary["topic_source"], "groups_total": summary["groups_total"], "users": int(len(users)),
            "bins": [{"from": float(a), "to": float(b), "users": int(c)} for a, b, c in zip(edges[:-1], edges[1:], counts)],
            "percentiles": summary["bubble_score"], "users_in_a_single_group": summary["users_in_a_single_group"]}


def metrics_summary() -> dict:
    val = json.loads((REPORTS_DIR / "metrics_val.json").read_text())["warm_val"]
    test = json.loads((REPORTS_DIR / "metrics_test.json").read_text())
    rows = []
    for name in STRATEGIES:
        row = {"strategy": name, "val": {m: round(val[name][m], 4) for m in METRICS}, "test": {}}
        for metric in METRICS:
            cell = test["warm"][name][metric]
            row["test"][metric] = {"mean": round(cell["mean"], 4),
                                   "ci": [round(cell["ci_low"], 4), round(cell["ci_high"], 4)] if "ci_low" in cell else None}
        rows.append(row)
    best = next(s for s in test["significance"] if s["comparison"] == "Hybrid vs ALS")
    return {"protocol": "TEST: fitted on train + val, scored once on test (TEST_LOCK); 95% CI from 1,000 user bootstraps",
            "test_users": test["warm"]["Hybrid"]["n_users"], "rows": rows,
            "hybrid_vs_best_single": {"comparison": best["comparison"], "difference": round(best["mean_difference"], 4),
                                      "ci": [round(best["difference_ci_low"], 4), round(best["difference_ci_high"], 4)],
                                      "relative": round(best["relative_difference"], 4)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-map", action="store_true", help="keep the existing research_map.json")
    args = parser.parse_args()
    INSIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    topics = load_topic_assignment("openalex")
    trends = json.loads(TRENDS_PATH.read_text())
    openalex = json.loads((REPORTS_DIR / "openalex_summary.json").read_text())
    table = pd.read_parquet(OPENALEX_PATH, columns=["subfield_id", "field_id", "domain"])
    print(f"Writing {INSIGHTS_DIR.relative_to(ARTIFACTS_DIR.parent)}/")
    write("eda_summary", eda_summary(openalex, trends))
    write("trends_by_year", trends_by_year(trends))
    write("emerging", emerging(trends))
    write("trend_backtest", {"rows": trends["backtest"], "window_years": len(trends["window"]),
                             "share": trends["emerging_share"], "min_support": trends["min_support"]})
    write("taxonomy_sunburst", taxonomy_sunburst(topics, table))
    write("bubble_distribution", bubble_distribution())
    write("metrics_summary", metrics_summary())
    if not args.skip_map:
        write("research_map", research_map(topics))


if __name__ == "__main__":
    main()
