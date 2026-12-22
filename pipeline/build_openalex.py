"""Build everything the engine derives from the OpenAlex enrichment: summary, topics, citations, trends.

Inputs : data/enriched/openalex.parquet (pipeline/enrich_openalex.py --finalize),
         data/processed/citations.parquet (CiteULike-a's undirected links), SPECTER2 embeddings,
         the frozen train split (saves per paper, for the saves series only).
Outputs:
  reports/openalex_summary.json        match rate by method, years, document and venue types,
                                       retractions, authors, taxonomy sizes, citation directions,
                                       topic inference (with a leave-one-out accuracy check)
  artifacts/topics_openalex.json       topic = subfield, parent = field; missing subfields
                                       inferred from the 10 nearest SPECTER2 neighbours
  artifacts/citations_directed.parquet (citing_id, cited_id) between dataset papers
  artifacts/trends.json                yearly series per subfield / field / topic, trend scores,
                                       emerging subfields and the backtest (engine/trends.py)

Nothing here reads the validation or test split.

Run from the repository root:  python pipeline/build_openalex.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine import trends  # noqa: E402
from engine.content_semantic import EMBEDDINGS_PATH, center_embeddings  # noqa: E402
from engine.data import N_PAPERS, PROCESSED_DIR, REPORTS_DIR, load_split  # noqa: E402
from engine.metadata import DIRECTED_CITATIONS_PATH, directed_citations  # noqa: E402
from engine.topics import (  # noqa: E402
    NO_TOPIC, N_INFERENCE_NEIGHBOURS, OPENALEX_PATH, OPENALEX_TOPICS_PATH, infer_missing_topics, openalex_topics,
)

SUMMARY_PATH = REPORTS_DIR / "openalex_summary.json"
N_BACKTEST_CUTOFFS = 6
N_TOP_FIELDS = 10
INFERENCE_CHECK_SAMPLE = 2000
SEED = 42


def counts(series: pd.Series) -> dict:
    """Value counts as a plain dict, nulls included as "unknown", largest first."""
    return {str(k): int(v) for k, v in series.fillna("unknown").value_counts().items()}


def enrichment_summary(table: pd.DataFrame) -> dict:
    """What the finalized enrichment contains (part A of the stage)."""
    matched = table["match_status"] == "matched"
    years = table["publication_year"].dropna().astype(int)
    per_year = years.value_counts().sort_index()
    works = table["openalex_id"].dropna()
    return {
        "n_papers": int(len(table)),
        "matched": int(matched.sum()), "match_rate": round(float(matched.mean()), 4),
        "by_match_method": counts(table["match_method"]),
        "years": {"n_with_year": int(len(years)), "min": int(years.min()), "max": int(years.max()),
                  "median": float(years.median()), "papers_per_year": {str(y): int(n) for y, n in per_year.items()}},
        "doc_type": counts(table.loc[matched, "doc_type"]),
        "venue_type": counts(table.loc[matched, "venue_type"]),
        "retracted": {"n": int(table["is_retracted"].fillna(False).sum()),
                      "paper_ids": table.loc[table["is_retracted"].fillna(False), "paper_id"].astype(int).tolist()},
        "with_authors": int(table["author_ids"].map(lambda a: a is not None and len(a) > 0).sum()),
        "with_primary_topic": int(table["topic_id"].notna().sum()),
        "with_venue": int(table["venue"].notna().sum()),
        "with_references": int(table["referenced_works"].map(lambda r: r is not None and len(r) > 0).sum()),
        "distinct": {level: int(table[f"{level}_id"].nunique()) for level in ("domain", "field", "subfield", "topic")},
        "openalex_works_shared_by_several_papers": int((works.value_counts() > 1).sum()),
    }


def citation_summary(directed: pd.DataFrame) -> dict:
    """How many of CiteULike-a's undirected links OpenAlex gives a direction to."""
    links = pd.read_parquet(PROCESSED_DIR / "citations.parquet")
    undirected = {(min(a, b), max(a, b)) for a, b in zip(links["paper_a"], links["paper_b"]) if a != b}
    pairs = set(zip(directed["citing_id"].tolist(), directed["cited_id"].tolist()))
    with_direction = {link for link in undirected if (link[0], link[1]) in pairs or (link[1], link[0]) in pairs}
    both = {link for link in with_direction if (link[0], link[1]) in pairs and (link[1], link[0]) in pairs}
    openalex_links = {(min(a, b), max(a, b)) for a, b in pairs}
    return {"citeulike_undirected_links": len(undirected), "openalex_directed_pairs": len(pairs),
            "citeulike_links_with_direction": len(with_direction),
            "share_with_direction": round(len(with_direction) / len(undirected), 4),
            "citeulike_links_cited_both_ways": len(both),
            "openalex_links_not_in_citeulike": len(openalex_links - undirected)}


def inference_accuracy(topics, centred: np.ndarray, n: int = INFERENCE_CHECK_SAMPLE) -> float:
    """Leave-one-out check of the neighbour vote: hide the subfield of n known papers, infer it, compare."""
    known = np.flatnonzero(topics.paper_topic != NO_TOPIC)
    sample = np.random.default_rng(SEED).choice(known, min(n, len(known)), replace=False)
    hidden = topics.paper_topic.copy()
    hidden[sample] = NO_TOPIC
    guessed = infer_missing_topics(type(topics)(topics.source, hidden, topics.topic_parent), centred)
    return float((guessed.paper_topic[sample] == topics.paper_topic[sample]).mean())


def series_rows(count_table: pd.DataFrame, saves_table: pd.DataFrame | None, scores: pd.DataFrame,
                names: dict, parents: dict | None, parent_names: dict | None, emerging: list[int]) -> list[dict]:
    """One JSON row per group: name, parent, size, score, emerging flag and yearly series."""
    rows = []
    for group in count_table.index:
        score = scores.loc[group]
        row = {"id": int(group), "name": names.get(int(group), str(group)),
               "n_papers": int(count_table.loc[group].sum()), "support": int(score["support"]),
               "mean_per_year": round(float(score["mean_per_year"]), 3), "slope": round(float(score["slope"]), 4),
               "trend_score": None if np.isnan(score["trend_score"]) else round(float(score["trend_score"]), 4),
               "growth": None if np.isnan(score["growth"]) else round(float(score["growth"]), 4),
               "emerging": int(group) in emerging,
               "series": {str(y): int(v) for y, v in count_table.loc[group].items()}}
        if parents is not None:
            parent = parents.get(int(group))
            row |= {"parent_id": parent, "parent_name": parent_names.get(parent) if parent_names else None}
        if saves_table is not None:
            row["saves_series"] = {str(y): int(v) for y, v in saves_table.reindex(index=[group], fill_value=0).iloc[0].items()}
        rows.append(row)
    return sorted(rows, key=lambda r: (r["trend_score"] is None, -(r["trend_score"] or 0), r["id"]))


def build_trends(table: pd.DataFrame, topics) -> dict:
    """Yearly series, scores, emerging subfields and the backtest."""
    years = table.set_index("paper_id")["publication_year"].reindex(np.arange(N_PAPERS)).astype("Float64").to_numpy(
        dtype=np.float64, na_value=np.nan)
    papers_per_year = pd.Series(years[~np.isnan(years)].astype(int)).value_counts().sort_index()
    start, end = trends.choose_year_range(papers_per_year)
    in_range = (years >= start) & (years <= end)
    ranged_years = np.where(in_range, years, np.nan)
    saves = np.bincount(load_split("train")["paper_id"], minlength=N_PAPERS).astype(np.float64)

    subfield_counts = trends.yearly_counts(ranged_years, topics.paper_topic)
    subfield_saves = trends.yearly_counts(ranged_years, topics.paper_topic, weights=saves)
    subfield_scores = trends.trend_table(subfield_counts, end)
    emerging = trends.emerging_groups(subfield_scores)

    field_of_paper = np.array([topics.topic_parent.get(int(t), NO_TOPIC) for t in topics.paper_topic])
    field_counts = trends.yearly_counts(ranged_years, field_of_paper)
    field_saves = trends.yearly_counts(ranged_years, field_of_paper, weights=saves)
    field_scores = trends.trend_table(field_counts, end)

    fine = table.set_index("paper_id")["topic_id"].reindex(np.arange(N_PAPERS))
    fine_ids = fine.map(lambda t: int(str(t).lstrip("T")) if isinstance(t, str) else NO_TOPIC).to_numpy()
    topic_counts = trends.yearly_counts(ranged_years, fine_ids)
    topic_counts = topic_counts[topic_counts.sum(axis=1) >= trends.MIN_SUPPORT]
    topic_scores = trends.trend_table(topic_counts, end)
    fine_names = dict(zip(table["topic_id"].dropna().map(lambda t: int(t.lstrip("T"))),
                          table.loc[table["topic_id"].notna(), "topic"]))
    fine_parent = dict(zip(table["topic_id"].dropna().map(lambda t: int(t.lstrip("T"))),
                           table.loc[table["topic_id"].notna(), "subfield_id"].astype(int)))

    cutoffs = list(range(end - N_BACKTEST_CUTOFFS, end))
    return {
        "source": "OpenAlex publication years of the dataset papers (CiteULike-a has no save timestamps)",
        "year_range": [start, end], "window": trends.window_years(end), "min_support": trends.MIN_SUPPORT,
        "emerging_share": trends.EMERGING_SHARE,
        "year_range_rule": {"start_fraction_of_peak": trends.MIN_START_FRACTION,
                            "end_fraction_of_peak": trends.MIN_END_FRACTION},
        "papers_per_year_all": {str(y): int(n) for y, n in papers_per_year.items()},
        "papers_in_range": int(in_range.sum()),
        "emerging_subfield_ids": emerging,
        "subfields": series_rows(subfield_counts, subfield_saves, subfield_scores, topics.topic_names,
                                 topics.topic_parent, topics.parent_names, emerging),
        "fields": series_rows(field_counts, field_saves, field_scores, topics.parent_names, None, None, []),
        "topics": series_rows(topic_counts, None, topic_scores, fine_names, fine_parent, topics.topic_names, []),
        "backtest": trends.backtest(subfield_counts, cutoffs),
    }


def print_summary(summary: dict, trend_payload: dict) -> None:
    years = summary["enrichment"]["years"]
    print(f"Matched {summary['enrichment']['matched']:,} / {summary['enrichment']['n_papers']:,} "
          f"({summary['enrichment']['match_rate']:.1%}); by method {summary['enrichment']['by_match_method']}")
    print(f"Years {years['min']}-{years['max']}, median {years['median']}; effective range "
          f"{trend_payload['year_range']} ({trend_payload['papers_in_range']:,} papers), window {trend_payload['window']}")
    print(f"Distinct {summary['enrichment']['distinct']}; retracted {summary['enrichment']['retracted']['n']}")
    print(f"Citations: {summary['citations']}")
    print(f"Topics: {summary['topics']['n_subfields']} subfields, {summary['topics']['n_fields']} fields, "
          f"{summary['topics']['n_inferred']} inferred (leave-one-out accuracy {summary['topics']['inference_accuracy']:.1%})")
    print("Emerging subfields:")
    by_id = {row["id"]: row for row in trend_payload["subfields"]}
    for subfield in trend_payload["emerging_subfield_ids"]:
        row = by_id[subfield]
        print(f"  {row['name']:<45} score {row['trend_score']:+.3f}  growth {row['growth']}  support {row['support']}")
    print("Backtest:")
    for row in trend_payload["backtest"]:
        print(f"  Y={row['cutoff_year']}: precision {row['precision']:.2f} ({row['hits']}/{row['n_flagged']}) "
              f"vs base rate {row['base_rate']:.2f} (random p95 {row['random_p95']:.2f})")


def main() -> None:
    table = pd.read_parquet(OPENALEX_PATH)
    if len(table) != N_PAPERS:
        sys.exit(f"openalex.parquet has {len(table):,} rows, expected {N_PAPERS:,}: finish the enrichment first")
    centred = center_embeddings(np.load(EMBEDDINGS_PATH))

    given = openalex_topics()
    topics = infer_missing_topics(given, centred)
    topics.to_json(OPENALEX_TOPICS_PATH)
    per_subfield = Counter(topics.paper_topic.tolist())
    directed = directed_citations(table)
    directed.to_parquet(DIRECTED_CITATIONS_PATH, index=False)
    trend_payload = build_trends(table, topics)
    trends.TRENDS_PATH.write_text(json.dumps(trend_payload, indent=1))

    summary = {
        "enrichment": enrichment_summary(table),
        "citations": citation_summary(directed),
        "topics": {
            "n_subfields": len(per_subfield), "n_fields": len(set(topics.topic_parent[t] for t in per_subfield)),
            "n_given": int((given.paper_topic != NO_TOPIC).sum()), "n_inferred": int(topics.inferred.sum()),
            "inference_neighbours": N_INFERENCE_NEIGHBOURS,
            "inference_accuracy": inference_accuracy(given, centred),
            "papers_per_subfield": {topics.topic_name(t): n for t, n in per_subfield.most_common()},
            "papers_per_field": {topics.parent_names[f]: n for f, n in Counter(
                topics.topic_parent[t] for t in topics.paper_topic.tolist()).most_common()},
        },
        "trends": {"year_range": trend_payload["year_range"], "window": trend_payload["window"],
                   "emerging_subfield_ids": trend_payload["emerging_subfield_ids"], "backtest": trend_payload["backtest"]},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print_summary(summary, trend_payload)
    print(f"\nSaved {OPENALEX_TOPICS_PATH.name}, {DIRECTED_CITATIONS_PATH.name}, {trends.TRENDS_PATH.name}, "
          f"{SUMMARY_PATH.relative_to(REPORTS_DIR.parent)}")


if __name__ == "__main__":
    main()
