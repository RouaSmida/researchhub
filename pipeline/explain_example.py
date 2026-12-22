"""Show the engine end to end for one real user: library, recommendations, explanations, overlap.

Uses the fitted artifacts from pipeline/evaluate.py (ALS factors, hybrid weights) and refits the
cheap deterministic parts (TF-IDF, SPECTER2 profiles, item-KNN) on TRAIN.
Also reports how often each explanation rule fires over a sample of users (top-10 lists), with
the same inputs as the API: the configured topic source, OpenAlex metadata (same_author), subfield
trends (trending) and directed OpenAlex citations. The rates are saved to reports/rule_firing.json.

Run from the repository root:
    python pipeline/explain_example.py              # a random user (seed 42) with 10-30 train papers
    python pipeline/explain_example.py --user 1234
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

from engine.baselines import MostPopularRecommender  # noqa: E402
from engine.cf_als import AlsRecommender  # noqa: E402
from engine.cf_itemknn import ItemKnnRecommender  # noqa: E402
from engine.compare import compare_strategies  # noqa: E402
from engine.content_semantic import Specter2Recommender, load_embeddings  # noqa: E402
from engine.content_tfidf import TfidfRecommender  # noqa: E402
from engine.data import (  # noqa: E402
    ARTIFACTS_DIR, N_PAPERS, PROCESSED_DIR, REPORTS_DIR, load_cold_papers, load_papers, load_split, paper_texts,
)
from engine.explainer import Explainer  # noqa: E402
from engine.hybrid import HybridRecommender  # noqa: E402
from engine.reranker import Reranker  # noqa: E402
from engine.metadata import load_directed_citations, load_metadata  # noqa: E402
from engine.topics import load_topic_assignment  # noqa: E402
from engine.trends import load_trend_provider  # noqa: E402

SEED = 42
N_RULE_SAMPLE_USERS = 300
RULE_MODES = {"interest": {}, "discovery": {}, "trend": {"trend_beta": 0.2}}   # rule rates are reported per mode


def main() -> None:
    """Fit/load the engine, then print one user's explained recommendations and rule statistics."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--user", type=int, default=None)
    parser.add_argument("--mode", default="interest")
    args = parser.parse_args()

    train = load_split("train")
    papers = load_papers()
    titles = papers["title"].tolist()
    embeddings = load_embeddings()
    topics = load_topic_assignment()
    warm_mask = np.ones(N_PAPERS, dtype=bool)
    warm_mask[load_cold_papers()] = False

    tfidf = TfidfRecommender(paper_texts(papers)).fit(train)
    generators = {
        "tfidf": tfidf,
        "specter2": Specter2Recommender(embeddings).fit(train),
        "itemknn": ItemKnnRecommender().fit(train),
        "als": AlsRecommender.load(ARTIFACTS_DIR / "als_model.npz", train),
    }
    weights = json.loads((ARTIFACTS_DIR / "hybrid_weights.json").read_text())["weights"]
    hybrid = HybridRecommender(generators, weights).fit(train)
    popular = MostPopularRecommender().fit(train)
    metadata = load_metadata()
    trends = load_trend_provider() if topics.source == "openalex" else None
    reranker = Reranker(hybrid, topics, embeddings, popular.popularity, metadata=metadata, trend_provider=trends)
    explainer = Explainer(titles, tfidf.paper_vectors, tfidf.vectorizer.get_feature_names_out(), embeddings,
                          hybrid.train_matrix, pd.read_parquet(PROCESSED_DIR / "citations.parquet"), topics,
                          metadata=metadata, trend_provider=trends, directed=load_directed_citations())

    library_sizes = train.groupby("user_id").size()
    if args.user is None:
        eligible = library_sizes[(library_sizes >= 10) & (library_sizes <= 30)].index.to_numpy()
        args.user = int(np.random.default_rng(SEED).choice(eligible))
    user_id = args.user
    library = hybrid.seen_items(user_id)

    print(f"User {user_id}: {len(library)} papers in the train library "
          f"(weights {hybrid.weights_dict()}, topics: {topics.source})")
    for paper_id in library[:5]:
        print(f"  - [{paper_id}] {titles[paper_id]}  (topic: {topics.topic_name(topics.paper_topic[paper_id])})")

    print(f"\nTop-3 recommendations, mode = {args.mode}")
    for rank, item in enumerate(reranker.recommend(user_id, k=3, mode=args.mode, candidate_mask=warm_mask), start=1):
        explanation = explainer.explain(user_id, item)
        bar = "  ".join(f"{key} {value:.3f}" for key, value in explanation.components.items())
        print(f"\n{rank}. [{item.paper_id}] {titles[item.paper_id]}")
        print(f"   score {item.final_score:.3f} = {bar}   (topic: {topics.topic_name(item.topic_id)})")
        for rule in explanation.rules:
            print(f"   • [{rule.rule_id}] {rule.sentence}")
        if not explanation.rules:
            print("   • (no rule fired: only the contribution bar explains this one)")

    comparison = compare_strategies(user_id, {"TF-IDF": generators["tfidf"], "SPECTER2": generators["specter2"],
                                              "ItemKNN": generators["itemknn"], "ALS": generators["als"],
                                              "Hybrid": hybrid}, k=10, candidate_mask=warm_mask)
    print("\nXAI Lab overlap for this user (Jaccard of top-10 lists):")
    for pair in comparison["overlap"]:
        print(f"  {pair['a']:<8} vs {pair['b']:<8} {pair['jaccard']:.2f}")

    rng = np.random.default_rng(SEED)
    sample = rng.choice(library_sizes.index.to_numpy(), N_RULE_SAMPLE_USERS, replace=False)
    rule_ids = ["keywords", "similar_paper", "community", "similar_researchers_topic", "citation", "discovery",
                "same_author", "trending", "interest"]
    firing = {"users": N_RULE_SAMPLE_USERS, "k": 10, "seed": SEED, "topic_source": topics.source, "modes": {}}
    for mode, options in RULE_MODES.items():
        fired, n_items, none_fired, directed = Counter(), 0, 0, 0
        for sample_user in sample:
            for item in reranker.recommend(int(sample_user), k=10, mode=mode, candidate_mask=warm_mask, **options):
                rules = explainer.explain(int(sample_user), item).rules
                fired.update(rule.rule_id for rule in rules)
                directed += any(r.rule_id == "citation" and not r.sentence.startswith("Linked") for r in rules)
                none_fired += not rules
                n_items += 1
        print(f"\nRule firing rate over {N_RULE_SAMPLE_USERS} random users x top-10 ({n_items} recommendations, "
              f"{mode} mode {options or ''}):")
        for rule_id in rule_ids:
            print(f"  {rule_id:<26} {fired[rule_id] / n_items:6.1%}")
        print(f"  {'  citation with direction':<26} {directed / n_items:6.1%}")
        print(f"  {'no rule':<26} {none_fired / n_items:6.1%}")
        firing["modes"][mode] = {"recommendations": n_items, "options": options,
                                 "rates": {r: round(fired[r] / n_items, 4) for r in rule_ids},
                                 "citation_directed": round(directed / n_items, 4),
                                 "no_rule": round(none_fired / n_items, 4)}

    # Is the neighbourhood rule selective? Compare with random warm papers, and with other cut-offs.
    print("\nsimilar_researchers_topic: recommended papers vs random unread papers, by number of neighbour topics")
    warm_papers = np.flatnonzero(warm_mask)
    recommended, random_papers = [], []
    for sample_user in sample:
        library = hybrid.seen_items(int(sample_user))
        shares = explainer.user_topic_share[explainer.nearest_users(int(sample_user), library)].mean(axis=0)
        rank_of_topic = dict(zip(explainer.topic_ids[np.argsort(-shares, kind="stable")].tolist(), range(1, len(shares) + 1)))
        items = reranker.recommend(int(sample_user), k=10, mode="interest", candidate_mask=warm_mask)
        recommended += [rank_of_topic.get(item.topic_id, 10**6) for item in items]
        unread = np.setdiff1d(warm_papers, library)
        random_papers += [rank_of_topic.get(t, 10**6) for t in topics.topic_of(rng.choice(unread, 10, replace=False)).tolist()]
    firing["similar_researchers_topic_selectivity"] = {}
    for cutoff in (3, 5, 10):
        rec_share, random_share = np.mean(np.array(recommended) <= cutoff), np.mean(np.array(random_papers) <= cutoff)
        firing["similar_researchers_topic_selectivity"][f"top_{cutoff}"] = {"recommended": round(float(rec_share), 4),
                                                                             "random_unread": round(float(random_share), 4)}
        print(f"  top {cutoff:<2} topics: recommended {rec_share:6.1%}   random {random_share:6.1%}")
    (REPORTS_DIR / "rule_firing.json").write_text(json.dumps(firing, indent=2))
    print("\nSaved reports/rule_firing.json")


if __name__ == "__main__":
    main()
