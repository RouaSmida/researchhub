"""Faithfulness check of the token attribution (engine/attribution.py), validation users only.

Pairs
    200 validation users (seeded sample). For each: the hybrid recommender's top-1 paper (interest
    mode, train library as the profile, exactly as served) and the library paper with the highest
    centred SPECTER2 cosine to it (the paper the similar_paper rule names).

Deletion test
    For each pair: s0 = centred similarity of the re-encoded paper (equal to the stored one).
    Remove the 10 words with the largest attribution, re-encode, measure the drop s0 - s1.
    Do the same with 10 random content words (5 draws, averaged). If the attribution is faithful,
    removing its top words lowers the similarity more. Reported: mean drops with 95% bootstrap
    confidence intervals, the paired difference with its CI, the share of pairs where top > random,
    and a Wilcoxon signed-rank test.

Agreement with TF-IDF
    (a) precision: share of the top-10 attributed words (lowercased, TF-IDF analyzer) that are
        terms of BOTH papers' TF-IDF vectors (the shared keywords of the pair);
    (b) recall: share of the keywords the keywords rule shows the user that appear among the
        top-10 attributed words.

Attributions are cached in artifacts/attribution_cache.jsonl (resumable). Writes
reports/token_attribution_eval.json.

Run: PYTHONPATH=. .venv/bin/python -m pipeline.eval_attribution [--pairs 200]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
from scipy.stats import wilcoxon

from engine.attribution import TOP_WORDS, Attribution, SimilarityAttributor, WordScore, remove_words
from engine.data import ARTIFACTS_DIR, REPORTS_DIR, load_papers, load_split

logger = logging.getLogger("eval_attribution")

SEED = 2027
N_PAIRS = 200
RANDOM_DRAWS = 5
MIN_CONTENT_WORDS = 2 * TOP_WORDS
BOOTSTRAP = 10_000
CACHE_PATH = ARTIFACTS_DIR / "attribution_cache.jsonl"
OUTPUT_PATH = REPORTS_DIR / "token_attribution_eval.json"


def load_cache() -> dict[str, dict]:
    if not CACHE_PATH.exists():
        return {}
    rows, damaged = [], 0
    for line in CACHE_PATH.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            damaged += int(bool(line.strip()))      # a line cut by a crash: recomputed below
    if damaged:
        logger.warning("attribution cache: %d damaged line(s) dropped", damaged)
        CACHE_PATH.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {f"{row['paper_id']}-{row['library_paper_id']}": row for row in rows}


def from_dict(row: dict) -> Attribution:
    words = [WordScore(**word) for word in row["words"]]
    return Attribution(**{**row, "words": words})


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    """95% percentile bootstrap interval of the mean."""
    means = rng.choice(values, size=(BOOTSTRAP, len(values)), replace=True).mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def select_pairs(engine, n_pairs: int) -> list[dict]:
    """(validation user, top-1 hybrid recommendation, closest library paper)."""
    from backend.app.services.engine import UserContext

    train, val = load_split("train"), load_split("val")
    users = np.sort(val["user_id"].unique())
    rng = np.random.default_rng(SEED)
    pairs = []
    for user_id in rng.permutation(users):
        library = np.sort(train.loc[train["user_id"] == user_id, "paper_id"].to_numpy())
        if len(library) == 0:
            continue
        user = UserContext(dataset_user_id=int(user_id), library=library, library_is_train=True)
        items, _ = engine.recommend(user, k=1, strategy="hybrid", mode="interest")
        if not items:
            continue
        paper_id = int(items[0].paper_id)
        similarities = engine.similarity_vectors[library] @ engine.similarity_vectors[paper_id]
        best = int(np.argmax(similarities))
        keywords_rule = engine.explainer.rule_keywords(paper_id, library)
        pairs.append({"user_id": int(user_id), "paper_id": paper_id, "library_paper_id": int(library[best]),
                      "stored_similarity": round(float(similarities[best]), 4),
                      "rule_keywords": keywords_rule.evidence["keywords"] if keywords_rule else []})
        if len(pairs) == n_pairs:
            break
    return pairs


def shared_terms(engine, paper_id: int, library_paper_id: int) -> set[str]:
    """Unigrams of the TF-IDF terms present in both papers."""
    tfidf = engine.explainer.tfidf
    common = set(tfidf[paper_id].indices) & set(tfidf[library_paper_id].indices)
    return {token for term in common for token in str(engine.explainer.terms[term]).split()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    args = parser.parse_args()

    import joblib

    from backend.app.services.engine import EngineService

    engine = EngineService()
    papers = load_papers()
    analyzer = joblib.load(ARTIFACTS_DIR / "tfidf_vectorizer.joblib").build_analyzer()
    attributor = SimilarityAttributor(engine.embeddings, threads=8)
    started = time.perf_counter()
    attributor.ensure_loaded()
    load = {"seconds": round(time.perf_counter() - started, 2), "memory_mb": round(attributor.memory_mb, 1)}

    pairs = select_pairs(engine, args.pairs)
    cache = load_cache()
    rng = np.random.default_rng(SEED)
    rows, skipped = [], []
    for index, pair in enumerate(pairs, start=1):
        key = f"{pair['paper_id']}-{pair['library_paper_id']}"
        title, abstract = str(papers.at[pair["paper_id"], "title"]), str(papers.at[pair["paper_id"], "abstract"] or "")
        library_vector = engine.embeddings[pair["library_paper_id"]]
        if key in cache:
            attribution = from_dict(cache[key])
        else:
            attribution = attributor.attribute(pair["paper_id"], title, abstract, pair["library_paper_id"], library_vector)
            with CACHE_PATH.open("a") as cache_file:
                cache_file.write(json.dumps(attribution.to_dict()) + "\n")
        if len(attribution.words) < MIN_CONTENT_WORDS or len(attribution.top()) < TOP_WORDS:
            skipped.append({"pair": key, "content_words": len(attribution.words)})
            continue

        top = attribution.top()
        drop_top = attribution.similarity - attributor.similarity(*remove_words(title, abstract, top), library_vector)
        random_drops = []
        for _ in range(RANDOM_DRAWS):
            chosen = rng.choice(len(attribution.words), size=TOP_WORDS, replace=False)
            removed = [attribution.words[i] for i in chosen]
            random_drops.append(attribution.similarity - attributor.similarity(*remove_words(title, abstract, removed),
                                                                              library_vector))
        top_tokens = {token for word in top for token in analyzer(word.text)}
        common = shared_terms(engine, pair["paper_id"], pair["library_paper_id"])
        rule_tokens = [keyword for keyword in pair["rule_keywords"]]
        rows.append({
            **pair, "similarity": attribution.similarity, "baseline_similarity": attribution.baseline_similarity,
            "ig_delta": attribution.delta, "seconds": attribution.seconds, "truncated": attribution.truncated,
            "top_words": [word.text for word in top],
            "drop_top": round(float(drop_top), 4), "drop_random": round(float(np.mean(random_drops)), 4),
            "tfidf_precision": round(len(top_tokens & common) / max(len(top_tokens), 1), 3),
            "rule_keyword_recall": (round(sum(all(t in top_tokens for t in keyword.split()) for keyword in rule_tokens)
                                          / len(rule_tokens), 3) if rule_tokens else None),
        })
        print(f"{index}/{len(pairs)} {key} sim={attribution.similarity:.3f} top={drop_top:+.3f} "
              f"random={np.mean(random_drops):+.3f} delta={attribution.delta:+.4f} {attribution.seconds}s", flush=True)

    drop_top = np.array([row["drop_top"] for row in rows])
    drop_random = np.array([row["drop_random"] for row in rows])
    difference = drop_top - drop_random
    boot = np.random.default_rng(SEED)
    recall = [row["rule_keyword_recall"] for row in rows if row["rule_keyword_recall"] is not None]
    summary = {
        "split": "validation users only (test split locked)",
        "method": "Integrated Gradients (Captum LayerIntegratedGradients) on SPECTER2 input word embeddings, "
                  f"{attributor.steps} steps, [PAD] baseline keeping [CLS]/[SEP]; sub-words summed into words; "
                  "target = centred cosine with the closest library paper (the similar_paper rule's number)",
        "pairs": len(rows), "skipped_short_texts": len(skipped),
        "deletion_test": {
            "words_removed": TOP_WORDS, "random_draws_per_pair": RANDOM_DRAWS,
            "mean_drop_top_words": round(float(drop_top.mean()), 4), "ci95_top": bootstrap_ci(drop_top, boot),
            "mean_drop_random_words": round(float(drop_random.mean()), 4), "ci95_random": bootstrap_ci(drop_random, boot),
            "mean_difference": round(float(difference.mean()), 4), "ci95_difference": bootstrap_ci(difference, boot),
            "share_pairs_top_greater": round(float(np.mean(difference > 0)), 3),
            "wilcoxon_p": float(wilcoxon(drop_top, drop_random, alternative="greater").pvalue),
        },
        "tfidf_agreement": {
            "top10_words_that_are_shared_tfidf_terms": round(float(np.mean([r["tfidf_precision"] for r in rows])), 3),
            "rule_keywords_found_in_top10": round(float(np.mean(recall)), 3) if recall else None,
            "pairs_with_keywords_rule": len(recall),
        },
        "ig_completeness": {"mean_abs_delta": round(float(np.mean([abs(r["ig_delta"]) for r in rows])), 4),
                            "mean_similarity": round(float(np.mean([r["similarity"] for r in rows])), 4),
                            "max_abs_recomputed_minus_stored": round(float(max(abs(r["similarity"] - r["stored_similarity"])
                                                                                for r in rows)), 4)},
        "cost": {"model_load": load, "seconds_per_pair_p50": round(float(np.median([r["seconds"] for r in rows])), 2),
                 "seconds_per_pair_p95": round(float(np.percentile([r["seconds"] for r in rows], 95)), 2),
                 "threads": attributor.threads},
        "rows": rows, "skipped": skipped,
    }
    OUTPUT_PATH.write_text(json.dumps(summary, indent=1))
    print(json.dumps({key: value for key, value in summary.items() if key not in ("rows", "skipped")}, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    main()
