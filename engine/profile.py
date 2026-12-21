"""Research interest profile of one library, and the Bubble Meter.

Everything here is computed from a library (paper_ids) and the CURRENT topic provider
(engine/topics.py), so switching RESEARCHHUB_TOPIC_SOURCE to "openalex" switches the profile too.

- top keywords       : highest mean TF-IDF weights over the library (the same user profile that the
                       TF-IDF recommender scores with).
- topic distribution : share of the library in each topic.
- interest clusters  : the 1-4 SPECTER2 centroids the semantic recommender really uses
                       (interest_centroids), each shown through its 3 closest library papers.
- Bubble Meter       : bubble_score = 1 - H / log(G), with H the Shannon entropy of the library over
                       the provider's G PARENT groups. 1 = one single group (a closed bubble),
                       0 = spread evenly over all groups. Papers without a topic are ignored.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from engine.content_semantic import interest_centroids
from engine.topics import NO_TOPIC, TopicAssignment

N_KEYWORDS = 15
N_CLUSTER_PAPERS = 3
N_CLUSTER_KEYWORDS = 3


def top_keywords(library: np.ndarray, tfidf: sparse.csr_matrix, terms: np.ndarray, n: int = N_KEYWORDS) -> list[dict]:
    """The n terms with the highest mean TF-IDF weight, with the number of library papers using them."""
    if len(library) == 0:
        return []
    rows = tfidf[library]
    weights = np.asarray(rows.mean(axis=0)).ravel()
    papers_with_term = np.asarray((rows > 0).sum(axis=0)).ravel()
    best = [i for i in np.argsort(-weights, kind="stable")[:n] if weights[i] > 0]
    return [{"keyword": str(terms[i]), "weight": round(float(weights[i]), 4), "n_papers": int(papers_with_term[i])}
            for i in best]


def topic_distribution(library: np.ndarray, topics: TopicAssignment) -> list[dict]:
    """Share of the library per topic, largest first (papers without a topic are left out)."""
    known = topics.topic_of(library) if len(library) else np.array([], dtype=np.int64)
    known = known[known != NO_TOPIC]
    values, counts = np.unique(known, return_counts=True)
    order = np.lexsort((values, -counts))
    rows = []
    for topic_id, count in zip(values[order], counts[order]):
        parent = int(topics.parent_of_topics([topic_id])[0])
        rows.append({"topic_id": int(topic_id), "name": topics.topic_name(topic_id), "parent_id": parent,
                     "parent_name": topics.parent_names.get(parent, f"group {parent}"),
                     "n_papers": int(count), "share": round(float(count / len(known)), 4)})
    return rows


def interest_clusters(library: np.ndarray, embeddings: np.ndarray, tfidf: sparse.csr_matrix,
                      terms: np.ndarray) -> list[dict]:
    """The recommender's own interest centroids, described by their closest papers and top terms."""
    if len(library) == 0:
        return []
    library = np.sort(np.asarray(library))
    vectors = embeddings[library]
    similarity = vectors @ interest_centroids(vectors).T        # (n_library, n_clusters)
    cluster_of = similarity.argmax(axis=1)
    clusters = []
    for cluster in range(similarity.shape[1]):
        members = np.flatnonzero(cluster_of == cluster)
        if len(members) == 0:
            continue
        closest = members[np.argsort(-similarity[members, cluster], kind="stable")[:N_CLUSTER_PAPERS]]
        clusters.append({
            "size": int(len(members)),
            "share": round(len(members) / len(library), 4),
            "keywords": [k["keyword"] for k in top_keywords(library[members], tfidf, terms, N_CLUSTER_KEYWORDS)],
            "representative_paper_ids": [int(p) for p in library[closest]],
        })
    return sorted(clusters, key=lambda c: -c["size"])


# --------------------------------------------------------------------------- #
# Bubble Meter
# --------------------------------------------------------------------------- #
def bubble_scores(user_items: sparse.csr_matrix, topics: TopicAssignment) -> dict[str, np.ndarray]:
    """Vectorised Bubble Meter for every row of a binary (users x papers) matrix.

    Returns {"score": 1 - normalised entropy (nan when no paper has a topic), "covered": groups with
    at least one paper, "total": number of parent groups of the provider}.
    """
    groups = np.array(sorted(set(topics.topic_parent.values())), dtype=np.int64)
    paper_group = np.full(len(topics.paper_topic), NO_TOPIC, dtype=np.int64)
    known = topics.paper_topic != NO_TOPIC
    paper_group[known] = topics.parent_of_topics(topics.paper_topic[known])
    membership = (paper_group[:, None] == groups[None, :]).astype(np.float64)
    counts = np.asarray(user_items @ membership)
    totals = counts.sum(axis=1, keepdims=True)
    shares = counts / np.maximum(totals, 1)
    logs = np.log(shares, out=np.zeros_like(shares), where=shares > 0)
    entropy = -(shares * logs).sum(axis=1)
    scores = 1.0 - entropy / np.log(len(groups)) if len(groups) > 1 else np.ones(len(counts))
    scores = np.clip(scores, 0.0, 1.0)
    scores[totals.ravel() == 0] = np.nan
    return {"score": scores, "covered": (counts > 0).sum(axis=1), "total": len(groups)}


def bubble_meter(library: np.ndarray, topics: TopicAssignment, population: np.ndarray | None = None) -> dict:
    """Bubble Meter of one library; population = everyone's scores, to add a percentile."""
    row = sparse.csr_matrix((np.ones(len(library)), (np.zeros(len(library), dtype=np.int64), library)),
                            shape=(1, len(topics.paper_topic)))
    result = bubble_scores(row, topics)
    score, covered, total = float(result["score"][0]), int(result["covered"][0]), result["total"]
    if np.isnan(score):
        return {"bubble_score": None, "groups_covered": 0, "groups_total": total, "percentile": None,
                "message": "Save a few papers to measure your bubble."}
    percentile = None
    if population is not None:
        percentile = round(float((population[~np.isnan(population)] <= score).mean() * 100), 1)
    return {"bubble_score": round(score, 4), "groups_covered": covered, "groups_total": total,
            "percentile": percentile,
            "message": f"Your reading covers {covered} of {total} research areas; try Discovery mode to widen it."}
