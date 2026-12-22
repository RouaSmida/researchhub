"""Pluggable topic assignment: paper_id -> topic_id, and topic_id -> parent_id (a 2-level tree).

The re-ranker (diversity cap, discovery) and the explainer only use the TopicAssignment object,
never where it came from, so the source can change with a setting (engine/config.py):
- "kmeans"  : topic = k-means cluster of the SPECTER2 embeddings (k = 60),
              parent = k-means of the 60 topic centroids (k = 12).
              Each cluster is named by its 3 highest-weight TF-IDF terms.
- "openalex": topic = OpenAlex subfield, parent = OpenAlex field (the default since enrichment).
              Papers OpenAlex could not match (or that have no primary_topic) get the most common
              subfield among their 10 nearest SPECTER2 neighbours (mean-centred cosine) that do
              have one; they are marked `inferred` (topic_source = "inferred" in the database).
              Built by pipeline/build_openalex.py into artifacts/topics_openalex.json.
A paper without a topic gets topic_id -1 and is ignored by the topic rules (never capped, never
counted as discovery); with the OpenAlex provider this no longer happens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans

from engine import config
from engine.data import ARTIFACTS_DIR, N_PAPERS, REPO_ROOT

KMEANS_PATH = ARTIFACTS_DIR / "topics_kmeans.json"
OPENALEX_PATH = REPO_ROOT / "data" / "enriched" / "openalex.parquet"
OPENALEX_TOPICS_PATH = ARTIFACTS_DIR / "topics_openalex.json"
NO_TOPIC = -1
N_INFERENCE_NEIGHBOURS = 10


@dataclass
class TopicAssignment:
    """A two-level topic tree over papers."""

    source: str
    paper_topic: np.ndarray                     # (N_PAPERS,) int, NO_TOPIC when unknown
    topic_parent: dict[int, int]                # topic_id -> parent_id
    topic_names: dict[int, str] = field(default_factory=dict)
    parent_names: dict[int, str] = field(default_factory=dict)
    inferred: np.ndarray | None = None          # (N_PAPERS,) bool: topic guessed from neighbours
    _centroids: dict[int, np.ndarray] | None = field(default=None, repr=False)

    def topic_of(self, paper_ids) -> np.ndarray:
        return self.paper_topic[np.asarray(paper_ids, dtype=np.int64)]

    def parent_of_topics(self, topic_ids) -> np.ndarray:
        return np.array([self.topic_parent.get(int(t), NO_TOPIC) for t in np.atleast_1d(topic_ids)], dtype=np.int64)

    def topic_name(self, topic_id: int) -> str:
        return self.topic_names.get(int(topic_id), f"topic {topic_id}")

    def centroids(self, embeddings: np.ndarray) -> dict[int, np.ndarray]:
        """Mean (L2-normalised) embedding of each topic's papers; used for cold-start profiles."""
        if self._centroids is None:
            self._centroids = {}
            for topic_id in self.topic_parent:
                members = np.flatnonzero(self.paper_topic == topic_id)
                if len(members):
                    centroid = embeddings[members].mean(axis=0)
                    self._centroids[topic_id] = centroid / np.linalg.norm(centroid)
        return self._centroids

    # ------------------------------------------------------------ persistence
    def to_json(self, path: Path) -> None:
        payload = {
            "source": self.source,
            "paper_topic": self.paper_topic.tolist(),
            "topic_parent": {str(t): int(p) for t, p in self.topic_parent.items()},
            "topic_names": {str(t): n for t, n in self.topic_names.items()},
            "parent_names": {str(p): n for p, n in self.parent_names.items()},
        }
        if self.inferred is not None:
            payload["inferred_paper_ids"] = np.flatnonzero(self.inferred).tolist()
        path.write_text(json.dumps(payload))

    @classmethod
    def from_json(cls, path: Path) -> "TopicAssignment":
        payload = json.loads(path.read_text())
        inferred = None
        if "inferred_paper_ids" in payload:
            inferred = np.zeros(len(payload["paper_topic"]), dtype=bool)
            inferred[np.array(payload["inferred_paper_ids"], dtype=np.int64)] = True
        return cls(
            source=payload["source"],
            paper_topic=np.array(payload["paper_topic"], dtype=np.int64),
            topic_parent={int(t): int(p) for t, p in payload["topic_parent"].items()},
            topic_names={int(t): n for t, n in payload["topic_names"].items()},
            parent_names={int(p): n for p, n in payload["parent_names"].items()},
            inferred=inferred,
        )


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def top_terms(tfidf_rows: sparse.csr_matrix, terms: np.ndarray, n: int = 3) -> str:
    """Name a group of papers by the n terms with the highest mean TF-IDF weight."""
    mean_weights = np.asarray(tfidf_rows.mean(axis=0)).ravel()
    return ", ".join(terms[np.argsort(-mean_weights)[:n]])


def build_kmeans_topics(
    embeddings: np.ndarray,
    tfidf_matrix: sparse.csr_matrix,
    terms: np.ndarray,
    n_topics: int = 60,
    n_parents: int = 12,
    seed: int = 42,
) -> TopicAssignment:
    """Topics = k-means on paper embeddings; parents = k-means on the topic centroids."""
    topic_model = KMeans(n_clusters=n_topics, n_init=10, random_state=seed).fit(embeddings)
    paper_topic = topic_model.labels_.astype(np.int64)
    centroids = topic_model.cluster_centers_ / np.linalg.norm(topic_model.cluster_centers_, axis=1, keepdims=True)
    parent_model = KMeans(n_clusters=n_parents, n_init=10, random_state=seed).fit(centroids)
    topic_parent = {t: int(parent_model.labels_[t]) for t in range(n_topics)}

    topic_names = {t: top_terms(tfidf_matrix[paper_topic == t], terms) for t in range(n_topics)}
    parent_names = {}
    for parent in range(n_parents):
        member_topics = [t for t, p in topic_parent.items() if p == parent]
        parent_names[parent] = top_terms(tfidf_matrix[np.isin(paper_topic, member_topics)], terms)
    return TopicAssignment("kmeans", paper_topic, topic_parent, topic_names, parent_names)


def openalex_topics(path: Path = OPENALEX_PATH) -> TopicAssignment:
    """Topic = OpenAlex subfield, parent = field, as OpenAlex gives them; unmatched papers get NO_TOPIC."""
    import pandas as pd

    table = pd.read_parquet(path).dropna(subset=["subfield_id", "field_id"])
    paper_topic = np.full(N_PAPERS, NO_TOPIC, dtype=np.int64)
    paper_topic[table["paper_id"].to_numpy()] = table["subfield_id"].astype(int).to_numpy()
    pairs = table.drop_duplicates("subfield_id")
    return TopicAssignment(
        source="openalex",
        paper_topic=paper_topic,
        topic_parent=dict(zip(pairs["subfield_id"].astype(int), pairs["field_id"].astype(int))),
        topic_names=dict(zip(pairs["subfield_id"].astype(int), pairs["subfield"])),
        parent_names=dict(zip(pairs["field_id"].astype(int), pairs["field"])),
    )


def infer_missing_topics(topics: TopicAssignment, centred_embeddings: np.ndarray,
                         n_neighbours: int = N_INFERENCE_NEIGHBOURS) -> TopicAssignment:
    """Give every paper without a topic the most common topic of its n nearest neighbours that have one.

    Neighbours by mean-centred SPECTER2 cosine. Ties between topics go to the larger summed
    similarity (then the lower topic id), so the result is deterministic.
    """
    paper_topic = topics.paper_topic.copy()
    missing = np.flatnonzero(paper_topic == NO_TOPIC)
    known = np.flatnonzero(paper_topic != NO_TOPIC)
    for start in range(0, len(missing), 1024):
        rows = missing[start:start + 1024]
        similarity = centred_embeddings[rows] @ centred_embeddings[known].T           # (rows, known)
        nearest = np.argpartition(-similarity, n_neighbours, axis=1)[:, :n_neighbours]
        for position, (paper_id, neighbours) in enumerate(zip(rows, nearest)):
            votes: dict[int, list[float]] = {}
            for column in neighbours:
                topic = int(paper_topic[known[column]])
                votes.setdefault(topic, []).append(float(similarity[position, column]))
            paper_topic[paper_id] = min(votes, key=lambda t: (-len(votes[t]), -sum(votes[t]), t))
    inferred = np.zeros(len(paper_topic), dtype=bool)
    inferred[missing] = True
    return TopicAssignment(topics.source, paper_topic, dict(topics.topic_parent), dict(topics.topic_names),
                           dict(topics.parent_names), inferred=inferred)


def load_topic_assignment(source: str | None = None) -> TopicAssignment:
    """The configured topic source (RESEARCHHUB_TOPIC_SOURCE), with no code change needed to switch."""
    source = source or config.TOPIC_SOURCE
    if source == "kmeans":
        return TopicAssignment.from_json(KMEANS_PATH)
    if source == "openalex":
        return TopicAssignment.from_json(OPENALEX_TOPICS_PATH)
    raise ValueError(f"unknown topic source {source!r} (expected 'kmeans' or 'openalex')")
