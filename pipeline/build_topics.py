"""Build the provisional topic tree: k-means on SPECTER2 embeddings (60 topics, 12 parents).

Output: artifacts/topics_kmeans.json  (paper_topic, topic_parent, topic_names, parent_names)

This is a stand-in until the OpenAlex taxonomy is ready; the engine reads topics only through
engine.topics.load_topic_assignment(), so switching later is a setting
(RESEARCHHUB_TOPIC_SOURCE=openalex), not a code change.

Run from the repository root:  python pipeline/build_topics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.content_semantic import EMBEDDINGS_PATH  # noqa: E402
from engine.content_tfidf import make_vectorizer  # noqa: E402
from engine.data import load_papers, paper_texts  # noqa: E402
from engine.topics import KMEANS_PATH, build_kmeans_topics  # noqa: E402


def main() -> None:
    """Cluster, name and save the topics, then print the tree."""
    embeddings = np.load(EMBEDDINGS_PATH)
    vectorizer = make_vectorizer()
    tfidf = vectorizer.fit_transform(paper_texts(load_papers())).tocsr()
    topics = build_kmeans_topics(embeddings, tfidf, vectorizer.get_feature_names_out())
    topics.to_json(KMEANS_PATH)

    sizes = np.bincount(topics.paper_topic)
    print(f"Saved {KMEANS_PATH.name}: {len(topics.topic_parent)} topics, {len(topics.parent_names)} parents; "
          f"topic sizes min {sizes.min()}, median {int(np.median(sizes))}, max {sizes.max()}")
    for parent, name in sorted(topics.parent_names.items()):
        children = [t for t, p in topics.topic_parent.items() if p == parent]
        print(f"  parent {parent:>2} [{name}] -> {len(children)} topics, e.g. "
              + "; ".join(topics.topic_names[t] for t in children[:2]))


if __name__ == "__main__":
    main()
