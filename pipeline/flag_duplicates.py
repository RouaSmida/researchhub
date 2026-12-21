"""Flag duplicate papers. Papers are KEPT, never merged; paper ids do not change.

A pair (paper_a < paper_b) is flagged for one or more of these reasons:
- same_title    : identical titles after lower-casing and dropping punctuation;
- same_abstract : identical abstracts;
- near_duplicate: mean-centred SPECTER2 cosine > 0.95 (centred because raw cosines are ~0.82 even
                  for random papers, see engine/content_semantic.py).
A pair is CONFIRMED when the titles match (rapidfuzz token_sort_ratio >= 90 on normalised titles)
AND the centred cosine is >= 0.95: same title and same content. Only confirmed pairs are acted on:
the engine never recommends the confirmed twin of a paper in the user's library (engine/duplicates.py).
A pair with one signal only ("Part 1" / "Part 2", a reprinted abstract) stays a flag for the report.

Why flag instead of merge (numbers in notebooks/01_eda.ipynb, section i): the flags are candidates,
not certainties (e.g. "Part 1" / "Part 2" of one study), they concern well under 1% of the papers,
and merging would change paper ids, the published dataset counts and the frozen splits.

Output: data/processed/duplicate_papers.parquet (paper_a, paper_b, cosine, title_ratio, same_title,
same_abstract, near_duplicate, confirmed). Run from the repository root:  python pipeline/flag_duplicates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.content_semantic import center_embeddings, load_embeddings  # noqa: E402
from engine.data import PROCESSED_DIR, load_papers  # noqa: E402

NEAR_DUPLICATE_COSINE = 0.95
CONFIRMED_TITLE_RATIO = 90
OUTPUT_PATH = PROCESSED_DIR / "duplicate_papers.parquet"
CHUNK = 2_000


def normalise_title(titles: pd.Series) -> pd.Series:
    """Lower case, every run of non-alphanumeric characters becomes one space."""
    return titles.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def equal_pairs(values: pd.Series) -> set[tuple[int, int]]:
    """All pairs of row positions holding the same non-empty value."""
    pairs = set()
    for _, rows in values[values != ""].groupby(values).groups.items():
        rows = sorted(rows)
        pairs.update((a, b) for i, a in enumerate(rows) for b in rows[i + 1:])
    return pairs


def close_pairs(vectors: np.ndarray, threshold: float = NEAR_DUPLICATE_COSINE) -> set[tuple[int, int]]:
    """All pairs of unit vectors with cosine above the threshold (computed in chunks)."""
    pairs = set()
    for start in range(0, len(vectors), CHUNK):
        a, b = np.nonzero(vectors[start:start + CHUNK] @ vectors.T > threshold)
        pairs.update((int(i), int(j)) for i, j in zip(a + start, b) if i < j)
    return pairs


def find_duplicates(papers: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    """One row per flagged pair with its reasons."""
    same_title = equal_pairs(normalise_title(papers["title"]))
    same_abstract = equal_pairs(papers["abstract"])
    near = close_pairs(vectors)
    titles = normalise_title(papers["title"]).tolist()
    rows = []
    for a, b in sorted(same_title | same_abstract | near):
        cosine = float(vectors[a] @ vectors[b])
        title_ratio = fuzz.token_sort_ratio(titles[a], titles[b])
        rows.append({"paper_a": a, "paper_b": b, "cosine": cosine, "title_ratio": title_ratio,
                     "same_title": (a, b) in same_title, "same_abstract": (a, b) in same_abstract,
                     "near_duplicate": (a, b) in near,
                     "confirmed": title_ratio >= CONFIRMED_TITLE_RATIO and cosine >= NEAR_DUPLICATE_COSINE})
    return pd.DataFrame(rows)


def main() -> None:
    """Write the flag table and print a summary."""
    papers = load_papers()
    pairs = find_duplicates(papers, center_embeddings(load_embeddings()))
    pairs.to_parquet(OUTPUT_PATH, index=False)
    flagged = pd.unique(pairs[["paper_a", "paper_b"]].to_numpy().ravel())
    print(f"{len(pairs)} flagged pairs, {len(flagged)} papers ({len(flagged) / len(papers):.2%}) -> "
          f"data/processed/{OUTPUT_PATH.name}")
    print(pairs[["same_title", "same_abstract", "near_duplicate", "confirmed"]].sum().to_string())
    confirmed = pairs[pairs["confirmed"]]
    print(f"confirmed twins: {len(confirmed)} pairs, {pd.unique(confirmed[['paper_a', 'paper_b']].to_numpy().ravel()).size} papers")


if __name__ == "__main__":
    main()
