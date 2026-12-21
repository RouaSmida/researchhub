"""Confirmed duplicate papers ("twins"), and the rule that uses them.

CiteULike-a sometimes lists one work twice: two editions, "&" instead of "and", a missing article.
pipeline/flag_duplicates.py marks a pair as CONFIRMED when the titles match (token_sort_ratio >= 90)
and the content matches (centred SPECTER2 cosine >= 0.95). Papers are never merged (ids, published
counts and frozen splits stay as they are).

Rule: the confirmed twin of a paper the user already has is never recommended. Saving one edition
of a book makes the other edition as "previously selected" as the first. Every strategy applies it
(engine/base.py and engine/hybrid.py exclude Twins.expand(library) instead of the library alone), and
the API also removes the twins of removed and downvoted papers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine.data import PROCESSED_DIR

DUPLICATES_PATH = PROCESSED_DIR / "duplicate_papers.parquet"


class Twins:
    """Symmetric lookup paper -> its confirmed twins."""

    def __init__(self, pairs: np.ndarray) -> None:
        """pairs: (n, 2) paper ids of the confirmed pairs."""
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        both_ways = np.vstack([pairs, pairs[:, ::-1]])
        self.pairs = pairs
        self._partners: dict[int, np.ndarray] = {
            int(paper): group for paper, group in pd.Series(both_ways[:, 1]).groupby(both_ways[:, 0]).agg(np.array).items()
        }

    def __len__(self) -> int:
        return len(self.pairs)

    def twins_of(self, papers) -> np.ndarray:
        """Sorted twins of the given papers that are not themselves among them."""
        papers = np.asarray(papers, dtype=np.int64)
        if not self._partners or len(papers) == 0:
            return np.array([], dtype=np.int64)
        found = [self._partners[p] for p in papers.tolist() if p in self._partners]
        if not found:
            return np.array([], dtype=np.int64)
        return np.setdiff1d(np.concatenate(found), papers)

    def expand(self, papers) -> np.ndarray:
        """The papers and their twins: everything that counts as already selected."""
        papers = np.asarray(papers, dtype=np.int64)
        twins = self.twins_of(papers)
        return np.concatenate([papers, twins]) if len(twins) else papers


NO_TWINS = Twins(np.zeros((0, 2), dtype=np.int64))


def load_twins(path: Path = DUPLICATES_PATH) -> Twins:
    """The confirmed pairs of pipeline/flag_duplicates.py (run it first)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run pipeline/flag_duplicates.py")
    table = pd.read_parquet(path)
    if "confirmed" not in table:
        raise ValueError(f"{path.name} has no 'confirmed' column: run pipeline/flag_duplicates.py again")
    return Twins(table.loc[table["confirmed"], ["paper_a", "paper_b"]].to_numpy())
