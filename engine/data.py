"""Paths and loaders shared by every engine module: papers, splits and the user-item matrix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
REPORTS_DIR = REPO_ROOT / "reports"

N_USERS = 5_551
N_PAPERS = 16_980


def load_papers() -> pd.DataFrame:
    """papers(paper_id, citeulike_id, title, abstract), row i = paper_id i."""
    papers = pd.read_parquet(PROCESSED_DIR / "papers.parquet")
    assert (papers["paper_id"].to_numpy() == np.arange(N_PAPERS)).all(), "papers must be ordered by paper_id"
    return papers


def paper_texts(papers: pd.DataFrame, separator: str = ". ") -> list[str]:
    """Title + separator + abstract for every paper, in paper_id order."""
    return (papers["title"].fillna("") + separator + papers["abstract"].fillna("")).tolist()


def load_split(name: str) -> pd.DataFrame:
    """One frozen split (train, val, test, cold_test) as (user_id, paper_id)."""
    return pd.read_parquet(SPLITS_DIR / f"{name}.parquet")


def load_cold_papers() -> np.ndarray:
    """Sorted array of the 849 cold-start paper_ids."""
    return pd.read_parquet(SPLITS_DIR / "cold_papers.parquet")["paper_id"].to_numpy()


def user_item_matrix(interactions: pd.DataFrame) -> sparse.csr_matrix:
    """Binary CSR matrix of shape (N_USERS, N_PAPERS): 1 where the user saved the paper."""
    values = np.ones(len(interactions), dtype=np.float32)
    matrix = sparse.csr_matrix(
        (values, (interactions["user_id"].to_numpy(), interactions["paper_id"].to_numpy())),
        shape=(N_USERS, N_PAPERS),
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def items_by_user(interactions: pd.DataFrame) -> dict[int, np.ndarray]:
    """{user_id: array of paper_ids} for one split."""
    return {int(user): group.to_numpy() for user, group in interactions.groupby("user_id")["paper_id"]}
