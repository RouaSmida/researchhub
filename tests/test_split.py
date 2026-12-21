"""Tests for pipeline/split.py: no leakage between splits, per-user guarantees, determinism.

Run from the repository root:  pytest tests/test_split.py -v
Needs data/processed/interactions.parquet (python pipeline/load_raw.py).
"""

from __future__ import annotations

import hashlib
from itertools import combinations

import pandas as pd
import pytest

from pipeline import split

FILES = [f"{name}.parquet" for name in split.SPLIT_NAMES] + ["cold_papers.parquet"]


@pytest.fixture(scope="module")
def interactions() -> pd.DataFrame:
    if not split.INTERACTIONS_PATH.exists():
        pytest.skip("run pipeline/load_raw.py first")
    return pd.read_parquet(split.INTERACTIONS_PATH)


@pytest.fixture(scope="module")
def built(interactions):
    """One run of the split, kept in memory: (splits dict, cold_papers frame)."""
    return split.build_splits(interactions)


def pair_set(frame: pd.DataFrame) -> set[tuple[int, int]]:
    return set(zip(frame["user_id"], frame["paper_id"]))


@pytest.mark.needs_artifacts
def test_no_pair_in_two_splits(built, interactions):
    splits, _ = built
    pairs = {name: pair_set(frame) for name, frame in splits.items()}
    for first, second in combinations(split.SPLIT_NAMES, 2):
        overlap = pairs[first] & pairs[second]
        assert not overlap, f"{len(overlap)} pairs in both {first} and {second}"
    # Nothing lost, nothing invented.
    assert sum(len(p) for p in pairs.values()) == len(interactions)
    assert set().union(*pairs.values()) == pair_set(interactions)


@pytest.mark.needs_artifacts
def test_cold_papers_only_in_cold_test(built):
    splits, cold_papers = built
    cold = set(cold_papers["paper_id"])
    assert len(cold) == split.round_half_up(0.05 * split.N_PAPERS)
    for name in ["train", "val", "test"]:
        assert not splits[name]["paper_id"].isin(cold).any(), f"cold paper found in {name}"
    assert splits["cold_test"]["paper_id"].isin(cold).all()


@pytest.mark.needs_artifacts
def test_every_user_has_train_val_test(built, interactions):
    splits, _ = built
    all_users = set(interactions["user_id"])
    for name in ["train", "val", "test"]:
        counts = splits[name].groupby("user_id").size()
        assert set(counts.index) == all_users, f"some users have no {name} item"
        assert counts.min() >= 1


@pytest.mark.needs_artifacts
def test_rerun_gives_identical_files(interactions, tmp_path):
    """Two independent runs must produce byte-identical parquet files."""
    for run in ["a", "b"]:
        splits, cold_papers = split.build_splits(interactions)
        split.save_splits(splits, cold_papers, tmp_path / run)
    for file_name in FILES:
        digest_a = hashlib.sha256((tmp_path / "a" / file_name).read_bytes()).hexdigest()
        digest_b = hashlib.sha256((tmp_path / "b" / file_name).read_bytes()).hexdigest()
        assert digest_a == digest_b, f"{file_name} differs between runs"


@pytest.mark.needs_artifacts
def test_frozen_files_match_a_fresh_run(built):
    """The files on disk in data/splits/ are exactly what the code produces now."""
    if not (split.SPLITS_DIR / "train.parquet").exists():
        pytest.skip("run pipeline/split.py first")
    splits, cold_papers = built
    for name in split.SPLIT_NAMES:
        pd.testing.assert_frame_equal(pd.read_parquet(split.SPLITS_DIR / f"{name}.parquet"), splits[name])
    pd.testing.assert_frame_equal(pd.read_parquet(split.SPLITS_DIR / "cold_papers.parquet"), cold_papers)


@pytest.mark.parametrize("n_items", [3, 7, 10, 11, 25, 100])
def test_split_sizes_rule(n_items):
    n_train, n_val, n_test = split.split_sizes(n_items)
    assert n_train + n_val + n_test == n_items
    assert min(n_train, n_val, n_test) >= 1
