"""Build and freeze the evaluation splits: train / val / test / cold_test.

Input : data/processed/interactions.parquet  (user_id, paper_id), from pipeline/load_raw.py
Output: data/splits/train.parquet, val.parquet, test.parquet, cold_test.parquet  (user_id, paper_id)
        data/splits/cold_papers.parquet                                           (paper_id)

Protocol (docs/PLAN.md, "Split protocol"):
1. Cold-start papers: 5% of all papers, drawn at random with seed 42. EVERY interaction
   with a cold paper goes to cold_test, so no model ever sees these papers in training,
   validation or warm test. They simulate brand-new papers with no saves yet.
2. Warm interactions (all the rest), per user: shuffle with seed 42, then
   20% test, 10% val, rest train. Counts are rounded half-up, with a floor of 1 for
   val and test, so every user keeps >= 1 val item, >= 1 test item and the rest in train.

The script is deterministic: same input -> byte-identical output files.

Run from the repository root:  python pipeline/split.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERACTIONS_PATH = REPO_ROOT / "data" / "processed" / "interactions.parquet"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

SEED = 42
COLD_PAPER_FRACTION = 0.05
VAL_FRACTION = 0.10
TEST_FRACTION = 0.20
N_PAPERS = 16_980  # whole catalogue; papers with no interaction can still be cold

SPLIT_NAMES = ["train", "val", "test", "cold_test"]


def round_half_up(value: float) -> int:
    """Round 2.5 -> 3 (Python's round() would give 2: banker's rounding)."""
    return int(math.floor(value + 0.5))


def split_sizes(n_items: int) -> tuple[int, int, int]:
    """Return (n_train, n_val, n_test) for a user with n_items warm interactions.

    val and test get at least 1 item each; train gets the remainder and must keep at least 1.
    """
    n_test = max(1, round_half_up(TEST_FRACTION * n_items))
    n_val = max(1, round_half_up(VAL_FRACTION * n_items))
    n_train = n_items - n_val - n_test
    if n_train < 1:
        raise ValueError(f"a user with {n_items} items cannot get 1 train, 1 val and 1 test item")
    return n_train, n_val, n_test


def pick_cold_papers(n_papers: int = N_PAPERS, seed: int = SEED) -> np.ndarray:
    """Draw 5% of paper ids without replacement, returned sorted."""
    rng = np.random.default_rng(seed)
    n_cold = round_half_up(COLD_PAPER_FRACTION * n_papers)
    return np.sort(rng.choice(n_papers, size=n_cold, replace=False))


def split_warm_per_user(warm: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Shuffle each user's warm interactions and cut them into train / val / test.

    Shuffling is done with one random key per row, then a sort by (user_id, key): this is the
    same as shuffling each user's list independently, but vectorised and reproducible.
    After the sort, rows 0..n_test-1 of a user go to test, the next n_val rows to val,
    and the rest to train.
    """
    rng = np.random.default_rng(seed)
    # Sort by (user, paper) first so the result does not depend on the input row order.
    shuffled = warm.sort_values(["user_id", "paper_id"], ignore_index=True)
    shuffled["random_key"] = rng.random(len(shuffled))
    shuffled = shuffled.sort_values(["user_id", "random_key"], ignore_index=True)
    shuffled["rank"] = shuffled.groupby("user_id").cumcount()

    user_sizes = shuffled.groupby("user_id").size()
    sizes = pd.DataFrame(
        [split_sizes(n) for n in user_sizes], index=user_sizes.index, columns=["n_train", "n_val", "n_test"]
    )
    shuffled = shuffled.join(sizes, on="user_id")

    is_test = shuffled["rank"] < shuffled["n_test"]
    is_val = ~is_test & (shuffled["rank"] < shuffled["n_test"] + shuffled["n_val"])
    is_train = ~is_test & ~is_val

    columns = ["user_id", "paper_id"]
    return {
        "train": shuffled.loc[is_train, columns],
        "val": shuffled.loc[is_val, columns],
        "test": shuffled.loc[is_test, columns],
    }


def build_splits(interactions: pd.DataFrame, seed: int = SEED) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return ({split_name: (user_id, paper_id) frame}, cold_papers frame)."""
    cold_ids = pick_cold_papers(seed=seed)
    is_cold = interactions["paper_id"].isin(cold_ids)

    splits = split_warm_per_user(interactions.loc[~is_cold, ["user_id", "paper_id"]], seed=seed)
    splits["cold_test"] = interactions.loc[is_cold, ["user_id", "paper_id"]]

    # Canonical order and dtypes, so that the files are identical on every run.
    for name in SPLIT_NAMES:
        splits[name] = splits[name].sort_values(["user_id", "paper_id"], ignore_index=True).astype("int32")
    cold_papers = pd.DataFrame({"paper_id": cold_ids.astype("int32")})
    return splits, cold_papers


def save_splits(splits: dict[str, pd.DataFrame], cold_papers: pd.DataFrame, out_dir: Path) -> None:
    """Write one parquet file per split plus cold_papers.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    cold_papers.to_parquet(out_dir / "cold_papers.parquet", index=False)


def summary_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Users, distinct papers and interactions per split, plus share of all interactions."""
    total = sum(len(frame) for frame in splits.values())
    rows = []
    for name in SPLIT_NAMES:
        frame = splits[name]
        rows.append(
            {
                "split": name,
                "users": frame["user_id"].nunique(),
                "papers": frame["paper_id"].nunique(),
                "interactions": len(frame),
                "share": f"{len(frame) / total:.1%}",
            }
        )
    return pd.DataFrame(rows).set_index("split")


def main() -> None:
    """Build the frozen splits, save them and print a summary."""
    interactions = pd.read_parquet(INTERACTIONS_PATH)
    splits, cold_papers = build_splits(interactions)
    save_splits(splits, cold_papers, SPLITS_DIR)

    print(f"Saved splits to {SPLITS_DIR.relative_to(REPO_ROOT)}/ (seed {SEED})")
    print(f"Cold-start papers: {len(cold_papers):,} of {N_PAPERS:,} "
          f"({len(cold_papers) / N_PAPERS:.1%}); "
          f"{cold_papers['paper_id'].isin(interactions['paper_id']).sum():,} of them have interactions\n")
    print(summary_table(splits).to_string(formatters={
        "users": "{:,}".format, "papers": "{:,}".format, "interactions": "{:,}".format}))

    train = splits["train"]
    n_users = interactions["user_id"].nunique()
    n_warm_papers = N_PAPERS - len(cold_papers)
    density = len(train) / (n_users * n_warm_papers)
    print(f"\nTrain density: {len(train):,} / ({n_users:,} users x {n_warm_papers:,} warm papers) "
          f"= {density:.4%}  (sparsity {1 - density:.2%})")
    print(f"Total interactions: {sum(len(f) for f in splits.values()):,} (input {len(interactions):,})")


if __name__ == "__main__":
    main()
