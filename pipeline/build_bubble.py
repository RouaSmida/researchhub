"""Bubble Meter of all 5,551 dataset users (train libraries), for the current topic provider.

bubble_score = 1 - normalised Shannon entropy over the provider's parent groups (engine/profile.py).
The portal computes the same scores at startup for its percentiles; this script saves them for the
report: reports/bubble_users.csv (one row per user) and reports/bubble_meter.json (summary).
Rerun it after switching RESEARCHHUB_TOPIC_SOURCE.

Run from the repository root:  python pipeline/build_bubble.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `engine` importable

from engine.data import REPORTS_DIR, load_split, user_item_matrix  # noqa: E402
from engine.profile import bubble_scores  # noqa: E402
from engine.topics import load_topic_assignment  # noqa: E402

PERCENTILES = (5, 25, 50, 75, 95)


def main() -> None:
    """Compute, save and print the distribution."""
    topics = load_topic_assignment()
    matrix = user_item_matrix(load_split("train"))
    result = bubble_scores(matrix, topics)
    sizes = np.asarray(matrix.sum(axis=1)).ravel().astype(int)
    users = pd.DataFrame({"user_id": np.arange(len(sizes)), "library_size": sizes,
                          "bubble_score": result["score"].round(4), "groups_covered": result["covered"]})
    users.to_csv(REPORTS_DIR / "bubble_users.csv", index=False)

    scored = users.dropna(subset=["bubble_score"])
    counts, edges = np.histogram(scored["bubble_score"], bins=10, range=(0, 1))
    summary = {
        "topic_source": topics.source, "groups_total": result["total"], "users": len(scored),
        "bubble_score": {"mean": round(float(scored["bubble_score"].mean()), 4)}
        | {f"p{p}": round(float(np.percentile(scored["bubble_score"], p)), 4) for p in PERCENTILES},
        "groups_covered": {"mean": round(float(scored["groups_covered"].mean()), 2)}
        | {f"p{p}": int(np.percentile(scored["groups_covered"], p)) for p in PERCENTILES},
        "users_in_a_single_group": int((scored["groups_covered"] == 1).sum()),
        "spearman_with_library_size": round(float(spearmanr(scored["library_size"], scored["bubble_score"])[0]), 3),
        "histogram": {f"{low:.1f}-{high:.1f}": int(n) for low, high, n in zip(edges[:-1], edges[1:], counts)},
    }
    (REPORTS_DIR / "bubble_meter.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
