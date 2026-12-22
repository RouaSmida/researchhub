"""Topic trends from OpenAlex publication years (CiteULike-a has no save timestamps).

Why publication years: the dataset records WHO saved a paper but never WHEN, so a temporal split
or "trending among users" cannot be computed. What can be measured is how many papers of each
subfield in this collection were published each year: a subfield whose yearly count rises faster
than the rest is "emerging" among the papers these researchers read.

Definitions (all on the papers of the dataset, by publication year)
- counts[group, year]        papers of the group published that year
- effective year range       contiguous years around the peak year: going back while a year holds at
                             least MIN_START_FRACTION (10%) of the peak count (the sparse early tail),
                             going forward while it holds at least MIN_END_FRACTION (50%). The end is
                             stricter because the collection stops: its last year is incomplete
                             (2010: 674 papers, 41% of the 2005 peak), and a window ending there makes
                             every subfield look as if it shrank
- window                     the last WINDOW_YEARS years of the range (or of the years <= a cut-off)
- trend_score                slope of a least-squares line through the window's counts,
                             divided by the window's mean yearly count (a relative growth per year)
- support                    papers of the group inside the window; groups below MIN_SUPPORT get no
                             score (0 for the re-ranker), because a slope on 3 papers is noise
- emerging                   the top EMERGING_SHARE (10%) of the supported groups by trend_score
                             (a ranking; the trending explanation additionally needs growth > 0)
- growth                     (fitted value at the window's end - at its start) / fitted start, the
                             "grew X%" of the trending explanation (None if the fitted start <= 0)

Backtest: for a cut-off year Y, scores use only years <= Y; a flagged group is a hit if its share
of all papers rose from Y to Y+1. Precision is compared with the same test for random groups.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from engine.data import ARTIFACTS_DIR
from engine.topics import NO_TOPIC

TRENDS_PATH = ARTIFACTS_DIR / "trends.json"
WINDOW_YEARS = 5
MIN_SUPPORT = 20
EMERGING_SHARE = 0.10
MIN_START_FRACTION = 0.10
MIN_END_FRACTION = 0.50
RANDOM_BASELINE_DRAWS = 1000
SEED = 42


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #
def yearly_counts(years: np.ndarray, groups: np.ndarray, weights: np.ndarray | None = None) -> pd.DataFrame:
    """(groups x years) table of paper counts (or summed weights, e.g. saves); unknown years/groups dropped."""
    frame = pd.DataFrame({"year": years, "group": groups, "weight": 1.0 if weights is None else weights})
    frame = frame[frame["year"].notna() & (frame["group"] != NO_TOPIC)]
    frame["year"] = frame["year"].astype(int)
    table = frame.pivot_table(index="group", columns="year", values="weight", aggfunc="sum", fill_value=0.0)
    return table.sort_index(axis=0).sort_index(axis=1)


def choose_year_range(papers_per_year: pd.Series, start_fraction: float = MIN_START_FRACTION,
                      end_fraction: float = MIN_END_FRACTION) -> tuple[int, int]:
    """Contiguous years around the peak: back while count >= start_fraction x peak, forward while >= end_fraction x peak."""
    counts = papers_per_year.sort_index()
    peak = int(counts.idxmax())
    start = end = peak
    while start - 1 in counts.index and counts[start - 1] >= start_fraction * counts.max():
        start -= 1
    while end + 1 in counts.index and counts[end + 1] >= end_fraction * counts.max():
        end += 1
    return start, end


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def window_years(end_year: int, window: int = WINDOW_YEARS) -> list[int]:
    return list(range(end_year - window + 1, end_year + 1))


def trend_table(counts: pd.DataFrame, end_year: int, window: int = WINDOW_YEARS,
                min_support: int = MIN_SUPPORT) -> pd.DataFrame:
    """One row per group: support, mean, slope, trend_score (NaN below min_support), growth."""
    years = window_years(end_year, window)
    block = counts.reindex(columns=years, fill_value=0.0).to_numpy(dtype=np.float64)
    x = np.array(years, dtype=np.float64) - np.mean(years)
    slope = block @ x / (x @ x)                     # least-squares slope per row
    mean = block.mean(axis=1)
    support = block.sum(axis=1)
    fitted_start = mean + slope * x[0]
    fitted_end = mean + slope * x[-1]
    supported = support >= min_support
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(supported & (mean > 0), slope / mean, np.nan)
        growth = np.where(supported & (fitted_start > 0), (fitted_end - fitted_start) / fitted_start, np.nan)
    return pd.DataFrame({"support": support, "mean_per_year": mean, "slope": slope, "trend_score": score,
                         "growth": growth}, index=counts.index)


def emerging_groups(table: pd.DataFrame, share: float = EMERGING_SHARE) -> list[int]:
    """The top `share` of supported groups by trend_score (at least one), best first."""
    scored = table["trend_score"].dropna().sort_values(ascending=False, kind="stable")
    n_flagged = max(1, math.ceil(share * len(scored)))
    return [int(g) for g in scored.index[:n_flagged]]


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def backtest(counts: pd.DataFrame, cutoffs: list[int], window: int = WINDOW_YEARS, min_support: int = MIN_SUPPORT,
             share: float = EMERGING_SHARE, draws: int = RANDOM_BASELINE_DRAWS, seed: int = SEED) -> list[dict]:
    """For each cut-off Y: flag emerging groups with years <= Y, and check whether their share grew in Y+1.

    precision      = flagged groups whose share of all papers rose from Y to Y+1, / flagged
    base_rate      = the same rate over ALL supported groups (expected precision of a random pick)
    random_mean/p95 = precision of `draws` random picks of the same size (seeded), as a check
    """
    rng = np.random.default_rng(seed)
    totals = counts.sum(axis=0)
    rows = []
    for cutoff in cutoffs:
        table = trend_table(counts.loc[:, counts.columns <= cutoff], cutoff, window, min_support)
        supported = table.index[table["trend_score"].notna()].to_numpy()
        flagged = emerging_groups(table, share)
        share_now = counts.get(cutoff, 0.0) / totals.get(cutoff, np.nan)
        share_next = counts.get(cutoff + 1, 0.0) / totals.get(cutoff + 1, np.nan)
        grew = (share_next > share_now)
        hits = grew.reindex(flagged).fillna(False).to_numpy(dtype=bool)
        supported_grew = grew.reindex(supported).fillna(False).to_numpy(dtype=bool)
        random_precisions = [supported_grew[rng.choice(len(supported), len(flagged), replace=False)].mean()
                             for _ in range(draws)]
        rows.append({
            "cutoff_year": int(cutoff), "window": window_years(cutoff, window), "n_supported": int(len(supported)),
            "n_flagged": len(flagged), "hits": int(hits.sum()), "precision": float(hits.mean()),
            "base_rate": float(supported_grew.mean()), "random_mean": float(np.mean(random_precisions)),
            "random_p95": float(np.percentile(random_precisions, 95)),
        })
    return rows


# --------------------------------------------------------------------------- #
# Provider (re-ranker trend mode, trending rule, API)
# --------------------------------------------------------------------------- #
@dataclass
class TrendScores:
    """Trend score per subfield (0 when unsupported), and which subfields are emerging."""

    scores: dict[int, float]
    emerging: list[int]
    growth: dict[int, float | None]
    years: list[int]                        # the scoring window

    def topic_trend(self, topic_ids: np.ndarray) -> np.ndarray:
        return np.array([self.scores.get(int(t), 0.0) for t in np.atleast_1d(topic_ids)], dtype=np.float64)

    def emerging_info(self, topic_id: int) -> dict | None:
        """{growth, years} when the subfield is emerging, else None (used by the trending rule)."""
        growth = self.growth.get(int(topic_id))
        if int(topic_id) not in self.emerging or growth is None or growth <= 0:
            return None
        return {"growth": growth, "years": [self.years[0], self.years[-1]]}

    @classmethod
    def from_json(cls, path: Path = TRENDS_PATH) -> "TrendScores":
        payload = json.loads(path.read_text())
        subfields = payload["subfields"]
        return cls(
            scores={int(row["id"]): float(row["trend_score"]) for row in subfields if row["trend_score"] is not None},
            emerging=[int(i) for i in payload["emerging_subfield_ids"]],
            growth={int(row["id"]): row["growth"] for row in subfields},
            years=payload["window"],
        )


def load_trend_provider(path: Path = TRENDS_PATH) -> TrendScores | None:
    """The saved trends (pipeline/build_openalex.py), or None before they exist."""
    return TrendScores.from_json(path) if path.exists() else None
