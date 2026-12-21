"""Uncertainty and significance for per-user evaluation results.

Every user is one independent observation (one held-out set, one ranked list), so the uncertainty
of a mean metric comes from WHICH users happened to be sampled. All functions resample users.

- bootstrap_ci           : percentile interval of the mean, from B resamples of the users.
- paired_bootstrap       : mean of (A - B) per user, its interval, and a two-sided p-value. The SAME
                           resampled users are used for A and B, so the pairing is kept.
- wilcoxon_paired        : Wilcoxon signed-rank test on the per-user differences (no normality assumed),
                           with the matched-pairs rank-biserial correlation as its effect size.
- holm                   : Holm-Bonferroni correction for a family of tests (controls the family-wise error).
- coverage_ci            : catalogue coverage is not a mean over users. Resampling users WITH replacement
                           leaves ~37% of them out, which always lowers coverage, so the percentile
                           interval is shifted to centre on the full-data value (spread kept, bias removed).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

N_RESAMPLES = 1_000
CONFIDENCE = 0.95
SEED = 42


def resample_indices(n_users: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """(n_resamples, n_users) user indices drawn with replacement. Reuse the same matrix for paired results."""
    return np.random.default_rng(seed).integers(0, n_users, size=(n_resamples, n_users))


def _interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_ci(values: np.ndarray, indices: np.ndarray, confidence: float = CONFIDENCE) -> dict[str, float]:
    """Mean of per-user values and its bootstrap percentile interval."""
    values = np.asarray(values, dtype=np.float64)
    low, high = _interval(values[indices].mean(axis=1), confidence)
    return {"mean": float(values.mean()), "ci_low": low, "ci_high": high}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, indices: np.ndarray, confidence: float = CONFIDENCE) -> dict[str, float]:
    """Mean difference a - b over users, its interval, and the bootstrap p-value of "no difference".

    p = 2 x the share of resamples whose mean difference falls on the other side of 0 than the observed
    one (with the usual +1 correction, so p is never exactly 0 with a finite number of resamples).
    """
    difference = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    means = difference[indices].mean(axis=1)
    observed = difference.mean()
    other_side = (means <= 0).sum() if observed > 0 else (means >= 0).sum()
    p_value = min(1.0, 2 * (other_side + 1) / (len(means) + 1))
    low, high = _interval(means, confidence)
    return {"mean_difference": float(observed), "ci_low": low, "ci_high": high, "p_value": float(p_value)}


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Wilcoxon signed-rank test; users with a zero difference are left out (the standard "wilcox" rule)."""
    difference = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nonzero = difference[difference != 0]
    result = stats.wilcoxon(nonzero) if len(nonzero) else None
    return {"statistic": float(result.statistic) if result else float("nan"),
            "p_value": float(result.pvalue) if result else 1.0,
            "rank_biserial": rank_biserial(nonzero),
            "n_nonzero": int(len(nonzero)), "wins": int((difference > 0).sum()),
            "ties": int((difference == 0).sum()), "losses": int((difference < 0).sum())}


def rank_biserial(nonzero_differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation, the effect size of the Wilcoxon test, in [-1, 1].

    (sum of the ranks of positive differences - sum for negative ones) / total rank sum:
    +1 = A wins every non-tied user, 0 = no tendency.
    """
    if len(nonzero_differences) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero_differences))
    positive = ranks[nonzero_differences > 0].sum()
    negative = ranks[nonzero_differences < 0].sum()
    return float((positive - negative) / ranks.sum())


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order (monotone, capped at 1)."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def coverage(lists: np.ndarray, n_candidates: int) -> float:
    """Share of the candidate papers that appear in at least one list. lists: (n_users, k), -1 = empty slot."""
    return len(np.setdiff1d(np.unique(lists), [-1])) / n_candidates


def coverage_ci(lists: np.ndarray, n_candidates: int, indices: np.ndarray,
                confidence: float = CONFIDENCE) -> dict[str, float]:
    """Coverage and a bias-corrected bootstrap interval (see the module docstring)."""
    observed = coverage(lists, n_candidates)
    samples = np.array([coverage(lists[rows], n_candidates) for rows in indices])
    shift = observed - samples.mean()
    low, high = _interval(samples + shift, confidence)
    return {"mean": observed, "ci_low": low, "ci_high": high, "resample_bias": float(-shift)}
