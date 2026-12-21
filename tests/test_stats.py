"""engine/stats.py on cases with a known answer."""

from __future__ import annotations

import numpy as np
from scipy import stats as scipy_stats

from engine import stats


def test_bootstrap_ci_contains_the_mean_and_shrinks_with_more_users():
    rng = np.random.default_rng(0)
    small, large = rng.normal(1, 1, 100), rng.normal(1, 1, 10_000)
    ci_small = stats.bootstrap_ci(small, stats.resample_indices(len(small)))
    ci_large = stats.bootstrap_ci(large, stats.resample_indices(len(large)))
    assert ci_small["ci_low"] < ci_small["mean"] < ci_small["ci_high"]
    assert (ci_large["ci_high"] - ci_large["ci_low"]) < (ci_small["ci_high"] - ci_small["ci_low"]) / 5
    # close to the normal-theory interval mean +- 1.96 sd / sqrt(n)
    assert abs((ci_large["ci_high"] - ci_large["ci_low"]) / 2 - 1.96 * large.std() / 100) < 0.004


def test_paired_bootstrap_sees_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(1)
    base = rng.random(2_000)
    indices = stats.resample_indices(2_000)
    better = stats.paired_bootstrap(base + 0.05, base, indices)
    assert better["mean_difference"] > 0 and better["ci_low"] > 0 and better["p_value"] < 0.01
    noise = stats.paired_bootstrap(base + rng.normal(0, 0.01, 2_000), base, indices)
    assert noise["ci_low"] < 0 < noise["ci_high"] and noise["p_value"] > 0.05


def test_wilcoxon_counts_wins_ties_losses_and_matches_scipy():
    a, b = np.array([3, 2, 5, 1, 4, 4.0]), np.array([1, 2, 1, 2, 1, 1.0])
    result = stats.wilcoxon_paired(a, b)
    assert (result["wins"], result["ties"], result["losses"], result["n_nonzero"]) == (4, 1, 1, 5)
    assert result["p_value"] == scipy_stats.wilcoxon(a - b).pvalue   # same rule: zero differences dropped


def test_holm_matches_a_hand_computed_example():
    # sorted p 0.01, 0.02, 0.04 -> x3, x2, x1 = 0.03, 0.04, 0.04 (monotone)
    assert np.allclose(stats.holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert stats.holm([0.5, 0.6]) == [1.0, 1.0]


def test_coverage_ci_is_centred_on_the_full_data_value():
    lists = np.arange(1_000).reshape(100, 10)      # every user sees different papers
    result = stats.coverage_ci(lists, 2_000, stats.resample_indices(100))
    assert result["mean"] == 0.5
    assert result["ci_low"] <= 0.5 <= result["ci_high"]
    # a resample repeats some users, so its raw coverage is lower than the observed one
    assert result["resample_bias"] < 0


def test_rank_biserial_is_one_when_a_always_wins_and_zero_when_balanced():
    assert stats.rank_biserial(np.array([0.1, 0.2, 0.3])) == 1.0
    assert stats.rank_biserial(np.array([0.1, -0.1, 0.2, -0.2])) == 0.0
