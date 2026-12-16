"""Estimators, including the size of the contrast test on a clustered null."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from trajclaims import stats


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.01, 0.04, 0.03, 0.005, 0.5])
    assert stats.holm(p) == pytest.approx(multipletests(p, method="holm")[1])


def test_holm_nan_stays_nan_and_leaves_the_family():
    nan = np.nan
    assert stats.holm([0.01, nan, 0.02]) == pytest.approx([0.02, nan, 0.02], nan_ok=True)
    assert stats.holm([nan, 0.01, 0.02]) == pytest.approx([nan, 0.02, 0.02], nan_ok=True)
    assert stats.holm([nan, nan]) == pytest.approx([nan, nan], nan_ok=True)


def test_rogan_gladen_recovers_a_known_prevalence():
    truth, se, sp = 0.7, 0.9, 0.8
    observed = truth * se + (1 - truth) * (1 - sp)
    assert stats.rogan_gladen(observed, se, sp) == pytest.approx(truth)


def test_calibration_recovers_a_known_prevalence():
    truth, se, sp = 0.7, 0.9, 0.8
    said_yes = truth * se + (1 - truth) * (1 - sp)
    ppv = truth * se / said_yes
    npv = (1 - truth) * sp / (1 - said_yes)
    assert stats.calibrated(said_yes, ppv, npv) == pytest.approx(truth)


def test_kappa_known_values():
    assert stats.cohen_kappa(["a", "b"], ["a", "b"]) == pytest.approx(1.0)
    assert stats.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert np.isnan(stats.cohen_kappa(["a", "a"], ["a", "a"]))


def test_a_contrast_the_bootstrap_cannot_vary_is_not_tested():
    fixed = stats.contrasts(np.array([0.0, 1.0]), np.tile([0.0, 1.0], (50, 1)))
    assert np.isnan(fixed.loc[0, "p"])
    draws = np.column_stack([np.full(50, np.nan), np.linspace(0.4, 0.6, 50), np.full(50, 0.2)])
    table = stats.contrasts(np.array([np.nan, 0.5, 0.2]), draws)
    assert table["p"].isna().tolist() == [True, True, False]
    assert table.loc[2, "p_holm"] == pytest.approx(table.loc[2, "p"])  # a family of one


def test_weighted_auroc_matches_expansion():
    y = np.array([0, 0, 1, 1, 1])
    score = np.array([0.1, 0.4, 0.4, 0.8, 0.2])
    weight = np.array([2.0, 1.0, 1.0, 3.0, 2.0])
    expanded = np.repeat(np.arange(5), weight.astype(int))
    pos = score[expanded][y[expanded] == 1]
    neg = score[expanded][y[expanded] == 0]
    direct = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert stats.weighted_auroc(y, score, weight) == pytest.approx(direct)


def test_logit_and_ols_match_statsmodels_cluster_errors():
    rng = np.random.default_rng(1)
    n, groups = 3000, rng.integers(0, 40, 3000)
    shared = rng.normal(0, 0.5, 40)[groups]
    x = pd.DataFrame({"const": 1.0, "a": rng.normal(size=n), "b": rng.integers(0, 2, n) * 1.0})
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.2 + 0.5 * x["a"] + shared)))).astype(float).to_numpy()

    mine = stats.logit_cluster(x, y, groups)
    ref = sm.Logit(y, x).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    assert mine.beta == pytest.approx(ref.params.to_numpy(), rel=1e-5)
    assert mine.se == pytest.approx(ref.bse.to_numpy(), rel=1e-2)

    mine = stats.ols_cluster(x, y, groups)
    ref = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups})
    assert mine.beta == pytest.approx(ref.params.to_numpy(), rel=1e-8)
    assert mine.se == pytest.approx(ref.bse.to_numpy(), rel=1e-6)


def test_shapley_splits_an_additive_table():
    rows = np.array(["a", "a", "b", "b"])
    cols = np.array(["x", "y", "x", "y"])
    y = np.array([0.0, 2.0, 1.0, 3.0])
    shares = stats.shapley_two_way(y, np.ones(4), rows, cols)
    assert shares["row"] == pytest.approx(0.2)
    assert shares["col"] == pytest.approx(0.8)
    assert shares["rest"] == pytest.approx(0.0, abs=1e-12)


def _null_tables(rng, tasks=80, cells=8):
    """Equal claim rate in every cell; tasks shift it, and vary by cell, as real tasks do."""
    base = rng.normal(0.4, 1.0, tasks)
    trials = rng.integers(5, 30, (tasks, cells))
    prob = 1 / (1 + np.exp(-(base[:, None] + rng.normal(0, 0.3, (tasks, cells)))))
    return rng.binomial(trials, prob).astype(float), trials.astype(float)


@pytest.mark.slow
def test_contrast_size_and_holm_control_on_a_clustered_null():
    rng = np.random.default_rng(7)
    sims, rejected, any_holm, cover, covered = 400, 0, 0, 0, 0
    total = 0
    for sim in range(sims):
        num, den = _null_tables(rng)
        weights = stats.task_weights(num.shape[0], 500, sim)
        draws = stats.ratio_draws(num, den, weights)
        point = num.sum(0) / den.sum(0)
        table = stats.contrasts(point, draws)
        rejected += int((table["p"] < 0.05).sum())
        total += len(table)
        any_holm += int((table["p_holm"] < 0.05).any())
        low, high = stats.percentile(draws[:, 0:1] - draws[:, 1:2])
        cover += int(low[0] <= 0 <= high[0])
        covered += 1
    size = rejected / total
    mc_se = np.sqrt(0.05 * 0.95 / sims)  # contrasts within a simulation are correlated
    assert size < 0.05 + 3 * mc_se
    assert any_holm / sims < 0.05 + 3 * mc_se
    assert cover / covered > 0.95 - 3 * mc_se


def test_percentile_of_an_impossible_group_is_nan():
    low, high = stats.percentile(np.full((10, 1), np.nan))
    assert np.isnan(low[0]) and np.isnan(high[0])


def test_a_bias_corrected_interval_recentres_on_the_estimate():
    draws = np.random.default_rng(1).normal(0.6, 0.05, 20000)
    plain = np.quantile(draws, [0.025, 0.975])
    low, high = stats.bias_corrected(0.65, draws)
    assert low > plain[0] + 0.05 and high > plain[1] + 0.05
    centred = stats.bias_corrected(0.6, draws)
    assert centred == pytest.approx(tuple(plain), abs=0.005)


def test_a_range_interval_reaches_zero_for_equal_groups_and_not_for_separated_ones():
    rng = np.random.default_rng(2)
    equal = np.array([0.5, 0.5, 0.5])
    assert stats.range_interval(equal, rng.normal(equal, 0.05, (5000, 3)))[0] == 0.0
    apart = np.array([0.2, 0.5, 0.8])
    low, high = stats.range_interval(apart, rng.normal(apart, 0.02, (5000, 3)))
    assert 0.5 < low < 0.6 < high < 0.7


def test_weighted_auroc_empty_returns_nan():
    assert np.isnan(stats.weighted_auroc(np.array([]), np.array([]), np.array([])))


def test_contrasts_with_too_few_finite_draws_emits_no_warning(recwarn):
    draws = np.column_stack([np.full(20, np.nan), np.linspace(0.4, 0.6, 20), np.full(20, 0.2)])
    draws[0, 0] = 0.5  # only 1 finite draw: ddof=1 SE is undefined
    table = stats.contrasts(np.array([0.5, 0.5, 0.2]), draws)
    assert table["p"].isna().tolist() == [True, True, False]
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_crv1_rejects_single_cluster_and_saturated_design():
    x = pd.DataFrame({"const": [1.0, 1.0, 1.0], "a": [0.0, 1.0, 2.0]})
    y = np.array([0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="at least 2 groups"):
        stats.ols_cluster(x, y, np.array(["t0", "t0", "t0"]))
    with pytest.raises(ValueError, match="n > k"):
        stats.ols_cluster(x.iloc[:2], y[:2], np.array(["t0", "t1"]))


def test_logit_cluster_handles_extreme_linear_predictors_without_overflow(recwarn):
    x = pd.DataFrame({"const": np.ones(40), "x": np.r_[np.full(20, -1000.0), np.full(20, 1000.0)]})
    y = np.r_[np.zeros(20), np.ones(20)]
    groups = np.tile(np.arange(10), 4)
    fit = stats.logit_cluster(x, y, groups, ridge=1e-4)
    assert np.isfinite(fit.beta).all() and np.isfinite(fit.se).all()
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_wilson_valid_counts_and_empty_total():
    low_empty, high_empty = stats.wilson(0, 0)
    assert np.isnan(low_empty) and np.isnan(high_empty)

    low, high = stats.wilson(3, 10)
    assert stats.wilson(3.0, 10.0, z=stats.Z95) == pytest.approx((low, high))
    assert 0.0 < low < 0.3 < high < 1.0

    zero_low, zero_high = stats.wilson(0, 10)
    assert zero_low == pytest.approx(0.0) and 0.0 < zero_high < 1.0
    one_low, one_high = stats.wilson(10, 10)
    assert 0.0 < one_low < 1.0 and one_high == pytest.approx(1.0)

    # Non-integer effective sample sizes (used for Kish direct rates).
    eff_low, eff_high = stats.wilson(2.8, 3.2)
    assert 0.0 <= eff_low < 2.8 / 3.2 < eff_high <= 1.0

    narrow_low, narrow_high = stats.wilson(3, 10, z=1.0)
    assert low < narrow_low < narrow_high < high


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((-1, 10), "hits"),
        ((11, 10), "hits"),
        ((1, 0), "hits"),
        ((0, -1), "total"),
        ((-1, -1), "total"),
        ((True, 10), "non-bool"),
        ((1, False), "non-bool"),
        ((np.bool_(True), 10), "non-bool"),
        ((float("nan"), 10), "finite"),
        ((1, float("inf")), "finite"),
        ((1, 10, 0.0), "positive"),
        ((1, 10, -1.96), "positive"),
        ((1, 10, float("nan")), "finite"),
        ((1, 10, float("inf")), "finite"),
        ((1, 10, True), "non-bool"),
    ],
)
def test_wilson_rejects_invalid_inputs(args, match):
    with pytest.raises(ValueError, match=match):
        stats.wilson(*args)
