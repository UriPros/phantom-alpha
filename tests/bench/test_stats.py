"""The statistics of the report, on numbers small enough to check by hand.

Written and committed before the bodies of bench/stats.py (CLAUDE.md rule 6).
The order is the order of the module: quantiles and intervals, ranks and rank
correlation, the exact interval of a rate, Sharpe ratios by rows, the block
bootstrap, the bootstrap over seeds. The last section holds the two acceptance
tests of milestone M8: coverage at the nominal rate, and agreement of the
block bootstrap with the plain one on independent data.
"""

import math

import numpy as np
import pytest

from phantom_alpha.bench.stats import (
    average_ranks,
    binomial_interval,
    percentile_interval,
    quantile,
    resampled_means,
    sharpe_rows,
    spearman,
    stationary_indices,
)
from phantom_alpha.metrics import sharpe

# --- quantile ----------------------------------------------------------------------------


def test_the_median_of_an_odd_count_is_the_middle_value() -> None:
    # sorted [1, 2, 9]; h = 0.5 * 2 = 1, a whole position: s[1] = 2.
    assert quantile([9.0, 1.0, 2.0], 0.5) == 2.0


def test_the_median_of_an_even_count_is_halfway_between_the_two_middle_values() -> None:
    # sorted [1, 2, 3, 4]; h = 0.5 * 3 = 1.5: s[1] + 0.5 * (s[2] - s[1]) = 2.5.
    assert quantile([4.0, 1.0, 3.0, 2.0], 0.5) == pytest.approx(2.5)


def test_a_quantile_interpolates_between_its_two_neighbours() -> None:
    # sorted [1, 2, 3, 4]; q = 0.25: h = 0.75, between s[0] = 1 and s[1] = 2: 1.75.
    assert quantile([4.0, 1.0, 3.0, 2.0], 0.25) == pytest.approx(1.75)
    # q = 0.9: h = 2.7, between s[2] = 3 and s[3] = 4: 3.7.
    assert quantile([4.0, 1.0, 3.0, 2.0], 0.9) == pytest.approx(3.7)


def test_the_extreme_quantiles_are_the_minimum_and_the_maximum() -> None:
    values = [0.3, -1.5, 2.0, 0.0]
    assert quantile(values, 0.0) == -1.5
    assert quantile(values, 1.0) == 2.0


def test_every_quantile_of_a_single_value_is_that_value() -> None:
    for q in (0.0, 0.025, 0.5, 1.0):
        assert quantile([0.7], q) == 0.7


def test_a_quantile_does_not_reorder_its_input() -> None:
    values = [3.0, 1.0, 2.0]
    quantile(values, 0.5)
    assert values == [3.0, 1.0, 2.0]


def test_a_quantile_refuses_what_it_cannot_answer() -> None:
    with pytest.raises(ValueError):
        quantile([], 0.5)
    with pytest.raises(ValueError):
        quantile([1.0, math.nan], 0.5)
    for q in (-0.01, 1.01, math.nan):
        with pytest.raises(ValueError):
            quantile([1.0, 2.0], q)


# --- percentile interval -----------------------------------------------------------------


def test_a_percentile_interval_is_the_two_outer_quantiles() -> None:
    # 0, 1, ..., 100: position q * 100, so the 5% quantile is 5 and the 95% one is 95.
    estimates = [float(k) for k in range(101)]
    low, high = percentile_interval(estimates, 0.90)
    assert low == pytest.approx(5.0) and high == pytest.approx(95.0)
    # 95%: positions 2.5 and 97.5.
    low, high = percentile_interval(estimates, 0.95)
    assert low == pytest.approx(2.5) and high == pytest.approx(97.5)


def test_a_percentile_interval_needs_a_confidence_between_zero_and_one() -> None:
    for confidence in (0.0, 1.0, -0.5, 95.0):
        with pytest.raises(ValueError):
            percentile_interval([1.0, 2.0, 3.0], confidence)
    with pytest.raises(ValueError):
        percentile_interval([], 0.9)
    with pytest.raises(ValueError):
        percentile_interval([1.0, math.nan], 0.9)


# --- ranks and Spearman's correlation ----------------------------------------------------


def test_ranks_start_at_one_for_the_smallest_value() -> None:
    assert average_ranks([0.5, -1.0, 3.0]) == [2.0, 1.0, 3.0]


def test_equal_values_share_the_mean_of_their_ranks() -> None:
    # The two 30s occupy ranks 3 and 4: each gets 3.5.
    assert average_ranks([10.0, 30.0, 20.0, 30.0]) == [1.0, 3.5, 2.0, 3.5]
    # Three equal values occupy ranks 1, 2, 3: each gets 2.
    assert average_ranks([5.0, 5.0, 5.0]) == [2.0, 2.0, 2.0]


def test_ranks_refuse_a_nan() -> None:
    with pytest.raises(ValueError):
        average_ranks([1.0, math.nan])


def test_spearman_of_the_worked_example() -> None:
    # Ranks [1, 2, 3, 4] and [1, 2, 4, 3]: d = 0, 0, -1, 1; sum d^2 = 2;
    # rho = 1 - 6 * 2 / (4 * 15) = 0.8.
    assert spearman([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 40.0, 30.0]) == pytest.approx(0.8)


def test_spearman_is_one_when_the_order_is_the_same_and_minus_one_when_reversed() -> None:
    x = [0.1, 0.5, 0.2, 0.9]
    # Not a straight line, but the same order: ranks are identical.
    assert spearman(x, [v**3 for v in x]) == pytest.approx(1.0)
    assert spearman(x, [-v for v in x]) == pytest.approx(-1.0)


def test_spearman_with_ties_is_the_correlation_of_the_average_ranks() -> None:
    # x = [1, 2, 2, 3] has ranks [1, 2.5, 2.5, 4]; y ranks [1, 2, 3, 4]. Both
    # have mean 2.5. Deviations: [-1.5, 0, 0, 1.5] and [-1.5, -0.5, 0.5, 1.5].
    # Sum of products 2.25 + 0 + 0 + 2.25 = 4.5; sums of squares 4.5 and 5.
    # rho = 4.5 / sqrt(4.5 * 5) = sqrt(0.9).
    assert spearman([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(math.sqrt(0.9))


def test_spearman_is_undefined_for_fewer_than_three_pairs_or_without_spread() -> None:
    assert math.isnan(spearman([], []))
    assert math.isnan(spearman([1.0, 2.0], [2.0, 1.0]))
    assert math.isnan(spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
    assert math.isnan(spearman([1.0, 2.0, 3.0], [4.0, 4.0, 4.0]))


def test_spearman_refuses_unequal_lengths_and_nan() -> None:
    with pytest.raises(ValueError):
        spearman([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        spearman([1.0, 2.0, math.nan], [1.0, 2.0, 3.0])


# --- the exact interval of a rate --------------------------------------------------------


def at_least(successes: int, trials: int, p: float) -> float:
    """P(X >= successes) for X binomial(trials, p), summed term by term."""
    return sum(
        math.comb(trials, k) * p**k * (1.0 - p) ** (trials - k)
        for k in range(successes, trials + 1)
    )


def test_no_success_in_eight_gives_zero_to_a_closed_form_upper_end() -> None:
    # high solves (1 - p)^8 = 0.025: p = 1 - 0.025^(1/8) = 0.369417.
    low, high = binomial_interval(0, 8)
    assert low == 0.0
    assert high == pytest.approx(1.0 - 0.025 ** (1.0 / 8.0), abs=1e-9)
    assert high == pytest.approx(0.369417, abs=1e-6)


def test_eight_successes_in_eight_is_the_mirror_image() -> None:
    # low solves p^8 = 0.025: p = 0.025^(1/8) = 0.630583.
    low, high = binomial_interval(8, 8)
    assert high == 1.0
    assert low == pytest.approx(0.630583, abs=1e-6)


def test_one_success_in_two_has_square_root_ends() -> None:
    # low:  1 - (1 - p)^2 = 0.025, p = 1 - sqrt(0.975) = 0.012579.
    # high: 1 - p^2 = 0.025,       p = sqrt(0.975)     = 0.987421.
    low, high = binomial_interval(1, 2)
    assert low == pytest.approx(1.0 - math.sqrt(0.975), abs=1e-9)
    assert high == pytest.approx(math.sqrt(0.975), abs=1e-9)


@pytest.mark.parametrize(("successes", "trials"), [(3, 8), (4, 8), (7, 8), (1, 200), (57, 200)])
def test_the_ends_satisfy_the_two_equations_that_define_them(successes: int, trials: int) -> None:
    low, high = binomial_interval(successes, trials)
    # At the lower end, seeing this many successes or more has probability 2.5%.
    assert at_least(successes, trials, low) == pytest.approx(0.025, abs=1e-7)
    # At the upper end, seeing this many or fewer has probability 2.5%.
    assert 1.0 - at_least(successes + 1, trials, high) == pytest.approx(0.025, abs=1e-7)
    assert low < successes / trials < high


def test_half_of_the_seeds_is_a_symmetric_and_wide_interval() -> None:
    # The statement of PLAN.md 8.6: with 8 seeds a rate is known to about +-0.3.
    low, high = binomial_interval(4, 8)
    assert low + high == pytest.approx(1.0, abs=1e-9)
    assert 0.30 < 0.5 - low < 0.36


def test_a_lower_confidence_gives_a_narrower_interval() -> None:
    wide = binomial_interval(3, 8, confidence=0.95)
    narrow = binomial_interval(3, 8, confidence=0.80)
    assert wide[0] < narrow[0] < 3 / 8 < narrow[1] < wide[1]


def test_the_interval_of_a_rate_refuses_impossible_counts() -> None:
    for successes, trials in ((0, 0), (-1, 8), (9, 8)):
        with pytest.raises(ValueError):
            binomial_interval(successes, trials)
    for confidence in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            binomial_interval(1, 8, confidence)


# --- Sharpe ratios by rows ---------------------------------------------------------------


def test_the_sharpe_of_a_row_is_the_worked_example() -> None:
    # [-0.01, 0.01, 0.03]: mean 0.01; deviations -0.02, 0, 0.02; sample variance
    # (0.0004 + 0 + 0.0004) / 2 = 0.0004, standard deviation 0.02;
    # 0.01 / 0.02 * sqrt(252) = 0.5 * 15.874508 = 7.937254.
    rows = np.array([[-0.01, 0.01, 0.03]])
    assert sharpe_rows(rows)[0] == pytest.approx(0.5 * math.sqrt(252.0))
    assert sharpe_rows(rows)[0] == pytest.approx(7.937254, abs=1e-6)


def test_sharpe_by_rows_is_the_metric_applied_to_each_row() -> None:
    rng = np.random.default_rng(5)
    rows = rng.normal(0.0004, 0.01, size=(40, 300))
    got = sharpe_rows(rows)
    assert got.shape == (40,)
    for index in range(40):
        assert got[index] == pytest.approx(sharpe(rows[index]), rel=1e-12)


def test_sharpe_by_rows_is_undefined_exactly_where_the_metric_is() -> None:
    rows = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # cash: no risk to divide by
            [0.1, 0.1, 0.1, 0.1],  # constant: computed deviation about 1e-17 (D-23)
            [0.01, math.nan, 0.02, 0.0],  # a missing return is never skipped
            [0.01, -0.01, 0.02, 0.0],
        ]
    )
    got = sharpe_rows(rows)
    assert [math.isnan(value) for value in got] == [True, True, True, False]
    assert got[3] == pytest.approx(sharpe(rows[3]), rel=1e-12)
    # One day per row: fewer than two observations.
    assert np.isnan(sharpe_rows(np.array([[0.01], [0.02]]))).all()


def test_three_equal_returns_have_no_sharpe_although_their_deviation_is_not_exactly_zero() -> None:
    # The case D-23 is about: 0.1 + 0.1 + 0.1 is 0.30000000000000004 in binary,
    # so the mean of three returns of 0.1 is not exactly 0.1 and the computed
    # standard deviation is about 1.7e-17, not 0. Dividing by it would report
    # a Sharpe ratio in the quadrillions. (Added after a planted bug showed
    # that the constant row of the test above has a deviation of exactly 0
    # and so did not test the tolerance.)
    rows = np.array([[0.1, 0.1, 0.1]])
    assert 0.0 < rows.std(axis=1, ddof=1)[0] < 1e-12  # the premise
    assert math.isnan(sharpe_rows(rows)[0])
    assert math.isnan(sharpe(rows[0]))  # as the metric itself


def test_sharpe_by_rows_wants_a_table() -> None:
    with pytest.raises(ValueError):
        sharpe_rows(np.array([0.01, 0.02, 0.03]))


# --- the stationary block bootstrap ------------------------------------------------------


def test_the_indices_are_day_numbers_one_row_per_resample() -> None:
    indices = stationary_indices(n_days=50, n_resamples=30, mean_block=5, seed=1)
    assert indices.shape == (30, 50)
    assert np.issubdtype(indices.dtype, np.integer)
    assert indices.min() >= 0 and indices.max() <= 49


def test_the_same_seed_gives_the_same_indices_and_another_seed_others() -> None:
    first = stationary_indices(60, 20, 7, seed=3)
    assert np.array_equal(first, stationary_indices(60, 20, 7, seed=3))
    assert not np.array_equal(first, stationary_indices(60, 20, 7, seed=4))


def test_a_block_runs_through_consecutive_days_and_wraps_to_day_zero() -> None:
    # Blocks of a billion days on average: a new block practically never
    # starts, so every row is one block: start, start + 1, ... with the day
    # after the last being day 0.
    indices = stationary_indices(n_days=5, n_resamples=40, mean_block=1e9, seed=2)
    for row in indices:
        assert [int(day) for day in row] == [(int(row[0]) + t) % 5 for t in range(5)]
    # 40 rows over 5 possible first days: every first day occurs.
    assert set(indices[:, 0].tolist()) == {0, 1, 2, 3, 4}


def breaks(indices: np.ndarray, n_days: int) -> float:
    """The share of positions whose day is not the day after the previous position's."""
    follows = indices[:, 1:] == (indices[:, :-1] + 1) % n_days
    return float(1.0 - follows.mean())


def test_blocks_have_the_mean_length_that_was_asked_for() -> None:
    # A new block starts with probability 1/20 and lands on the next day
    # anyway once in 500: the share of visible breaks is 0.05 * 499/500 = 0.0499.
    # 400 * 499 = 199,600 positions: standard error 0.0005.
    indices = stationary_indices(n_days=500, n_resamples=400, mean_block=20, seed=11)
    assert breaks(indices, 500) == pytest.approx(0.0499, abs=0.003)


def test_blocks_of_one_day_are_the_plain_bootstrap() -> None:
    # Every position is a fresh uniform draw: it continues the previous day
    # only by chance, once in 100.
    indices = stationary_indices(n_days=100, n_resamples=400, mean_block=1, seed=12)
    assert breaks(indices, 100) == pytest.approx(0.99, abs=0.003)
    # Uniform over 0..99: mean 49.5, standard deviation 28.87; the mean of
    # 40,000 draws has standard error 0.14.
    assert float(indices.mean()) == pytest.approx(49.5, abs=0.75)


def test_every_day_is_as_likely_as_any_other_at_the_first_position() -> None:
    # 4,000 first days, uniform on 0..9: 400 each, standard deviation
    # sqrt(4000 * 0.1 * 0.9) = 19. Allow 5 of them.
    first = stationary_indices(n_days=10, n_resamples=4000, mean_block=3, seed=13)[:, 0]
    counts = np.bincount(first, minlength=10)
    assert counts.min() > 305 and counts.max() < 495


def test_the_block_bootstrap_refuses_empty_shapes_and_blocks_below_one_day() -> None:
    for arguments in ((0, 10, 5.0), (10, 0, 5.0), (10, 10, 0.5), (10, 10, 0.0)):
        with pytest.raises(ValueError):
            stationary_indices(arguments[0], arguments[1], arguments[2], seed=0)


# --- the bootstrap over seeds ------------------------------------------------------------


def test_resampled_means_lie_between_the_smallest_and_the_largest_value() -> None:
    means = resampled_means([1.0, 2.0, 3.0, 4.0], n_resamples=500, seed=0)
    assert means.shape == (500,)
    assert means.min() >= 1.0 and means.max() <= 4.0


def test_resampled_means_have_the_mean_and_the_spread_theory_gives() -> None:
    # Values 1, 2, 3, 4: mean 2.5, population variance 1.25. The mean of 4
    # draws with replacement has variance 1.25 / 4 = 0.3125 (standard deviation
    # 0.559). Over 8,000 resamples the average is known to 0.559 / sqrt(8000)
    # = 0.006 and the variance to a few per cent.
    means = resampled_means([1.0, 2.0, 3.0, 4.0], n_resamples=8000, seed=1)
    assert float(means.mean()) == pytest.approx(2.5, abs=0.03)
    assert float(means.var()) == pytest.approx(0.3125, rel=0.08)


def test_resampling_equal_values_gives_that_value_every_time() -> None:
    assert resampled_means([0.4, 0.4, 0.4], 50, seed=2).tolist() == pytest.approx([0.4] * 50)


def test_resampled_means_repeat_with_the_seed() -> None:
    values = [0.2, -0.1, 0.7, 0.3, 0.0]
    first = resampled_means(values, 100, seed=7)
    assert np.array_equal(first, resampled_means(values, 100, seed=7))
    assert not np.array_equal(first, resampled_means(values, 100, seed=8))


def test_resampled_means_refuse_nothing_to_resample() -> None:
    with pytest.raises(ValueError):
        resampled_means([], 10, seed=0)
    with pytest.raises(ValueError):
        resampled_means([1.0, math.nan], 10, seed=0)
    with pytest.raises(ValueError):
        resampled_means([1.0], 0, seed=0)


# --- the two acceptance tests of milestone M8 --------------------------------------------

DAILY_MEAN = 0.0005
DAILY_SD = 0.01
TRUE_SHARPE = DAILY_MEAN / DAILY_SD * math.sqrt(252.0)  # 0.05 * 15.87 = 0.794


def test_the_interval_covers_a_known_sharpe_at_the_nominal_rate() -> None:
    # 300 simulated return series of 1,250 days (the length of the holdout)
    # with a known Sharpe ratio. For each, a 90% interval from the block
    # bootstrap; count how often the interval contains the truth. If the
    # method is honest the count is about 270 of 300: the standard error of a
    # 90% rate over 300 trials is sqrt(0.9 * 0.1 / 300) = 0.017, and the test
    # allows 3.5 of them. The test data is made with numpy's normal sampler,
    # which only a test may use (D-31).
    rng = np.random.default_rng(2026)
    covered = 0
    trials = 300
    for trial in range(trials):
        returns = rng.normal(DAILY_MEAN, DAILY_SD, size=1250)
        indices = stationary_indices(1250, n_resamples=400, mean_block=21, seed=trial)
        low, high = percentile_interval(sharpe_rows(returns[indices]).tolist(), 0.90)
        covered += low <= TRUE_SHARPE <= high
    assert 0.84 <= covered / trials <= 0.96


def test_on_independent_days_the_block_bootstrap_agrees_with_the_plain_one() -> None:
    # Independent days have no dependence for blocks to preserve, so blocks of
    # 21 days must give the same interval as blocks of one day, up to noise.
    # One series is too noisy to compare (the width of a block interval moves
    # by about a tenth from series to series), so twenty are averaged.
    rng = np.random.default_rng(77)
    block_widths, plain_widths, shifts = [], [], []
    for trial in range(20):
        returns = rng.normal(DAILY_MEAN, DAILY_SD, size=1250)
        block = percentile_interval(
            sharpe_rows(returns[stationary_indices(1250, 1000, 21, seed=trial)]).tolist(), 0.90
        )
        plain = percentile_interval(
            sharpe_rows(returns[stationary_indices(1250, 1000, 1, seed=trial + 500)]).tolist(),
            0.90,
        )
        block_widths.append(block[1] - block[0])
        plain_widths.append(plain[1] - plain[0])
        shifts.append(abs((block[0] + block[1]) / 2 - (plain[0] + plain[1]) / 2))
    mean_plain = sum(plain_widths) / 20
    assert sum(block_widths) / 20 == pytest.approx(mean_plain, rel=0.10)
    # The centres of the two intervals differ by a small part of their width.
    assert sum(shifts) / 20 < 0.10 * mean_plain
